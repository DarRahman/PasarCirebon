"""Data governance, canonicalization, quarantine, and outlier-cleaning rules for PasarCirebon."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent / "config" / "commodities.json"


def load_commodity_config(config_path: Path | str = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    with open(config_path, "r", encoding="utf-8") as f:
        return json.load(f)


def is_non_food_commodity(commodity: str, cfg: dict[str, Any]) -> bool:
    name = str(commodity).strip()
    if name in cfg.get("non_food_exact", []):
        return True
    lower = name.lower()
    return any(kw in lower for kw in cfg.get("non_food_keywords", []))


def canonicalize_commodity_name(commodity: str, cfg: dict[str, Any]) -> str:
    name = " ".join(str(commodity).strip().split())
    return cfg.get("canonical_map", {}).get(name, name)


def get_commodity_rule(commodity: str, cfg: dict[str, Any]) -> dict[str, Any]:
    canon = canonicalize_commodity_name(commodity, cfg)
    rules = cfg.get("commodities", {})
    if canon in rules:
        return rules[canon]
    return cfg.get("default_rules", {
        "unit": "per_kg",
        "floor": 1500,
        "ceiling": 250000,
        "max_daily_pct": 0.45,
        "volatile": False,
    })


def consolidate_raw_price_schema(df: pd.DataFrame) -> pd.DataFrame:
    """Unify legacy Harga_Numerik and Harga into a single numeric Harga column."""
    out = df.copy()
    if "Harga" not in out.columns and "Harga_Numerik" in out.columns:
        out["Harga"] = out["Harga_Numerik"]
    elif "Harga_Numerik" in out.columns:
        out["Harga"] = pd.to_numeric(out["Harga"], errors="coerce").fillna(
            pd.to_numeric(out["Harga_Numerik"], errors="coerce")
        )
    else:
        out["Harga"] = pd.to_numeric(out["Harga"], errors="coerce")

    if "Harga_Numerik" in out.columns:
        out = out.drop(columns=["Harga_Numerik"])

    out["Tanggal"] = pd.to_datetime(out["Tanggal"], errors="coerce")
    out["Pasar"] = out["Pasar"].astype(str).str.strip()
    out["Komoditas"] = out["Komoditas"].astype(str).str.strip()
    out = out.dropna(subset=["Tanggal", "Pasar", "Komoditas", "Harga"])
    out = out[out["Harga"] > 0]
    return out


def filter_and_canonicalize(
    df_raw: pd.DataFrame,
    cfg: dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Quarantine non-food & corrupted batch windows, then canonicalize commodity names."""
    df = consolidate_raw_price_schema(df_raw)
    quarantine_parts: list[pd.DataFrame] = []
    keep_mask = pd.Series(True, index=df.index)

    # 1. Quarantine non-food items
    non_food_mask = df["Komoditas"].apply(lambda c: is_non_food_commodity(c, cfg))
    if non_food_mask.any():
        q = df.loc[non_food_mask].copy()
        q["Quarantine_Reason"] = "non_food_commodity"
        quarantine_parts.append(q)
        keep_mask &= ~non_food_mask

    # 2. Quarantine corrupted batch windows BEFORE canonicalization so shifted names don't poison valid series
    for win in cfg.get("quarantine_windows", []):
        start_ts = pd.Timestamp(win["start_date"])
        end_ts = pd.Timestamp(win["end_date"])
        comm_set = set(win.get("commodities", []))
        win_mask = (
            keep_mask
            & (df["Tanggal"] >= start_ts)
            & (df["Tanggal"] <= end_ts)
            & (df["Komoditas"].isin(comm_set))
        )
        if win_mask.any():
            q = df.loc[win_mask].copy()
            q["Quarantine_Reason"] = win.get("reason", "quarantine_window")
            quarantine_parts.append(q)
            keep_mask &= ~win_mask

    df_valid = df.loc[keep_mask].copy()
    df_valid["Komoditas"] = df_valid["Komoditas"].apply(lambda c: canonicalize_commodity_name(c, cfg))

    # Deduplicate after canonicalization (e.g., if legacy & canonical names overlapped on the same date)
    df_valid = (
        df_valid.sort_values(["Pasar", "Komoditas", "Tanggal"])
        .drop_duplicates(subset=["Tanggal", "Pasar", "Komoditas"], keep="last")
        .reset_index(drop=True)
    )

    df_quarantined = (
        pd.concat(quarantine_parts, ignore_index=True)
        if quarantine_parts
        else pd.DataFrame(columns=["Pasar", "Tanggal", "Komoditas", "Harga", "Quarantine_Reason"])
    )
    return df_valid, df_quarantined


def _build_cross_market_consensus(df_bounded: pd.DataFrame) -> dict[tuple[pd.Timestamp, str], tuple[float, int]]:
    """Compute cross-market median price and reporting count per (Tanggal, Komoditas)."""
    valid = df_bounded.dropna(subset=["Harga_Bounded"])
    if valid.empty:
        return {}
    agg = valid.groupby(["Tanggal", "Komoditas"])["Harga_Bounded"].agg(["median", "count"])
    return {
        (idx[0], idx[1]): (float(row["median"]), int(row["count"]))
        for idx, row in agg.iterrows()
    }


def clean_and_detect_outliers(
    df_food: pd.DataFrame,
    cfg: dict[str, Any],
    active_window_days: int | None = None,
) -> pd.DataFrame:
    """Clean prices with preserved Audit Trail, last_valid_price outlier detection,
    cross-market consensus guard, and active-range-aware resampling (no global 9-year bfill).
    """
    if df_food.empty:
        return pd.DataFrame()

    if active_window_days is None:
        active_window_days = int(cfg.get("active_window_days", 90))

    df = df_food.copy()
    df["Tanggal"] = pd.to_datetime(df["Tanggal"])
    global_max_date = df["Tanggal"].max()
    active_cutoff = global_max_date - pd.Timedelta(days=active_window_days)

    # Pre-apply floor/ceiling on a copy to compute clean cross-market consensus medians
    df["_floor"] = df["Komoditas"].apply(lambda c: float(get_commodity_rule(c, cfg)["floor"]))
    df["_ceiling"] = df["Komoditas"].apply(lambda c: float(get_commodity_rule(c, cfg)["ceiling"]))
    df["Harga_Bounded"] = df["Harga"].where(
        (df["Harga"] >= df["_floor"]) & (df["Harga"] <= df["_ceiling"]),
        np.nan,
    )
    consensus_map = _build_cross_market_consensus(df)

    cleaned_groups: list[pd.DataFrame] = []
    for (pasar, komoditas), g in df.groupby(["Pasar", "Komoditas"], sort=True):
        rule = get_commodity_rule(komoditas, cfg)
        floor = float(rule["floor"])
        ceiling = float(rule["ceiling"])
        max_daily_pct = float(rule.get("max_daily_pct", 0.45))
        unit = str(rule.get("unit", "per_kg"))

        g = g.sort_values("Tanggal").drop_duplicates(subset=["Tanggal"], keep="last").set_index("Tanggal")
        # Determine active status per (Pasar, Komoditas) pair so inactive market-commodity pairs
        # do NOT get forward-filled flat for years!
        is_active = bool(g.index.max() >= active_cutoff)
        series_start = g.index.min()
        series_end = global_max_date if is_active else g.index.max()

        full_idx = pd.date_range(start=series_start, end=series_end, freq="D")
        g_res = pd.DataFrame(index=full_idx)
        g_res.index.name = "Tanggal"
        g_res["Pasar"] = pasar
        g_res["Komoditas"] = komoditas
        g_res["Unit"] = unit
        g_res["Is_Active"] = is_active

        raw_series = g["Harga"].reindex(full_idx)
        reported_mask = raw_series.notna()
        g_res["Is_Reported"] = reported_mask.values
        # Preserve EXACT original raw value BEFORE floor/ceiling filtering (NaN on unreported days)
        g_res["Harga_Original"] = raw_series.values

        # Step 1: Domain integrity [floor, ceiling]
        bounded_vals = raw_series.copy()
        below_floor_mask = reported_mask & (raw_series < floor)
        above_ceiling_mask = reported_mask & (raw_series > ceiling)
        bounded_vals.loc[below_floor_mask | above_ceiling_mask] = np.nan

        # Step 2: Compute IQR strictly on consecutive REPORTED bounded prices (not NaN-riddled daily diff)
        reported_bounded = bounded_vals.dropna()
        if len(reported_bounded) >= 4:
            rep_diffs = reported_bounded.diff().dropna()
            q1 = float(rep_diffs.quantile(0.25))
            q3 = float(rep_diffs.quantile(0.75))
            iqr = q3 - q1
            med_price = float(reported_bounded.median())
        else:
            q1, q3, iqr = 0.0, 0.0, 0.0
            med_price = float(reported_bounded.median()) if len(reported_bounded) > 0 else max(floor, 10000.0)

        if np.isnan(med_price) or med_price <= 0:
            med_price = max(floor, 10000.0)

        min_diff = max(1000.0, 0.25 * med_price) if med_price < 10000.0 else max(5000.0, 0.25 * med_price)
        base_lower = min(q1 - 6.0 * iqr, -min_diff)
        base_upper = max(q3 + 6.0 * iqr, min_diff)

        # Step 3: Stateful outlier check using last_valid_price + gap tolerance + cross-market consensus
        dates_list = full_idx.tolist()
        raw_list = raw_series.tolist()
        below_list = below_floor_mask.tolist()
        above_list = above_ceiling_mask.tolist()
        rep_list = reported_mask.tolist()

        clean_prices: list[float] = []
        is_imputed: list[bool] = []
        reasons: list[str] = []

        last_valid_price: float | None = None
        last_valid_idx: int | None = None

        for i, dt in enumerate(dates_list):
            if not rep_list[i]:
                clean_prices.append(np.nan)
                is_imputed.append(False)
                reasons.append("missing_report")
                continue

            p = float(raw_list[i])
            if below_list[i]:
                clean_prices.append(np.nan)
                is_imputed.append(True)
                reasons.append("below_floor")
                continue
            if above_list[i]:
                clean_prices.append(np.nan)
                is_imputed.append(True)
                reasons.append("above_ceiling")
                continue

            if last_valid_price is None:
                # Guard first point against extreme single-row typo using series median if >= 5 valid points exist
                if len(reported_bounded) >= 5 and med_price > 0:
                    ratio_to_med = p / med_price
                    if ratio_to_med > 2.5 or ratio_to_med < 0.35:
                        clean_prices.append(np.nan)
                        is_imputed.append(True)
                        reasons.append("pct_jump")
                        continue
                clean_prices.append(p)
                is_imputed.append(False)
                reasons.append("none")
                last_valid_price = p
                last_valid_idx = i
                continue

            delta_days = max(1, i - last_valid_idx)
            # Allow modest extra drift across multi-day reporting gaps (capped at 2.5x)
            gap_scale = min(2.5, 1.0 + 0.12 * (delta_days - 1))
            eff_lower = base_lower * gap_scale
            eff_upper = base_upper * gap_scale
            eff_max_pct = min(0.95, max_daily_pct * min(1.8, 1.0 + 0.08 * (delta_days - 1)))

            diff = p - last_valid_price
            pct_change = abs(diff) / last_valid_price if last_valid_price > 0 else 0.0

            violates_iqr = (diff < eff_lower) or (diff > eff_upper)
            violates_pct = pct_change > eff_max_pct

            # Cross-market consensus guard: if >=3 markets report on this date and p is within 25% of cross-market median,
            # accept it as a genuine market-wide shock rather than a single-surveyor typo.
            if violates_iqr or violates_pct:
                cons = consensus_map.get((dt, komoditas))
                if cons is not None:
                    cons_med, cons_cnt = cons
                    if cons_cnt >= 3 and cons_med > 0 and abs(p - cons_med) / cons_med <= 0.25:
                        violates_iqr = False
                        violates_pct = False

            if violates_pct:
                clean_prices.append(np.nan)
                is_imputed.append(True)
                reasons.append("pct_jump")
            elif violates_iqr:
                clean_prices.append(np.nan)
                is_imputed.append(True)
                reasons.append("iqr_jump")
            else:
                clean_prices.append(p)
                is_imputed.append(False)
                reasons.append("none")
                last_valid_price = p
                last_valid_idx = i

        g_res["Harga"] = raw_series.values
        g_res["Harga_Bersih"] = clean_prices
        g_res["Is_Imputed"] = is_imputed
        g_res["Anomaly_Reason"] = reasons

        # Step 4: Impute gaps & flagged outliers linearly, then ffill/bfill ONLY within this series' valid window
        clean_s = pd.Series(g_res["Harga_Bersih"], index=full_idx, dtype="float64")
        if not clean_s.notna().any():
            # Zero valid observations after domain/outlier filtering (e.g. 1-4 corrupted rows in 9 years):
            # exclude from clean dataset so no all-NaN series pollutes downstream modeling or dashboards.
            continue

        clean_s = clean_s.interpolate(method="linear").ffill().bfill()
        round_step = 100.0 if (unit in {"per_butir", "per_bungkus"} or med_price < 5000.0) else 500.0
        g_res["Harga_Bersih"] = np.round(clean_s / round_step) * round_step

        g_res = g_res.reset_index()
        cleaned_groups.append(g_res)

    if not cleaned_groups:
        return pd.DataFrame()
    df_clean = pd.concat(cleaned_groups, ignore_index=True)
    return df_clean
