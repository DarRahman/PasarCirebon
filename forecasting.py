"""Direct multi-horizon differencing XGBoost forecasting & honest baseline evaluation."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb

from calendar_features import add_calendar_features
from etl_rules import get_commodity_rule

# Target-day exogenous features (known at forecast time for day t+h)
EXOG_FEATURES = [
    "Curah_Hujan",
    "Suhu_Rata",
    "MBG_Aktif",
    "Hari_Dalam_Tahun",
    "Hari_Dalam_Minggu",
    "Jarak_Ke_Hari_Raya",
    "Is_Ramadan",
    "Is_Pre_Holiday_14d",
    "Is_Post_Holiday_7d",
]

# Origin-day autoregressive state features (scale-invariant relative momentum, volatility & mean-reversion at origin t)
STATE_FEATURES = [
    "Rel_Delta_1",
    "Rel_Delta_2",
    "Rel_Delta_7",
    "Gap_RollMean_7",
    "Gap_RollMean_30",
    "Gap_RollMean_90",
    "Rel_RollStd_7",
]

MODEL_FEATURES = STATE_FEATURES + EXOG_FEATURES


def get_round_step(unit: str, median_price: float) -> float:
    if unit in {"per_butir", "per_bungkus"} or median_price < 5000.0:
        return 100.0
    return 500.0


def build_combined_market_df(df_active: pd.DataFrame) -> pd.DataFrame:
    """Aggregate active markets into 'Semua Pasar (Gabungan)' and recompute all lag/rolling features cleanly."""
    agg_dict: dict[str, str] = {
        "Harga_Bersih": "mean",
        "Curah_Hujan": "mean",
        "Suhu_Rata": "mean",
        "MBG_Aktif": "max",
        "Is_Imputed": "max",
    }
    if "Is_Reported" in df_active.columns:
        agg_dict["Is_Reported"] = "max"
    if "Unit" in df_active.columns:
        agg_dict["Unit"] = "first"
    if "Is_Active" in df_active.columns:
        agg_dict["Is_Active"] = "max"

    df_gab = df_active.groupby(["Tanggal", "Komoditas"], as_index=False).agg(agg_dict)
    df_gab["Pasar"] = "Semua Pasar (Gabungan)"
    if "Is_Reported" not in df_gab.columns:
        df_gab["Is_Reported"] = True
    if "Unit" not in df_gab.columns:
        df_gab["Unit"] = "per_kg"
    if "Is_Active" not in df_gab.columns:
        df_gab["Is_Active"] = True

    df_gab = df_gab.sort_values(["Komoditas", "Tanggal"]).reset_index(drop=True)
    df_gab = add_calendar_features(df_gab, date_col="Tanggal")

    grp_p = df_gab.groupby("Komoditas")["Harga_Bersih"]
    df_gab["Lag_1"] = grp_p.shift(1).fillna(df_gab["Harga_Bersih"])
    df_gab["Lag_2"] = grp_p.shift(2).fillna(df_gab["Harga_Bersih"])
    df_gab["Lag_7"] = grp_p.shift(7).fillna(df_gab["Harga_Bersih"])
    df_gab["Rolling_Mean_7"] = (
        df_gab.groupby("Komoditas")["Lag_1"]
        .transform(lambda s: s.rolling(7, min_periods=1).mean())
        .fillna(df_gab["Harga_Bersih"])
    )
    df_gab["Rolling_Std_7"] = (
        df_gab.groupby("Komoditas")["Lag_1"]
        .transform(lambda s: s.rolling(7, min_periods=1).std())
        .fillna(0.0)
    )
    return df_gab


def _attach_origin_state_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute scale-invariant relative momentum, volatility & long-horizon mean-reversion state at origin t (<= t)."""
    out = df.copy()
    p = out["Harga_Bersih"].astype(float)
    p_safe = p.replace(0.0, np.nan)

    lag1 = p.shift(1).fillna(p)
    lag2 = p.shift(2).fillna(p)
    lag7 = p.shift(7).fillna(p)
    roll_mean7 = p.rolling(7, min_periods=1).mean()
    roll_mean30 = p.rolling(30, min_periods=1).mean()
    roll_mean90 = p.rolling(90, min_periods=1).mean()
    roll_std7 = p.rolling(7, min_periods=1).std().fillna(0.0)

    out["Rel_Delta_1"] = ((p - lag1) / p_safe).fillna(0.0).clip(-0.5, 0.5)
    out["Rel_Delta_2"] = ((p - lag2) / p_safe).fillna(0.0).clip(-0.5, 0.5)
    out["Rel_Delta_7"] = ((p - lag7) / p_safe).fillna(0.0).clip(-0.6, 0.6)
    out["Gap_RollMean_7"] = ((p - roll_mean7) / p_safe).fillna(0.0).clip(-0.5, 0.5)
    out["Gap_RollMean_30"] = ((p - roll_mean30) / p_safe).fillna(0.0).clip(-0.6, 0.6)
    out["Gap_RollMean_90"] = ((p - roll_mean90) / p_safe).fillna(0.0).clip(-0.7, 0.7)
    out["Rel_RollStd_7"] = (roll_std7 / p_safe).fillna(0.0).clip(0.0, 0.5)
    return out


def _compute_metrics(actual: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    actual = np.asarray(actual, dtype=float)
    pred = np.asarray(pred, dtype=float)
    valid = np.isfinite(actual) & np.isfinite(pred) & (actual > 0)
    if not np.any(valid):
        return {"mape": np.nan, "mae": np.nan, "smape": np.nan, "rmse": np.nan}
    a = actual[valid]
    p = pred[valid]
    abs_err = np.abs(a - p)
    mape = float(np.mean(abs_err / a) * 100.0)
    mae = float(np.mean(abs_err))
    denom = np.abs(a) + np.abs(p)
    smape = float(np.mean(np.where(denom > 0, 2.0 * abs_err / denom, 0.0)) * 100.0)
    rmse = float(np.sqrt(np.mean((a - p) ** 2)))
    return {"mape": mape, "mae": mae, "smape": smape, "rmse": rmse}


def _fit_predict_horizon_diff(
    train_df: pd.DataFrame,
    origin_state: dict[str, float],
    base_price: float,
    target_exog_rows: pd.DataFrame,
    horizons: int,
    floor: float,
    ceiling: float,
    round_step: float,
    is_volatile: bool,
) -> np.ndarray:
    """Train a single Horizon-Conditioned Direct Differencing XGBoost model across h=1..horizons.

    Key design choices:
    - Predicts relative change (y_{t+h} - y_t) / y_t so tree models extrapolate seamlessly across inflation regimes.
    - Trains directly on REAL reported target days (Is_Reported[t+h] == True) to eliminate synthetic ffill bias.
    - Aligns target-day exogenous features (t+h) + explicit Horizon index h identically in training and inference.
    - Regularized shallow trees + Pseudo-Huber loss shrink noisy splits smoothly toward 0 (Naive Persistence).
    """
    n_train = len(train_df)
    if n_train < 60 or base_price <= 0:
        naive_rounded = np.round(np.clip(base_price, floor, ceiling) / round_step) * round_step
        return np.full(horizons, naive_rounded, dtype=float)

    prices = train_df["Harga_Bersih"].to_numpy(dtype=float)
    reported = (
        train_df["Is_Reported"].to_numpy(dtype=bool)
        if "Is_Reported" in train_df.columns
        else np.ones(n_train, dtype=bool)
    )
    state_mat = train_df[STATE_FEATURES].to_numpy(dtype=float)
    exog_mat = train_df[EXOG_FEATURES].to_numpy(dtype=float)

    # Mild exponential recency decay (half-life ~2 years)
    ages = np.arange(n_train - 1, -1, -1, dtype=float)
    recency_w = np.exp(-ages / 900.0)

    # Build stacked direct training pairs across h=1..horizons, keeping real reported target days
    x_chunks: list[np.ndarray] = []
    y_chunks: list[np.ndarray] = []
    w_chunks: list[np.ndarray] = []

    use_reported_only = int(np.sum(reported)) >= 45
    # Subsample origin index by stride=2 on very long histories (>1500 days) to stay fast & reduce overlap
    stride = 2 if n_train > 1500 else 1

    for h in range(1, horizons + 1):
        if n_train - h < 30:
            continue
        idx_t = np.arange(0, n_train - h, stride)
        idx_f = idx_t + h

        base_p = prices[idx_t]
        fut_p = prices[idx_f]
        mask = (base_p > 0) & np.isfinite(base_p) & np.isfinite(fut_p)
        if use_reported_only:
            mask &= reported[idx_f]
        if not np.any(mask):
            continue

        idx_t_v = idx_t[mask]
        idx_f_v = idx_f[mask]
        rel_delta = (prices[idx_f_v] - prices[idx_t_v]) / prices[idx_t_v]
        h_col = np.full((len(idx_t_v), 1), float(h), dtype=float)

        x_chunks.append(np.hstack([h_col, state_mat[idx_t_v], exog_mat[idx_f_v]]))
        y_chunks.append(rel_delta)
        w_chunks.append(recency_w[idx_t_v])

    if not x_chunks:
        naive_rounded = np.round(np.clip(base_price, floor, ceiling) / round_step) * round_step
        return np.full(horizons, naive_rounded, dtype=float)

    X_train = np.vstack(x_chunks)
    y_raw = np.concatenate(y_chunks)
    w_train = np.concatenate(w_chunks)

    if len(y_raw) < 60 or float(np.std(y_raw)) < 1e-6:
        naive_rounded = np.round(np.clip(base_price, floor, ceiling) / round_step) * round_step
        return np.full(horizons, naive_rounded, dtype=float)

    clip_low = max(float(np.quantile(y_raw, 0.01)), -0.5)
    clip_high = min(float(np.quantile(y_raw, 0.99)), 0.8)
    y_train = np.clip(y_raw, clip_low, clip_high)

    params = {
        "objective": "reg:absoluteerror",
        "tree_method": "hist",
        "max_depth": 2,
        "learning_rate": 0.04,
        "min_child_weight": 25,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_lambda": 30.0 if is_volatile else 25.0,
        "reg_alpha": 1.0,
        "seed": 42,
        "nthread": 1,
        "verbosity": 0,
    }
    dtrain = xgb.DMatrix(X_train, label=y_train, weight=w_train)
    booster = xgb.train(params, dtrain, num_boost_round=35)

    # Batch-predict all 1..horizons in a single DMatrix call
    origin_vec = np.array([origin_state[c] for c in STATE_FEATURES], dtype=float)
    origin_rep = np.repeat(origin_vec.reshape(1, -1), horizons, axis=0)
    h_pred_col = np.arange(1, horizons + 1, dtype=float).reshape(-1, 1)
    exog_pred = target_exog_rows[EXOG_FEATURES].iloc[:horizons].to_numpy(dtype=float)
    X_pred = np.hstack([h_pred_col, origin_rep, exog_pred])

    pred_rels = booster.predict(xgb.DMatrix(X_pred))
    max_step = 0.35 if is_volatile else 0.20
    pred_rels = np.clip(pred_rels, -max_step, max_step)

    preds = base_price * (1.0 + pred_rels)
    preds = np.clip(preds, floor, ceiling)
    preds = np.round(preds / round_step) * round_step
    return preds


def evaluate_and_forecast_group(
    pasar: str,
    komoditas: str,
    group: pd.DataFrame,
    future_features: pd.DataFrame,
    cfg: dict[str, Any],
    horizons: int = 14,
) -> tuple[list[dict[str, Any]], dict[str, Any], pd.DataFrame]:
    """Run honest 14-day holdout validation (vs Naive Persistence) and final 14-day forecast."""
    group = group.sort_values("Tanggal").drop_duplicates(subset=["Tanggal"], keep="last").reset_index(drop=True)
    rule = get_commodity_rule(komoditas, cfg)
    floor = float(rule["floor"])
    ceiling = float(rule["ceiling"])
    is_volatile = bool(rule.get("volatile", False))
    unit = str(rule.get("unit", "per_kg"))
    med_price = float(group["Harga_Bersih"].median()) if not group.empty else floor
    round_step = get_round_step(unit, med_price)

    future_dates = future_features["Tanggal"].tolist()

    # Handle insufficient history honestly: forecast via Naive last price (0 NaN), mark metrics as NULL
    if len(group) <= 100:
        last_val = float(group["Harga_Bersih"].iloc[-1]) if not group.empty else floor
        fut_val = float(np.round(np.clip(last_val, floor, ceiling) / round_step) * round_step)
        f_rows = [
            {"Pasar": pasar, "Komoditas": komoditas, "Tanggal": d, "Harga_Prediksi": fut_val}
            for d in future_dates
        ]
        m_row = {
            "Pasar": pasar,
            "Komoditas": komoditas,
            "Unit": unit,
            "MAPE_Validasi": np.nan,
            "MAE_Validasi": np.nan,
            "sMAPE_Validasi": np.nan,
            "RMSE_Validasi": np.nan,
            "Naive_MAPE": np.nan,
            "Naive_MAE": np.nan,
            "Skill_Score_MAE": np.nan,
            "MAPE_All_Days": np.nan,
            "MAE_All_Days": np.nan,
            "Akurat_Count": 0,
            "Total_Count": 0,
            "Reported_Count": 0,
            "Eval_Status": "insufficient_data",
            "Model_Used": "naive_fallback",
        }
        return f_rows, m_row, pd.DataFrame()

    # Ensure calendar & state features are attached consistently
    group = add_calendar_features(group, date_col="Tanggal")
    group = _attach_origin_state_features(group)

    # 1. Holdout validation: last 14 days
    cutoff_date = group["Tanggal"].max() - pd.Timedelta(days=horizons)
    train_df = group[group["Tanggal"] <= cutoff_date].copy().reset_index(drop=True)
    test_df = group[group["Tanggal"] > cutoff_date].copy().reset_index(drop=True)

    if len(train_df) <= 60 or len(test_df) == 0:
        last_val = float(group["Harga_Bersih"].iloc[-1])
        fut_val = float(np.round(np.clip(last_val, floor, ceiling) / round_step) * round_step)
        f_rows = [
            {"Pasar": pasar, "Komoditas": komoditas, "Tanggal": d, "Harga_Prediksi": fut_val}
            for d in future_dates
        ]
        m_row = {
            "Pasar": pasar,
            "Komoditas": komoditas,
            "Unit": unit,
            "MAPE_Validasi": np.nan,
            "MAE_Validasi": np.nan,
            "sMAPE_Validasi": np.nan,
            "RMSE_Validasi": np.nan,
            "Naive_MAPE": np.nan,
            "Naive_MAE": np.nan,
            "Skill_Score_MAE": np.nan,
            "MAPE_All_Days": np.nan,
            "MAE_All_Days": np.nan,
            "Akurat_Count": 0,
            "Total_Count": 0,
            "Reported_Count": 0,
            "Eval_Status": "insufficient_data",
            "Model_Used": "naive_fallback",
        }
        return f_rows, m_row, pd.DataFrame()

    n_test = len(test_df)
    origin_val_row = train_df.iloc[-1]
    base_val_price = float(origin_val_row["Harga_Bersih"])
    origin_val_state = {c: float(origin_val_row[c]) for c in STATE_FEATURES}

    preds_test = _fit_predict_horizon_diff(
        train_df=train_df,
        origin_state=origin_val_state,
        base_price=base_val_price,
        target_exog_rows=test_df,
        horizons=n_test,
        floor=floor,
        ceiling=ceiling,
        round_step=round_step,
        is_volatile=is_volatile,
    )
    naive_test_val = float(np.round(np.clip(base_val_price, floor, ceiling) / round_step) * round_step)
    preds_naive_test = np.full(n_test, naive_test_val, dtype=float)

    test_df["yhat"] = preds_test
    test_df["yhat_naive"] = preds_naive_test
    if "Is_Reported" not in test_df.columns:
        test_df["Is_Reported"] = True

    rep_mask = test_df["Is_Reported"].astype(bool).to_numpy()
    reported_count = int(np.sum(rep_mask))

    all_metrics = _compute_metrics(test_df["Harga_Bersih"].to_numpy(), preds_test)

    if reported_count > 0:
        actual_rep = test_df.loc[rep_mask, "Harga_Bersih"].to_numpy(dtype=float)
        pred_rep = preds_test[rep_mask]
        naive_rep = preds_naive_test[rep_mask]

        xgb_m = _compute_metrics(actual_rep, pred_rep)
        naive_m = _compute_metrics(actual_rep, naive_rep)

        if naive_m["mae"] > 0:
            skill_mae = float(1.0 - (xgb_m["mae"] / naive_m["mae"]))
        else:
            skill_mae = 0.0 if xgb_m["mae"] == 0 else -1.0

        avg_rep = float(np.mean(actual_rep))
        min_tol = 500.0 if round_step == 100.0 else 1500.0
        tol = max(min_tol, 0.05 * avg_rep)
        akurat_days = int(np.sum(np.abs(actual_rep - pred_rep) <= tol))
        eval_status = "ok_reported"
    else:
        xgb_m = {"mape": np.nan, "mae": np.nan, "smape": np.nan, "rmse": np.nan}
        naive_m = {"mape": np.nan, "mae": np.nan, "smape": np.nan, "rmse": np.nan}
        skill_mae = np.nan
        akurat_days = 0
        eval_status = "no_reported_test_days"

    val_df = test_df[["Tanggal", "Harga_Bersih", "yhat", "yhat_naive", "Is_Reported"]].copy()
    val_df["Pasar"] = pasar
    val_df["Komoditas"] = komoditas
    val_df["Unit"] = unit

    # 2. Final 14-day forecast trained on all available history
    origin_fin_row = group.iloc[-1]
    base_fin_price = float(origin_fin_row["Harga_Bersih"])
    origin_fin_state = {c: float(origin_fin_row[c]) for c in STATE_FEATURES}

    preds_future = _fit_predict_horizon_diff(
        train_df=group,
        origin_state=origin_fin_state,
        base_price=base_fin_price,
        target_exog_rows=future_features,
        horizons=horizons,
        floor=floor,
        ceiling=ceiling,
        round_step=round_step,
        is_volatile=is_volatile,
    )

    f_rows = [
        {
            "Pasar": pasar,
            "Komoditas": komoditas,
            "Tanggal": future_dates[k],
            "Harga_Prediksi": float(preds_future[k]),
        }
        for k in range(horizons)
    ]

    m_row = {
        "Pasar": pasar,
        "Komoditas": komoditas,
        "Unit": unit,
        "MAPE_Validasi": xgb_m["mape"],
        "MAE_Validasi": xgb_m["mae"],
        "sMAPE_Validasi": xgb_m["smape"],
        "RMSE_Validasi": xgb_m["rmse"],
        "Naive_MAPE": naive_m["mape"],
        "Naive_MAE": naive_m["mae"],
        "Skill_Score_MAE": skill_mae,
        "MAPE_All_Days": all_metrics["mape"],
        "MAE_All_Days": all_metrics["mae"],
        "Akurat_Count": akurat_days,
        "Total_Count": reported_count,
        "Reported_Count": reported_count,
        "Eval_Status": eval_status,
        "Model_Used": "xgb_direct_diff",
    }
    return f_rows, m_row, val_df


def run_walkforward_backtest(
    df_gabungan: pd.DataFrame,
    cfg: dict[str, Any],
    cutoffs: list[str] | None = None,
    horizons: int = 14,
    max_workers: int = 8,
) -> pd.DataFrame:
    """Pre-compute multi-origin 14-day walk-forward backtest on 'Semua Pasar (Gabungan)'
    to replace the broken live >160-model post-deployment loop in app.py.
    """
    if df_gabungan.empty:
        return pd.DataFrame()

    max_dt = df_gabungan["Tanggal"].max()
    if cutoffs is None:
        # 4 non-overlapping 14-day windows post-deployment (Jul..Nov 2026)
        candidate_dates = ["2026-07-15", "2026-08-30", "2026-10-15", "2026-11-27"]
        cutoffs = [c for c in candidate_dates if pd.Timestamp(c) + pd.Timedelta(days=horizons) <= max_dt]

    tasks = []
    for komoditas, g in df_gabungan.groupby("Komoditas"):
        g_sorted = g.sort_values("Tanggal").drop_duplicates(subset=["Tanggal"], keep="last").reset_index(drop=True)
        if len(g_sorted) <= 120:
            continue
        g_sorted = add_calendar_features(g_sorted, date_col="Tanggal")
        g_sorted = _attach_origin_state_features(g_sorted)
        for c_str in cutoffs:
            tasks.append((komoditas, g_sorted, pd.Timestamp(c_str)))

    def _run_one(komoditas: str, g_df: pd.DataFrame, cutoff_ts: pd.Timestamp) -> list[dict[str, Any]]:
        rule = get_commodity_rule(komoditas, cfg)
        floor = float(rule["floor"])
        ceiling = float(rule["ceiling"])
        is_volatile = bool(rule.get("volatile", False))
        unit = str(rule.get("unit", "per_kg"))
        round_step = get_round_step(unit, float(g_df["Harga_Bersih"].median()))

        tr = g_df[g_df["Tanggal"] <= cutoff_ts].reset_index(drop=True)
        te = g_df[(g_df["Tanggal"] > cutoff_ts) & (g_df["Tanggal"] <= cutoff_ts + pd.Timedelta(days=horizons))].reset_index(drop=True)
        if len(tr) <= 60 or te.empty:
            return []

        origin_row = tr.iloc[-1]
        base_p = float(origin_row["Harga_Bersih"])
        origin_state = {c: float(origin_row[c]) for c in STATE_FEATURES}
        preds = _fit_predict_horizon_diff(
            train_df=tr,
            origin_state=origin_state,
            base_price=base_p,
            target_exog_rows=te,
            horizons=len(te),
            floor=floor,
            ceiling=ceiling,
            round_step=round_step,
            is_volatile=is_volatile,
        )
        naive_p = float(np.round(np.clip(base_p, floor, ceiling) / round_step) * round_step)
        rows = []
        for idx_r in range(len(te)):
            rows.append({
                "Cutoff": cutoff_ts.strftime("%Y-%m-%d"),
                "Tanggal": te["Tanggal"].iloc[idx_r],
                "Pasar": "Semua Pasar (Gabungan)",
                "Komoditas": komoditas,
                "Harga_Bersih": float(te["Harga_Bersih"].iloc[idx_r]),
                "yhat": float(preds[idx_r]),
                "yhat_naive": naive_p,
                "Is_Reported": bool(te["Is_Reported"].iloc[idx_r]) if "Is_Reported" in te.columns else True,
            })
        return rows

    all_rows: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futs = [ex.submit(_run_one, k, g_df, c_ts) for k, g_df, c_ts in tasks]
        for fut in as_completed(futs):
            all_rows.extend(fut.result())

    if not all_rows:
        return pd.DataFrame()
    return pd.DataFrame(all_rows).sort_values(["Komoditas", "Cutoff", "Tanggal"]).reset_index(drop=True)
