"""Generate a dynamic WhatsApp-formatted staple food price comparison report.

Rebuilt in Phase 5 to remove hardcoded dates (Sep 2026) and compute price shifts
from the cleansed dataset (`Harga_Bersih`, active commodities) so field typos
never distort the reported trends.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
CLEAN_CSV = BASE_DIR / "master_historis_pangan_cirebon_clean.csv"
RAW_CSV = BASE_DIR / "master_historis_pangan_cirebon.csv"

BULAN_ID = {
    1: "Januari", 2: "Februari", 3: "Maret", 4: "April",
    5: "Mei", 6: "Juni", 7: "Juli", 8: "Agustus",
    9: "September", 10: "Oktober", 11: "November", 12: "Desember",
}

MAIN_ITEMS = [
    "Beras Medium", "Beras Premium I", "Bawang Merah", "Bawang Putih",
    "Cabe Rawit Merah", "Cabe Merah Keriting", "Cabe Merah Biasa",
    "Minyak Goreng Curah", "Telur Ayam Broiler", "Daging Sapi Murni",
]


def fmt_tgl_id(ts: pd.Timestamp) -> str:
    return f"{ts.day:02d} {BULAN_ID[ts.month]} {ts.year}"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Buat laporan ringkas perbandingan harga pangan format WhatsApp.")
    parser.add_argument("--days", type=int, default=14, help="Jumlah hari ke belakang untuk pembanding (default: 14).")
    parser.add_argument("--as-of", type=str, default=None, help="Tanggal akhir laporan (YYYY-MM-DD). Default: tanggal terbaru di dataset.")
    parser.add_argument("--input", type=Path, default=None, help="Path CSV opsional (default: clean.csv jika ada, else master CSV).")
    return parser.parse_args()


def build_report(input_path: Path, days: int = 14, as_of: str | None = None) -> str:
    df = pd.read_csv(input_path, low_memory=False)
    df["Tanggal"] = pd.to_datetime(df["Tanggal"], errors="coerce")
    price_col = "Harga_Bersih" if "Harga_Bersih" in df.columns else "Harga"

    if "Is_Active" in df.columns:
        df = df[df["Is_Active"].astype(bool)].copy()

    if as_of:
        df = df[df["Tanggal"] <= pd.Timestamp(as_of)].copy()

    if df.empty:
        return "Data tidak tersedia untuk periode yang diminta."

    latest_date = df["Tanggal"].max()
    start_date = latest_date - pd.Timedelta(days=days)

    p_start = df[df["Tanggal"] == start_date].groupby("Komoditas")[price_col].mean()
    p_latest = df[df["Tanggal"] == latest_date].groupby("Komoditas")[price_col].mean()

    comp = []
    for comm in sorted(df["Komoditas"].unique()):
        if comm in p_start.index and comm in p_latest.index:
            v0 = float(p_start[comm])
            v1 = float(p_latest[comm])
            if v0 > 0 and pd.notna(v1):
                diff = v1 - v0
                pct = (diff / v0) * 100.0
                comp.append({"Komoditas": comm, "H_Awal": v0, "H_Akhir": v1, "Diff": diff, "Pct": pct})

    df_comp = pd.DataFrame(comp)
    if df_comp.empty:
        return f"Tidak ditemukan komoditas pembanding antara {fmt_tgl_id(start_date)} dan {fmt_tgl_id(latest_date)}."

    lines = [
        "*LAPORAN PERBANDINGAN HARGA PANGAN KABUPATEN CIREBON*",
        f"Periode: {fmt_tgl_id(start_date)} s.d. {fmt_tgl_id(latest_date)} ({days + 1} Hari)",
        f"Sumber: {'Data Bersih (Audit ETL v2)' if price_col == 'Harga_Bersih' else 'Data Mentah Master'}\n",
        f"*Lonjakan Harga Tertinggi ({days} Hari Terakhir):*",
    ]

    risers = df_comp[df_comp["Diff"] > 0].sort_values("Pct", ascending=False).head(5)
    if risers.empty:
        lines.append("• Tidak ada komoditas yang mengalami kenaikan.")
    else:
        for _, r in risers.iterrows():
            lines.append(f"• {r['Komoditas']}: Rp{int(round(r['H_Awal'])):,} -> Rp{int(round(r['H_Akhir'])):,} (+Rp{int(round(r['Diff'])):,} | +{r['Pct']:.1f}%)")

    lines.append(f"\n*Penurunan Harga Terbesar ({days} Hari Terakhir):*")
    fallers = df_comp[df_comp["Diff"] < 0].sort_values("Pct", ascending=True).head(5)
    if fallers.empty:
        lines.append("• Tidak ada komoditas yang mengalami penurunan.")
    else:
        for _, r in fallers.iterrows():
            lines.append(f"• {r['Komoditas']}: Rp{int(round(r['H_Awal'])):,} -> Rp{int(round(r['H_Akhir'])):,} (-Rp{int(round(abs(r['Diff']))):,} | {r['Pct']:.1f}%)")

    lines.append("\n*Tren Komoditas Pokok Utama (Rata-rata Pasar Aktif):*")
    for item in MAIN_ITEMS:
        match = df_comp[df_comp["Komoditas"] == item]
        if not match.empty:
            r = match.iloc[0]
            if round(r["Diff"]) == 0:
                diff_str = "(Stabil)"
            else:
                sign = "+" if r["Diff"] > 0 else "-"
                diff_str = f"({sign}Rp{int(round(abs(r['Diff']))):,} | {r['Pct']:+.1f}%)"
            lines.append(f"• {r['Komoditas']}: Rp{int(round(r['H_Akhir'])):,} {diff_str}")

    return "\n".join(lines)


def main() -> None:
    args = parse_args()
    src = args.input if args.input else (CLEAN_CSV if CLEAN_CSV.exists() else RAW_CSV)
    if not src.exists():
        print(f"File sumber tidak ditemukan: {src}")
        return
    print(build_report(src, days=args.days, as_of=args.as_of))


if __name__ == "__main__":
    main()
