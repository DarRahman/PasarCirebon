"""Unit tests for Fase 2 ETL governance, quarantine, outlier detection, and Audit Trail."""

import os
import sys
import unittest

import numpy as np
import pandas as pd

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from etl_rules import (
    clean_and_detect_outliers,
    filter_and_canonicalize,
    load_commodity_config,
)


class TestETLPipeline(unittest.TestCase):
    def setUp(self):
        self.cfg = load_commodity_config()

    def test_quarantine_non_food_and_june_2026_and_canonicalize(self):
        raw = pd.DataFrame([
            {"Pasar": "Pasar Sumber", "Tanggal": "2026-06-10", "Komoditas": "Gas Elpiji", "Harga_Numerik": 20000, "Harga": 20000},
            {"Pasar": "Pasar Sumber", "Tanggal": "2026-06-10", "Komoditas": "Besi Beton 10 mm", "Harga_Numerik": 20000, "Harga": 20000},
            {"Pasar": "Pasar Sumber", "Tanggal": "2026-06-10", "Komoditas": "Kangkung", "Harga_Numerik": 170000, "Harga": 170000},
            {"Pasar": "Pasar Sumber", "Tanggal": "2026-06-10", "Komoditas": "Tepung Terigu Segitiga Biru", "Harga_Numerik": 120000, "Harga": 120000},
            {"Pasar": "Pasar Sumber", "Tanggal": "2026-12-01", "Komoditas": "Gula Pasir lokal", "Harga_Numerik": np.nan, "Harga": 17500},
            {"Pasar": "Pasar Sumber", "Tanggal": "2026-12-01", "Komoditas": "Bawang putih Katingan", "Harga_Numerik": np.nan, "Harga": 40000},
            {"Pasar": "Pasar Sumber", "Tanggal": "2025-05-01", "Komoditas": "Segitiga Biru", "Harga_Numerik": 12000, "Harga": np.nan},
        ])
        valid, quar = filter_and_canonicalize(raw, self.cfg)
        self.assertEqual(len(quar), 4)
        self.assertEqual(len(valid), 3)
        self.assertNotIn("Harga_Numerik", valid.columns)
        self.assertEqual(
            set(valid["Komoditas"]),
            {"Gula Pasir Lokal", "Bawang Putih Katingan", "Tepung Terigu Segi Tiga Biru"},
        )
        # Ensure legacy Harga_Numerik value survived consolidation into Harga
        tepung_row = valid[valid["Komoditas"] == "Tepung Terigu Segi Tiga Biru"].iloc[0]
        self.assertEqual(tepung_row["Harga"], 12000.0)

    def test_telur_per_butir_and_ayam_kampung_preserved(self):
        dates = pd.date_range("2026-12-01", periods=10, freq="D")
        rows = []
        for d in dates:
            rows.append({"Pasar": "Pasar Sumber", "Tanggal": d, "Komoditas": "Telur Ayam Kampung", "Harga": 3000.0})
            rows.append({"Pasar": "Pasar Sumber", "Tanggal": d, "Komoditas": "Daging Ayam Kampung", "Harga": 70000.0})
        # Inject one genuine typo on day 5
        rows[8]["Harga"] = 30000.0  # Telur Ayam Kampung typo Rp 30k/butir
        rows[9]["Harga"] = 320000.0  # Daging Ayam Kampung typo Rp 320k/kg

        df_clean = clean_and_detect_outliers(pd.DataFrame(rows), self.cfg)
        telur = df_clean[df_clean["Komoditas"] == "Telur Ayam Kampung"]
        ayam = df_clean[df_clean["Komoditas"] == "Daging Ayam Kampung"]

        self.assertEqual(telur["Harga_Bersih"].median(), 3000.0)
        self.assertEqual(telur["Is_Imputed"].sum(), 1)
        self.assertEqual(telur.loc[telur["Is_Imputed"], "Harga_Original"].iloc[0], 30000.0)
        self.assertEqual(telur.loc[telur["Is_Imputed"], "Anomaly_Reason"].iloc[0], "above_ceiling")

        self.assertEqual(ayam["Harga_Bersih"].median(), 70000.0)
        self.assertEqual(ayam["Is_Imputed"].sum(), 1)
        self.assertEqual(ayam.loc[ayam["Is_Imputed"], "Harga_Original"].iloc[0], 320000.0)
        self.assertEqual(ayam.loc[ayam["Is_Imputed"], "Anomaly_Reason"].iloc[0], "above_ceiling")

    def test_last_valid_price_catches_outlier_after_missing_day(self):
        # Day 1..4: Rp 14.000, Day 5: MISSING, Day 6: Rp 24.000 (71% jump typo within [7k,25k] ceiling!), Day 7: Rp 14.000
        rows = [
            {"Pasar": "Pasar Sumber", "Tanggal": "2026-12-01", "Komoditas": "Beras Medium", "Harga": 14000.0},
            {"Pasar": "Pasar Sumber", "Tanggal": "2026-12-02", "Komoditas": "Beras Medium", "Harga": 14000.0},
            {"Pasar": "Pasar Sumber", "Tanggal": "2026-12-03", "Komoditas": "Beras Medium", "Harga": 14000.0},
            {"Pasar": "Pasar Sumber", "Tanggal": "2026-12-04", "Komoditas": "Beras Medium", "Harga": 14000.0},
            # 2026-12-05 missing
            {"Pasar": "Pasar Sumber", "Tanggal": "2026-12-06", "Komoditas": "Beras Medium", "Harga": 24000.0},
            {"Pasar": "Pasar Sumber", "Tanggal": "2026-12-07", "Komoditas": "Beras Medium", "Harga": 14000.0},
        ]
        df_clean = clean_and_detect_outliers(pd.DataFrame(rows), self.cfg)
        day6 = df_clean[df_clean["Tanggal"] == "2026-12-06"].iloc[0]
        self.assertTrue(day6["Is_Imputed"])
        self.assertEqual(day6["Harga_Original"], 24000.0)
        self.assertEqual(day6["Harga_Bersih"], 14000.0)
        self.assertIn(day6["Anomaly_Reason"], {"pct_jump", "iqr_jump"})

        # Day 5 missing report must have Is_Reported=False, Is_Imputed=False, Harga_Original=NaN
        day5 = df_clean[df_clean["Tanggal"] == "2026-12-05"].iloc[0]
        self.assertFalse(day5["Is_Reported"])
        self.assertFalse(day5["Is_Imputed"])
        self.assertTrue(pd.isna(day5["Harga_Original"]))

    def test_cross_market_consensus_preserves_real_market_shock(self):
        # 4 markets all report Cabe Rawit Merah jumping from 40k to 80k on day 5 (real shock, not typo!)
        markets = ["Pasar Sumber", "Pasar Ciledug", "Pasar Babakan", "Pasar Palimanan"]
        rows = []
        for m in markets:
            for day, price in [("2026-12-01", 40000), ("2026-12-02", 40000), ("2026-12-03", 40000), ("2026-12-04", 40000), ("2026-12-05", 80000)]:
                rows.append({"Pasar": m, "Tanggal": day, "Komoditas": "Cabe Rawit Merah", "Harga": float(price)})
        df_clean = clean_and_detect_outliers(pd.DataFrame(rows), self.cfg)
        day5 = df_clean[df_clean["Tanggal"] == "2026-12-05"]
        self.assertEqual(day5["Is_Imputed"].sum(), 0)
        self.assertTrue((day5["Harga_Bersih"] == 80000.0).all())

    def test_no_global_9_year_bfill_and_inactive_stops_at_last_report(self):
        rows = [
            # Active commodity spanning 2020..2026
            {"Pasar": "Pasar Sumber", "Tanggal": "2020-01-01", "Komoditas": "Beras Medium", "Harga": 12000.0},
            {"Pasar": "Pasar Sumber", "Tanggal": "2026-12-10", "Komoditas": "Beras Medium", "Harga": 14000.0},
            # Inactive historical commodity spanning only 2023-01-01..2023-01-05
            {"Pasar": "Pasar Sumber", "Tanggal": "2023-01-01", "Komoditas": "Gula Impor", "Harga": 14000.0},
            {"Pasar": "Pasar Sumber", "Tanggal": "2023-01-05", "Komoditas": "Gula Impor", "Harga": 14500.0},
        ]
        df_clean = clean_and_detect_outliers(pd.DataFrame(rows), self.cfg, active_window_days=90)
        gula = df_clean[df_clean["Komoditas"] == "Gula Impor"]
        # Must NOT be backfilled to 2020 nor forward-filled to 2026!
        self.assertEqual(len(gula), 5)
        self.assertEqual(gula["Tanggal"].min(), pd.Timestamp("2023-01-01"))
        self.assertEqual(gula["Tanggal"].max(), pd.Timestamp("2023-01-05"))
        self.assertTrue((gula["Is_Active"] == False).all())

    def test_zero_valid_pair_excluded_and_no_clean_nans(self):
        rows = [
            {"Pasar": "Pasar Sumber", "Tanggal": "2026-12-01", "Komoditas": "Beras Medium", "Harga": 13000.0},
            {"Pasar": "Pasar Sumber", "Tanggal": "2026-12-10", "Komoditas": "Beras Medium", "Harga": 13500.0},
            # Sparse pair with 2 rows both violating ceiling (Margarine Simas ceiling=20000)
            {"Pasar": "Pasar Babakan", "Tanggal": "2018-01-01", "Komoditas": "Margarine Simas", "Harga": 24000.0},
            {"Pasar": "Pasar Babakan", "Tanggal": "2018-01-02", "Komoditas": "Margarine Simas", "Harga": 24000.0},
        ]
        df_clean = clean_and_detect_outliers(pd.DataFrame(rows), self.cfg)
        self.assertEqual(int(df_clean["Harga_Bersih"].isna().sum()), 0)
        self.assertTrue(df_clean[df_clean["Komoditas"] == "Margarine Simas"].empty)


if __name__ == "__main__":
    unittest.main(verbosity=2)
