"""Unit tests for Fase 3 calendar features, Gabungan skew fix, differencing XGBoost, and honest evaluation."""

import os
import sys
import unittest

import numpy as np
import pandas as pd

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from calendar_features import add_calendar_features
from etl_rules import load_commodity_config
from forecasting import build_combined_market_df, evaluate_and_forecast_group


class TestForecastingPhase3(unittest.TestCase):
    def setUp(self):
        self.cfg = load_commodity_config()

    def test_calendar_ramadan_and_non_negative_through_2030(self):
        dates = pd.DataFrame({
            "Tanggal": pd.to_datetime([
                "2026-03-01",  # inside Ramadan 2026
                "2026-03-10",  # inside Ramadan & H-10 before Idulfitri 2026-03-20
                "2026-03-23",  # H+3 after Idulfitri 2026-03-20
                "2028-06-15",  # post-2027 must stay non-negative
                "2030-12-20",  # late 2030 must stay non-negative
            ])
        })
        out = add_calendar_features(dates)
        self.assertEqual(out.loc[0, "Is_Ramadan"], 1)
        self.assertEqual(out.loc[1, "Is_Ramadan"], 1)
        self.assertEqual(out.loc[1, "Is_Pre_Holiday_14d"], 1)
        self.assertEqual(out.loc[1, "Jarak_Ke_Hari_Raya"], 10)
        self.assertEqual(out.loc[2, "Is_Post_Holiday_7d"], 1)
        self.assertTrue((out["Jarak_Ke_Hari_Raya"] >= 0).all())

    def test_combined_market_recomputes_rolling_without_skew(self):
        dates = pd.date_range("2026-01-01", periods=20, freq="D")
        rows = []
        for idx, d in enumerate(dates):
            for m, offset in [("Pasar Sumber", 0.0), ("Pasar Ciledug", 1000.0)]:
                rows.append({
                    "Tanggal": d,
                    "Pasar": m,
                    "Komoditas": "Beras Medium",
                    "Harga_Bersih": 13000.0 + offset + idx * 100.0,
                    "Curah_Hujan": 5.0,
                    "Suhu_Rata": 27.5,
                    "MBG_Aktif": 0,
                    "Is_Imputed": False,
                    "Is_Reported": idx % 2 == 0,
                    "Unit": "per_kg",
                    "Is_Active": True,
                })
        df_gab = build_combined_market_df(pd.DataFrame(rows))
        self.assertIn("Rolling_Mean_7", df_gab.columns)
        self.assertIn("Rolling_Std_7", df_gab.columns)
        self.assertEqual(int(df_gab["Rolling_Mean_7"].isna().sum()), 0)
        self.assertEqual(int(df_gab["Rolling_Std_7"].isna().sum()), 0)
        self.assertGreater(df_gab["Rolling_Mean_7"].iloc[-1], 13000.0)
        self.assertGreater(df_gab["Rolling_Std_7"].iloc[-1], 0.0)

    def test_differencing_extrapolates_new_inflation_regime(self):
        # 200 days at Rp 10,000 then jumps to Rp 20,000 for 40 days -> differencing must stay near 20,000!
        dates = pd.date_range("2026-01-01", periods=240, freq="D")
        prices = [10000.0] * 200 + [20000.0] * 40
        g = pd.DataFrame({
            "Tanggal": dates,
            "Pasar": "Pasar Sumber",
            "Komoditas": "Beras Medium",
            "Harga_Bersih": prices,
            "Curah_Hujan": np.linspace(0.0, 10.0, 240),
            "Suhu_Rata": np.full(240, 27.0),
            "MBG_Aktif": np.zeros(240, dtype=int),
            "Is_Reported": np.ones(240, dtype=bool),
            "Unit": "per_kg",
        })
        fut_dates = pd.date_range(dates.max() + pd.Timedelta(days=1), periods=14, freq="D")
        fut = add_calendar_features(pd.DataFrame({
            "Tanggal": fut_dates,
            "Curah_Hujan": np.zeros(14),
            "Suhu_Rata": np.full(14, 27.0),
            "MBG_Aktif": np.zeros(14, dtype=int),
        }))
        f_rows, m_row, val_df = evaluate_and_forecast_group("Pasar Sumber", "Beras Medium", g, fut, self.cfg, horizons=14)
        preds = [r["Harga_Prediksi"] for r in f_rows]
        self.assertEqual(len(preds), 14)
        # Must remain near the new 20,000 regime (not pulled back down to 10,000!)
        self.assertGreater(min(preds), 17500.0)
        self.assertEqual(m_row["Eval_Status"], "ok_reported")
        self.assertFalse(pd.isna(m_row["Naive_MAPE"]))
        self.assertIn("yhat_naive", val_df.columns)

    def test_insufficient_or_unreported_never_fakes_zero_mape(self):
        dates = pd.date_range("2026-01-01", periods=150, freq="D")
        # Zero reported days in the last 14 days!
        reported = [True] * 136 + [False] * 14
        g = pd.DataFrame({
            "Tanggal": dates,
            "Pasar": "Pasar Jamblang",
            "Komoditas": "Telur Ayam Kampung",
            "Harga_Bersih": np.full(150, 3000.0),
            "Curah_Hujan": np.zeros(150),
            "Suhu_Rata": np.full(150, 27.0),
            "MBG_Aktif": np.zeros(150, dtype=int),
            "Is_Reported": reported,
            "Unit": "per_butir",
        })
        fut_dates = pd.date_range(dates.max() + pd.Timedelta(days=1), periods=14, freq="D")
        fut = add_calendar_features(pd.DataFrame({
            "Tanggal": fut_dates,
            "Curah_Hujan": np.zeros(14),
            "Suhu_Rata": np.full(14, 27.0),
            "MBG_Aktif": np.zeros(14, dtype=int),
        }))
        f_rows, m_row, _ = evaluate_and_forecast_group("Pasar Jamblang", "Telur Ayam Kampung", g, fut, self.cfg, horizons=14)
        self.assertEqual(m_row["Eval_Status"], "no_reported_test_days")
        self.assertTrue(pd.isna(m_row["MAPE_Validasi"]))
        self.assertEqual(m_row["Akurat_Count"], 0)
        self.assertEqual(m_row["Reported_Count"], 0)
        # Forecast must still be valid Rp 3,000 (0 NaN)
        self.assertTrue(all(r["Harga_Prediksi"] == 3000.0 for r in f_rows))


if __name__ == "__main__":
    unittest.main(verbosity=2)
