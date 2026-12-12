"""Unit tests for the AST-based NLQ sandbox."""

import os
import sys
import unittest

import numpy as np
import pandas as pd

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from nlq_sandbox import SandboxSecurityError, validate_and_eval


class TestNLQSandbox(unittest.TestCase):
    def setUp(self):
        self.df = pd.DataFrame({
            "Tanggal": pd.to_datetime(["2026-12-01", "2026-12-02", "2026-12-01", "2026-12-02"]),
            "Pasar": ["Pasar Sumber", "Pasar Sumber", "Pasar Ciledug", "Pasar Ciledug"],
            "Komoditas": ["Bawang Merah", "Bawang Merah", "Beras Medium", "Beras Medium"],
            "Harga_Bersih": [35000.0, 36000.0, 13000.0, 13500.0],
            "Is_Imputed": [False, False, True, False],
        })
        self.forecast_df = pd.DataFrame({
            "Tanggal": pd.to_datetime(["2026-12-12", "2026-12-13"]),
            "Harga_Prediksi": [36500.0, 37000.0],
        })
        self.ctx = {
            "df": self.df,
            "pd": pd,
            "np": np,
            "get_forecast": lambda c, m: (self.forecast_df, 1.5, 500.0, pd.DataFrame(), pd.DataFrame()),
        }

    def test_valid_queries_succeed(self):
        res1 = validate_and_eval(
            "df[(df['Pasar']=='Pasar Sumber') & (df['Komoditas']=='Bawang Merah')]['Harga_Bersih'].mean()",
            self.ctx,
        )
        self.assertAlmostEqual(res1, 35500.0)

        res2 = validate_and_eval(
            "df[df['Tanggal']=='2026-12-01'].sort_values('Harga_Bersih').iloc[0]['Pasar']",
            self.ctx,
        )
        self.assertEqual(res2, "Pasar Ciledug")

        res3 = validate_and_eval("get_forecast('Bawang Merah', 'Pasar Sumber')[0]", self.ctx)
        self.assertEqual(len(res3), 2)

        res4 = validate_and_eval("df.groupby('Pasar')['Harga_Bersih'].agg(['min', 'max'])", self.ctx)
        self.assertIn("min", res4.columns)
        self.assertIn("max", res4.columns)

        res5 = validate_and_eval("round(np.mean(df['Harga_Bersih']), 2)", self.ctx)
        self.assertAlmostEqual(res5, 24375.0)

    def test_blocks_pandas_io_escape(self):
        attacks = [
            "pd.read_csv('master_historis_pangan_cirebon.csv')",
            "pd.read_table('.env')",
            "pd.read_json('x.json')",
            "df.to_csv('pwned.csv')",
            "df.to_pickle('pwned.pkl')",
            "df.to_json('pwned.json')",
            "df.to_parquet('pwned.parquet')",
            "np.load('x.npy')",
            "np.save('x.npy', df.values)",
        ]
        for expr in attacks:
            with self.subTest(expr=expr):
                with self.assertRaises(SandboxSecurityError):
                    validate_and_eval(expr, self.ctx)

    def test_blocks_code_execution_and_dunder_escape(self):
        attacks = [
            "__import__('os').system('echo hi')",
            "open('app.py').read()",
            "eval('1+1')",
            "exec('import os')",
            "().__class__.__bases__[0].__subclasses__()",
            "df.__class__.__mro__",
            "df.eval('Harga_Bersih + 1')",
            "df.query('Harga_Bersih > 0')",
            "df.pipe(lambda x: x)",
            "df.apply(lambda x: x)",
            "df.sort_values('Harga_Bersih', inplace=True)",
            "(lambda: 1)()",
            "1 + 1; import os",
            "10 ** 1000000",
        ]
        for expr in attacks:
            with self.subTest(expr=expr):
                with self.assertRaises(SandboxSecurityError):
                    validate_and_eval(expr, self.ctx)


if __name__ == "__main__":
    unittest.main(verbosity=2)
