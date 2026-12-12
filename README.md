[English](README.md) | [Bahasa Indonesia](README.id.md)

# Cirebon Regency Food Price Monitoring & Forecasting

This project delivers a data science system for monitoring, auditing data quality, and forecasting staple food prices across Cirebon Regency, Indonesia. Designed as a production-ready dashboard, it helps the public understand market dynamics while enabling local agencies to detect field price reporting anomalies.

---

## Tech Stack

* **Data Analysis & Governance**: `pandas`, `numpy`, and `config/commodities.json` (unit-aware domain rules, canonical naming, quarantine windows, and Audit Trail preservation).
* **Machine Learning Modeling**: `xgboost` (Horizon-Conditioned Direct Differencing with L1 loss) and `scikit-learn`.
* **Visualization & Dashboard**: `streamlit` and `plotly` (interactive time series, anomaly audit trail, market disparity, and pre-computed walk-forward charts).
* **Scraping & External APIs**: `requests`, `beautifulsoup4`, and `lxml` (Kemendag Kepokmas Cirebon portal, Open-Meteo Archive + Forecast API, and Google News RSS).
* **NLQ Security**: AST-validated read-only sandbox (`nlq_sandbox.py`) for safe Text-to-Pandas execution.

---

## System Architecture & Components

The system decouples backend data processing (ETL/Modeling) from the Streamlit frontend so the dashboard serves pre-computed forecasts without client-side retraining overhead:

1. **Automated Scraping, ETL & Forecasting Pipeline (`update_harian.py`)**
   * Scheduled via GitHub Actions (`.github/workflows/daily_update.yml`) daily at **13:17 WIB (06:17 UTC)** with a backup check at **20:23 WIB (13:23 UTC)** that skips duplicate commits when no new market rows arrive.
   * Fetches daily staple food prices from the official Kemendag Kepokmas Cirebon portal (with retry/backoff and cross-month lookback on days 1-5 of each month).
   * Delegates cleansing to `etl_rules.py`, calendar features to `calendar_features.py`, and direct differencing modeling/evaluation to `forecasting.py`.

2. **Interactive Dashboard (`app.py`)**
   * Automatically detects local `clean.csv` staleness against `master_historis_pangan_cirebon.csv` via file `mtime`.
   * Serves pre-computed 14-day forecasts, honest holdout metrics vs Naive Persistence Baseline, and pre-computed 2026 walk-forward backtests.
   * Key pages: Actual Price Trends, Anomaly Detection (Audit Trail), 14-Day Forecasting, Market Disparity & Correlation, Data Quality Diagnostics, and AI Q&A (NLQ Text-to-Pandas).

---

## Data Cleansing & Anomaly Detection Methodology

Raw surveyor inputs frequently contain typos, missing zeroes, unit mismatches, or non-food rows. The pipeline (`etl_rules.py` + `config/commodities.json`) processes incoming data through:

* **Non-Food & Corrupted Batch Quarantine**: Separates non-food items (`Gas Elpiji`, `Besi Beton 10 mm`, `Kayu Meranti`) and corrupted June 2026 batch rows into `data/quarantine_rows.csv`, while canonicalizing duplicate commodity names.
* **Magnitude & Unit-Aware Domain Bounds**: Scales values `< Rp 200` by `1,000` (missing three zeroes) and validates every commodity against explicit unit-specific `[floor, ceiling]` bounds (`per_kg`, `per_butir`, `per_liter`, `per_bungkus`, `per_kaleng`, `per_kotak`).
* **Stateful `last_valid_price` Outlier Detection**: Evaluates IQR and percentage jumps against the last valid reported price with multi-day gap scaling and a **cross-market consensus guard** (if at least 3 markets move together on the same date, the shock is preserved as real market movement).
* **Full Audit Trail Preservation**: Stores `Harga_Original` *before* domain filtering, alongside `Anomaly_Reason`, `Is_Reported`, `Is_Active`, and `Unit`.
* **Active-Range Resampling**: Resamples each `(Pasar, Komoditas)` pair strictly within its valid window (no global 9-year backfill on new items, and inactive pairs >90 days stop at their last real report).

---

## Forecasting Model: 14-Day XGBoost Direct Differencing

Traditional market food prices fluctuate across inflation regimes where raw level tree models struggle to extrapolate. The system predicts **relative price changes** `(y_{t+h} - y_t) / y_t` over a **14-day horizon** using a regularized Horizon-Conditioned XGBoost model (`objective="reg:absoluteerror"`) trained on real reported target days (`Is_Reported == True`):

* **Weather Drivers (Open-Meteo Archive + Forecast)**: Persistent cached archive (`data/weather_history.csv`) merged with 16-day forecast (`Curah_Hujan` and `Suhu_Rata`).
* **Indonesian Calendar & Ramadan (2017-2030)**: Centralized in `calendar_features.py` (`Hari_Dalam_Tahun`, `Hari_Dalam_Minggu`, `Jarak_Ke_Hari_Raya`, `Is_Ramadan`, `Is_Pre_Holiday_14d`, `Is_Post_Holiday_7d`).
* **Policy & Institutional Demand**: `MBG_Aktif` (Free Nutritious Meal program school-day proxy).
* **Scale-Invariant Momentum & Mean-Reversion State**: Relative deltas (`1d`, `2d`, `7d`), rolling volatility (`7d`), and gaps against `7d`, `30d`, and `90d` rolling means.
* **Daily News Sentiment Log**: Stored incrementally per date in `data/sentiment_daily_log.csv` for live dashboard context without back-stamping historical training rows.

---

## Honest Validation & Benchmark vs Naive Persistence Baseline

All primary validation metrics (`MAPE`, `MAE`, `sMAPE`, `RMSE`, and `Skill_Score_MAE`) are computed strictly on **real reported market days (`Is_Reported == True`)** and benchmarked against a **Naive Persistence Baseline** (holding the last known price constant). Pairs with zero reported days in the test window are marked `no_reported_test_days` (`NaN`) rather than reporting fake `0.00%` error.

Latest benchmark summary (data through `2026-12-11`):
* **14-Day Holdout (334 active pairs, reported days only)**: XGBoost Direct Differencing achieves **Mean MAPE 2.68% / MAE Rp 874.3** vs Naive Baseline **2.66% / Rp 875.6** (down from 4.35% / Rp 1,368.1 on the legacy level model).
* **2026 Multi-Cutoff Walk-Forward Backtest (4 cutoffs, Gabungan, 3,696 rows)**: XGBoost achieves **Mean APE 1.85% / MAE Rp 555.2**, outperforming Naive Baseline (**1.90% / Rp 568.1**).
* **Production Forecast Integrity**: **0 `NaN`** values across all 4,984 rows in `forecast_14_hari.csv`.

---

## Local Installation & Execution

### 1. Prerequisites
Ensure Python 3.10+ is installed, then install all dependencies:
```bash
pip install -r requirements.txt
```

### 2. Run the ETL & Forecasting Pipeline
```bash
python update_harian.py
```
Optional CLI flags:
* `python update_harian.py --skip-scrape --etl-only` (rebuild `clean.csv` and weather cache locally without scraping or training)
* `python update_harian.py --forecast-only` (retrain models, holdout metrics, and 2026 walk-forward backtest from existing `clean.csv`)

### 3. Run Automated Tests
```bash
python tests/test_nlq_sandbox.py
python tests/test_etl_pipeline.py
python tests/test_forecasting.py
```

### 4. Launch the Dashboard
```bash
streamlit run app.py
```
Open `http://localhost:8501` in your browser.

---

## Repository Structure

* `app.py`: Streamlit dashboard and NLQ Text-to-Pandas interface.
* `update_harian.py`: Main daily ETL, weather cache, and forecasting orchestrator.
* `etl_rules.py`: Data consolidation, quarantine, canonicalization, and stateful outlier cleaning.
* `calendar_features.py`: Indonesian holidays and Ramadan feature generator (2017-2030).
* `forecasting.py`: Horizon-Conditioned Direct Differencing XGBoost trainer, Naive benchmark, and walk-forward backtester.
* `nlq_sandbox.py`: Strict AST read-only sandbox for NLQ expression execution.
* `config/commodities.json`: Commodity units, `[floor, ceiling]` bounds, non-food filters, and canonical name mapping.
* `tests/`: Automated unit test suites (`test_nlq_sandbox.py`, `test_etl_pipeline.py`, `test_forecasting.py`).
* `master_historis_pangan_cirebon.csv`: Single-schema master historical price dataset.
* `forecast_14_hari.csv`, `validation_metrics.csv`, `validation_detail.csv`: Pre-computed 14-day forecasts and honest evaluation logs.
* `data/`: Persistent caches and audit artifacts (`weather_history.csv`, `sentiment_daily_log.csv`, `quarantine_rows.csv`, `walkforward_backtest.csv`).
