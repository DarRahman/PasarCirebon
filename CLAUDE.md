# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Perintah Pengembangan (Development Commands)

* **Instalasi Dependensi**: `pip install -r requirements.txt`
* **Menjalankan Dashboard (Streamlit)**: `streamlit run app.py`
* **Pipeline Harian Penuh (Scrape + ETL + Training + Walk-Forward)**: `python update_harian.py`
* **ETL Lokal Saja (Tanpa Scraping / Training)**: `python update_harian.py --skip-scrape --etl-only`
* **Training & Evaluasi Saja (Dari `clean.csv`)**: `python update_harian.py --forecast-only`
* **Unit Test Otomatis**: `python tests/test_nlq_sandbox.py && python tests/test_etl_pipeline.py && python tests/test_forecasting.py`
* **Cek Sintaks Python**: `python -m py_compile app.py update_harian.py etl_rules.py calendar_features.py forecasting.py nlq_sandbox.py`

## Arsitektur & Struktur Kode (v2)

Proyek ini memisahkan backend pipeline (ETL & peramalan) dari antarmuka visual Streamlit secara modular:

1. **Tata Kelola & ETL (`config/commodities.json`, `etl_rules.py`, `update_harian.py`)**:
   * Skema tunggal `Harga`, karantina non-pangan dan anomali batch Juni 2026 ke `data/quarantine_rows.csv`, kanonisasi nama komoditas, serta batas `[floor, ceiling]` per satuan (`per_kg`, `per_butir`, `per_liter`, `per_bungkus`, `per_kaleng`, `per_kotak`).
   * Deteksi outlier berbasis `last_valid_price` + konsensus lintas-pasar dengan penyimpanan `Harga_Original` utuh (*Audit Trail*), `Anomaly_Reason`, `Is_Reported`, dan resampling rentang aktif.
   * Cuaca Open-Meteo dipisah antara arsip persisten (`data/weather_history.csv`) dan forecast 16 hari; sentimen berita dicatat harian di `data/sentiment_daily_log.csv`.

2. **Kalender & Pemodelan (`calendar_features.py`, `forecasting.py`)**:
   * Kalender hari raya Indonesia + Ramadan 2017-2030.
   * *Horizon-Conditioned Direct Differencing XGBoost* (`reg:absoluteerror`) dilatih pada hari laporan riil, lengkap dengan benchmark *Naive Persistence Baseline* dan *pre-computed* walk-forward backtest (`data/walkforward_backtest.csv`).

3. **Dashboard & NLQ Aman (`app.py`, `nlq_sandbox.py`)**:
   * Membaca hasil *pre-computed* (`forecast_14_hari.csv`, `validation_metrics.csv`, `validation_detail.csv`, `data/walkforward_backtest.csv`) tanpa melatih ulang model di browser, dengan deteksi *staleness* `clean.csv` via `mtime`.
   * Fitur Tanya Jawab AI (NLQ Text-to-Pandas) dieksekusi di dalam AST sandbox read-only (`nlq_sandbox.py`) yang memblokir seluruh metode I/O dan eksekusi dinamis.
