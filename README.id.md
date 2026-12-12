[English](README.md) | [Bahasa Indonesia](README.id.md)

# Pemantauan & Peramalan Harga Pangan Kabupaten Cirebon

Proyek ini menyajikan sistem pemantauan, audit kualitas data, dan peramalan harga bahan pangan pokok di Kabupaten Cirebon berbasis Data Science. Dirancang sebagai dashboard siap pakai untuk membantu masyarakat memahami dinamika harga pasar sekaligus membantu instansi terkait mendeteksi anomali pelaporan harga di lapangan.

---

## Teknologi & Pustaka (Tech Stack)

* **Analisis & Tata Kelola Data**: `pandas`, `numpy`, dan `config/commodities.json` (aturan batas harga per satuan, kanonisasi nama komoditas, jendela karantina, dan Audit Trail).
* **Pemodelan Machine Learning**: `xgboost` (*Horizon-Conditioned Direct Differencing* dengan L1 loss) dan `scikit-learn`.
* **Visualisasi & Dashboard**: `streamlit` dan `plotly` (grafik runtun waktu interaktif, audit trail anomali, disparitas pasar, serta evaluasi *walk-forward* pre-computed).
* **Scraping & API Eksternal**: `requests`, `beautifulsoup4`, dan `lxml` (portal Kemendag Kepokmas Cirebon, Open-Meteo Archive + Forecast API, serta Google News RSS).
* **Keamanan NLQ**: Sandbox read-only berbasis AST (`nlq_sandbox.py`) untuk mengeksekusi query Text-to-Pandas secara aman.

---

## Komponen & Arsitektur Sistem

Sistem memisahkan pipeline pengolahan data/pemodelan dari antarmuka Streamlit agar dashboard menyajikan hasil peramalan secara instan tanpa membebani browser dengan pelatihan ulang model:

1. **Pipeline ETL, Scraping & Peramalan Otomatis (`update_harian.py`)**
   * Berjalan otomatis via GitHub Actions (`.github/workflows/daily_update.yml`) setiap hari pukul **13:17 WIB (06:17 UTC)** dengan jadwal cadangan pukul **20:23 WIB (13:23 UTC)** yang melewati commit duplikat jika tidak ada baris harga baru.
   * Menarik data harian dari portal resmi Kemendag Kepokmas Kabupaten Cirebon (dengan retry/backoff dan penarikan lintas bulan pada tanggal 1-5 setiap bulan).
   * Mendelegasikan pembersihan data ke `etl_rules.py`, fitur kalender ke `calendar_features.py`, serta pemodelan dan evaluasi ke `forecasting.py`.

2. **Dashboard Interaktif (`app.py`)**
   * Mendeteksi otomatis apakah `master_historis_pangan_cirebon_clean.csv` lokal sudah basi dibanding `master_historis_pangan_cirebon.csv` berdasarkan `mtime`.
   * Menyajikan hasil peramalan 14 hari *pre-computed*, metrik validasi jujur terhadap *Naive Persistence Baseline*, serta hasil *walk-forward backtest* 2026.
   * Halaman utama: Tren Harga Aktual, Deteksi Anomali (Audit Trail), Peramalan Harga 14 Hari, Disparitas & Korelasi Pasar, Kualitas Data, dan Tanya Jawab AI (NLQ Text-to-Pandas).

---

## Metodologi Pembersihan Data & Deteksi Anomali

Data mentah survei pasar sering mengandung salah ketik nominal, pencampuran satuan, atau komoditas non-pangan. Pipeline (`etl_rules.py` + `config/commodities.json`) membersihkan data melalui:

* **Karantina Non-Pangan & Anomali Batch**: Memisahkan barang non-pangan (`Gas Elpiji`, `Besi Beton 10 mm`, `Kayu Meranti`) dan anomali batch Juni 2026 ke `data/quarantine_rows.csv`, sekaligus menyatukan nama komoditas duplikat secara kanonik.
* **Koreksi Skala & Batas Domain per Satuan**: Mengalikan nilai `< Rp 200` dengan `1.000` (kasus kurang tiga angka nol) dan memeriksa setiap komoditas terhadap batas realistis `[floor, ceiling]` sesuai satuannya (`per_kg`, `per_butir`, `per_liter`, `per_bungkus`, `per_kaleng`, `per_kotak`).
* **Deteksi Outlier `last_valid_price`**: Mengevaluasi lonjakan IQR dan persentase terhadap harga valid terakhir dengan skala toleransi jeda hari dan **penjaga konsensus lintas-pasar** (jika minimal 3 pasar melonjak searah pada tanggal yang sama, dianggap pergerakan pasar riil dan tidak dihapus).
* **Audit Trail Utuh**: Menyimpan `Harga_Original` *sebelum* filter `[floor, ceiling]` beserta kolom `Anomaly_Reason`, `Is_Reported`, `Is_Active`, dan `Unit`.
* **Resampling Rentang Aktif**: Melakukan resampling setiap pasangan `(Pasar, Komoditas)` hanya pada rentang aktifnya (tanpa *backfill* global 9 tahun pada komoditas baru, dan pasangan tidak aktif >90 hari berhenti di laporan terakhirnya).

---

## Model Peramalan: XGBoost Direct Differencing 14 Hari

Model pohon keputusan pada level harga mentah sulit mengekstrapolasi rezim inflasi baru. Sistem ini memprediksi **perubahan harga relatif** `(y_{t+h} - y_t) / y_t` untuk horizon **14 hari ke depan** menggunakan *Horizon-Conditioned XGBoost* terregularisasi (`objective="reg:absoluteerror"`) yang dilatih khusus pada hari laporan pasar riil (`Is_Reported == True`):

* **Cuaca Cirebon (Open-Meteo Archive + Forecast)**: Arsip cuaca 9 tahun di-cache persisten (`data/weather_history.csv`) dan digabung dengan prakiraan 16 hari (`Curah_Hujan` dan `Suhu_Rata`).
* **Kalender Hari Raya & Ramadan (2017-2030)**: Terpusat di `calendar_features.py` (`Hari_Dalam_Tahun`, `Hari_Dalam_Minggu`, `Jarak_Ke_Hari_Raya`, `Is_Ramadan`, `Is_Pre_Holiday_14d`, `Is_Post_Holiday_7d`).
* **Kebijakan & Permintaan Lokal**: `MBG_Aktif` (proksi hari sekolah Program Makan Bergizi Gratis).
* **Momentum & Mean-Reversion Invarian Skala**: Perubahan relatif (`1d`, `2d`, `7d`), volatilitas bergulir (`7d`), serta selisih terhadap rata-rata bergulir `7d`, `30d`, dan `90d`.
* **Log Sentimen Berita Harian**: Dicatat inkremental per tanggal di `data/sentiment_daily_log.csv` untuk konteks real-time dashboard tanpa menempel mundur ke data latih masa lalu.

---

## Validasi Jujur & Benchmark vs Naive Persistence Baseline

Seluruh metrik validasi utama (`MAPE`, `MAE`, `sMAPE`, `RMSE`, dan `Skill_Score_MAE`) dihitung khusus pada **hari laporan pasar riil (`Is_Reported == True`)** dan dibandingkan langsung melawan **Naive Persistence Baseline** (menahan harga terakhir). Pasangan tanpa laporan riil pada jendela uji ditandai `no_reported_test_days` (`NaN`), tidak pernah dilaporkan `MAPE = 0,00%` palsu.

Ringkasan benchmark terbaru (data hingga `2026-12-11`):
* **Holdout 14 Hari (334 pasangan aktif, laporan riil saja)**: XGBoost Direct Differencing mencatat **Mean MAPE 2,68% / MAE Rp 874,3** vs Naive Baseline **2,66% / Rp 875,6** (membaik jauh dari 4,35% / Rp 1.368,1 pada model level lama).
* **Walk-Forward Backtest 2026 (4 cutoff independen, Gabungan, 3.696 baris)**: XGBoost mencatat **Mean APE 1,85% / MAE Rp 555,2**, mengungguli Naive Baseline (**1,90% / Rp 568,1**).
* **Integritas Output Prediksi**: **0 nilai `NaN`** di seluruh 4.984 baris `forecast_14_hari.csv`.

---

## Panduan Instalasi & Eksekusi Lokal

### 1. Instalasi Dependensi
Pastikan Python 3.10+ telah terpasang, lalu jalankan:
```bash
pip install -r requirements.txt
```

### 2. Menjalankan Pipeline ETL & Peramalan
```bash
python update_harian.py
```
Opsi CLI tambahan:
* `python update_harian.py --skip-scrape --etl-only` (membangun ulang `clean.csv` & cache cuaca secara lokal tanpa scraping/training)
* `python update_harian.py --forecast-only` (melatih ulang model, evaluasi holdout, dan walk-forward 2026 dari `clean.csv` yang ada)

### 3. Menjalankan Pengujian Otomatis
```bash
python tests/test_nlq_sandbox.py
python tests/test_etl_pipeline.py
python tests/test_forecasting.py
```

### 4. Menjalankan Dashboard
```bash
streamlit run app.py
```
Buka `http://localhost:8501` di browser.

---

## Struktur File Repositori

* `app.py`: Antarmuka visual Streamlit dan fitur Tanya Jawab AI (NLQ).
* `update_harian.py`: Orkestrator harian untuk scraping, ETL, cache cuaca, dan peramalan.
* `etl_rules.py`: Konsolidasi skema, karantina, kanonisasi, dan detektor outlier berbasis `last_valid_price`.
* `calendar_features.py`: Generator fitur kalender hari raya Indonesia dan Ramadan (2017-2030).
* `forecasting.py`: Pelatihan XGBoost Direct Differencing, benchmark Naive, dan walk-forward backtest.
* `nlq_sandbox.py`: Sandbox AST read-only untuk eksekusi aman kode NLQ.
* `config/commodities.json`: Konfigurasi satuan, batas `[floor, ceiling]`, daftar blokir non-pangan, dan peta kanonisasi.
* `tests/`: Rangkaian unit test otomatis (`test_nlq_sandbox.py`, `test_etl_pipeline.py`, `test_forecasting.py`).
* `master_historis_pangan_cirebon.csv`: Dataset master historis harga pangan (skema tunggal `Harga`).
* `forecast_14_hari.csv`, `validation_metrics.csv`, `validation_detail.csv`: Hasil peramalan 14 hari *pre-computed* dan log evaluasi.
* `data/`: Cache dan artifak audit (`weather_history.csv`, `sentiment_daily_log.csv`, `quarantine_rows.csv`, `walkforward_backtest.csv`).
