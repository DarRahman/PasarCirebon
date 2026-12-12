# 06 - Log Eksekusi Perbaikan PasarCirebon

Catatan riwayat implementasi dan verifikasi otomatis untuk setiap fase perbaikan berdasarkan hasil audit forensik.

---

## Fase 1 - Darurat Keamanan & Sanitasi Repositori (SELESAI - 12 Desember 2026)

### Perubahan yang Diterapkan
1. **Sanitasi Kredensial Git Lokal**:
   * Menghapus berkas `.git_token` dari direktori kerja lokal.
   * Membersihkan URL remote `origin` di `.git/config` menjadi URL HTTPS polos tanpa token tertanam.
   * Diverifikasi dengan `git remote -v` (0 kredensial tertanam) dan `git ls-remote --heads origin` (`exit code 0`, koneksi tetap normal menggunakan credential helper sistem).
   * **Catatan tindakan manual pemilik akun**: Tetap disarankan melakukan *revoke/rotate* token GitHub lama di menu GitHub Settings -> Developer Settings / Authorized OAuth Apps karena token lama pernah tersimpan secara *plaintext* di mesin lokal.
2. **AST Sandbox Read-Only untuk NLQ (`nlq_sandbox.py` & `app.py`)**:
   * Membuat modul khusus `nlq_sandbox.py` yang memvalidasi ekspresi Text-to-Pandas menggunakan `ast.parse(..., mode="eval")` berbasis *allowlist* ketat:
     * Membatasi panjang kode (`<= 1000` karakter), kompleksitas AST (`<= 200` node), dan batas eksponen pangkat (`<= 100`).
     * Memblokir seluruh atribut internal/dunder (`_*`), parameter `inplace`, pembongkaran `**kwargs`, ekspresi multiline/semicolon, lambda, dan seluruh metode I/O maupun eksekusi dinamis (`pd.read_*`, `df.to_*`, `np.load`, `np.save`, `df.eval`, `df.query`, `df.pipe`, `df.apply`, `open`, `eval`, `exec`, `__import__`).
     * Menggunakan proxy `SimpleNamespace` read-only untuk `pd` dan `np` serta `__builtins__: {}` sebagai pertahanan berlapis (*defense-in-depth*).
   * Mengganti definisi inline `validate_and_eval()` di `app.py` untuk mengimpor langsung dari `nlq_sandbox.py`.
3. **Penghapusan Path Lokal Pribadi (`app.py`)**:
   * Menghapus blok pembacaan path Windows lokal hardcoded (`C:\Users\Pongo\.hermes\.env`).
   * Menggantinya dengan helper `_get_api_key()` standar yang membaca dari `os.environ` lalu *fallback* aman ke `st.secrets`.

### Hasil Verifikasi Otomatis
* `python -m py_compile app.py nlq_sandbox.py tests/test_nlq_sandbox.py`: **PASS**
* `python tests/test_nlq_sandbox.py`: **PASS (3/3 test suite, 0.009s)**
  * `test_valid_queries_succeed`: 5 pola query analitik & forecast valid lulus.
  * `test_blocks_pandas_io_escape`: 9 vektor escape I/O (`pd.read_csv`, `pd.read_table`, `pd.read_json`, `df.to_csv`, `df.to_pickle`, `df.to_json`, `df.to_parquet`, `np.load`, `np.save`) seluruhnya ditolak `SandboxSecurityError`.
  * `test_blocks_code_execution_and_dunder_escape`: 14 vektor eksekusi kode/dunder/mutasi (`__import__`, `open`, `eval`, `exec`, `__subclasses__`, `df.eval`, `df.query`, `df.pipe`, `df.apply`, `inplace=True`, `lambda`, semicolon, eksponen raksasa) seluruhnya ditolak `SandboxSecurityError`.


---

## Fase 2 - Pembersihan Master Data & Rekonstruksi Pipeline ETL (SELESAI - 12 Desember 2026)

### Perubahan yang Diterapkan
1. **Tata Kelola Komoditas Terpusat (`config/commodities.json`)**:
   * Mendefinisikan skema `v2.0` untuk 70 komoditas pangan dengan satuan resmi (`per_kg`, `per_butir`, `per_liter`, `per_bungkus`, `per_kaleng`, `per_kotak`), batas `[floor, ceiling]` realistis, batas persentase harian, dan penanda volatilitas.
   * Memperbaiki bug *false positive* fatal pada `Telur Ayam Kampung`, `Telur Bebek Asin`, `Telur Bebek Mentah` (`per_butir`: Rp 1.500 - Rp 8.000) dan `Daging Ayam Kampung` (`per_kg`: Rp 40.000 - Rp 120.000), serta memberi batas eksplisit pada komoditas yang sebelumnya jatuh ke default `[0, 300.000]` (seperti `Indomie Kari Ayam`, `Garam Beryodium`, `Susu Kental Manis`, `Susu Bubuk`).
   * Menambahkan daftar blokir non-pangan (`Gas Elpiji`, `Besi Beton 10 mm`, `Kayu Meranti`, kata kunci material bangunan/LPG), jendela karantina **14 komoditas korup Juni 2026**, dan peta kanonisasi nama komoditas duplikat/inkonsisten.
2. **Mesin ETL & Deteksi Outlier Baru (`etl_rules.py`)**:
   * Konsolidasi skema tunggal `Harga` (menghapus kolom redundan `Harga_Numerik` yang memiliki 41.392 NULL).
   * Pemisahan transparan baris non-pangan dan anomali batch Juni 2026 ke `data/quarantine_rows.csv`.
   * Penyimpanan `Harga_Original` **sebelum** penyaringan `[floor, ceiling]` agar jejak typo tidak hilang, ditambah kolom `Anomaly_Reason` (`none`, `missing_report`, `below_floor`, `above_ceiling`, `iqr_jump`, `pct_jump`), `Is_Reported`, `Is_Active`, dan `Unit`.
   * Perbaikan bug detektor outlier dari `clean_prices[-1]` menjadi `last_valid_price` (dengan toleransi skala jeda hari `delta_days` dan penjaga **konsensus lintas-pasar**: lonjakan yang juga dilaporkan minimal 3 pasar pada tanggal yang sama diakui sebagai guncangan pasar riil, bukan typo).
   * Resampling per rentang aktif pasangan `(Pasar, Komoditas)` agar tidak terjadi *backfill* 9 tahun mundur maupun *forward-fill* pada pasangan tidak aktif (`> 90` hari tanpa laporan), serta pengecualian pasangan dengan 0 observasi valid (menghilangkan 8.308 `NaN` dari 4 pasangan korup 1-4 baris).
   * Pembulatan adaptif: kelipatan `Rp 100` untuk komoditas `per_butir` / `per_bungkus` / median `< Rp 5.000` dan `Rp 500` untuk lainnya.
3. **Integrasi Cuaca Asli, Log Sentimen Inkremental & Scraper Andal (`update_harian.py`)**:
   * Memecah `fetch_weather_data()` menjadi arsip Open-Meteo (*fast-path* 1 request + fallback paralel 3 tahun, disimpan ke `data/weather_history.csv`) dan *forecast* 16 hari.
   * Mengganti penempelan sentimen berita mundur ke 2017 menjadi pencatatan inkremental per tanggal di `data/sentiment_daily_log.csv`.
   * Vektorisasi `MBG_Aktif` dan `Jarak_Ke_Hari_Raya` (kalender `HOLIDAYS` diperpanjang hingga 2030), menambah retry 3x + `timeout=15` + scraping lintas bulan (tanggal 1-5) di scraper Kepokmas, serta flag CLI `--skip-scrape` dan `--etl-only`.

### Hasil Verifikasi Forensik Before vs After (Dataset Penuh 466.973 Baris)

| Indikator Kualitas Data | Sebelum Fase 2 | Sesudah Fase 2 | Status |
| :--- | :--- | :--- | :--- |
| **Skema `master_historis_pangan_cirebon.csv`** | 5 kolom (`Harga_Numerik` 41.392 NULL) | 4 kolom tunggal (`Harga`, 0 NULL) | Tuntas |
| **Baris dikarantina (`data/quarantine_rows.csv`)** | 0 (tercampur di data pangan) | 4.182 baris (`2.994` non-pangan + `1.188` Juni 2026) | Tuntas |
| **Total baris `clean.csv`** | 1.765.800 baris (205 MB, 25,4% riil) | 1.192.737 baris (182,49 MB, 38,68% riil; `-573.063` baris sintetis) | Tuntas |
| **`NaN` pada kolom kritis (`Harga_Bersih`, `Lag_*`, cuaca)** | Ribuan `NaN` (telur & seri rusak) | **0 `NaN`** di seluruh kolom kritis | Tuntas |
| **Median `Telur Ayam Kampung` (`per_butir`)** | 99,4% terhapus (Rp 25k-35k / `NaN`) | **Rp 2.500** (`0 NaN`; Bebek Asin/Mentah Rp 3.000) | Tuntas |
| **Median `Daging Ayam Kampung` (`per_kg`)** | 77,3% terhapus (terpotong di Rp 60k) | **Rp 65.000** (`0 NaN`, rentang Rp 50k-100k) | Tuntas |
| **Integritas Audit Trail (`Is_Imputed = True`)** | 75,7% kehilangan nilai asli (`19.733/26.079`) | 4.301 anomali, `0` NULL, hanya 19 (`0,44%`) sama setelah pembulatan | Tuntas |
| **Cuaca Open-Meteo (`data/weather_history.csv`)** | 100% konstan (`0.0 mm`, `27.0 C`) | `3.339` hari cached; `Curah_Hujan` 0,0-194,3 mm (`std 12,01`), `Suhu_Rata` 23,1-31,1 C (`std 1,33`) | Tuntas |
| **Waktu eksekusi ETL penuh (`--skip-scrape --etl-only`)** | Timeout >45 detik saat chunk serial | **18,6 detik** | Tuntas |
| **Uji unit otomatis (`tests/test_nlq_sandbox.py` & `tests/test_etl_pipeline.py`)** | 0 tes | **9/9 PASS** | Tuntas |

### Daftar Kekurangan & Pekerjaan Tersisa (Pasca Fase 2)
1. **Fase 3 (Model XGBoost & Evaluasi Jujur)**:
   * `forecast_14_hari.csv` (masih versi lama dengan 182 `NaN`), `validation_metrics.csv`, dan `validation_detail.csv` belum diregenerasi.
   * Model XGBoost masih memprediksi level harga mentah (kalah dari Naive Baseline), masih memiliki *train-serve skew* pada `"Semua Pasar (Gabungan)"`, belum memakai fitur Ramadan/H-14..H+7 hari raya, dan masih melaporkan `MAPE = 0.0 / Akurat 14/14` untuk pasangan data kurang.
2. **Fase 4 (Polish `app.py`, CI/CD & Dokumentasi)**:
   * `app.py` belum mendeteksi *staleness* `clean.csv` via `mtime`, belum sinkron dengan pre-calculated forecast di Halaman 3, masih memiliki expander pasca-deployment >160 model live, `importlib.reload`, serta teks/prompt hardcoded basi (`"Juni 2026"`, `"2 Juli 2026"`, `"Random Forest"`, `"Total Korelasi"`, `"GPT-4o"` vs `gpt-4o-mini`).
   * `requirements.txt` belum mencantumkan `streamlit` & `plotly`; `daily_update.yml` belum mencegah commit ganda harian saat tidak ada baris baru; format penyimpanan `clean.csv` (182,49 MB) dapat dievaluasi ke `.parquet`.
   * Dokumentasi (`README.md`, `README.id.md`, `CLAUDE.md`) perlu diselaraskan dengan implementasi terbaru.
3. **Fase 5 (Kebersihan Folder Kerja & Skrip Utilitas)**:
   * Pemisahan file lintas-proyek (`src/`, `palworld_*`, `CV_Badar_Rahman.tex`, `generate_laprak.*`, `.hermes/`, `langflow_env/`), pembaruan skrip utilitas (`scrape_historis_pandas.py`, `filter_komoditas.py`, `send_wa_report.py`), dan penyusunan laporan akhir *Before vs After*.
4. **Catatan Minor & Tindakan Manual**:
   * `MBG_Aktif` masih menggunakan kalender libur sekolah statis + RSS harian.
   * Pemilik akun tetap perlu melakukan *revoke/rotate* token GitHub lama melalui GitHub Settings.


---

## Fase 3 - Perbaikan Model XGBoost, Kalender Ramadan & Evaluasi Jujur (SELESAI - 12 Desember 2026)

### Perubahan yang Diterapkan
1. **Sumber Kalender Tunggal (`calendar_features.py`)**:
   * Menyatukan daftar hari raya Indonesia (Tahun Baru, Imlek, Idulfitri, Iduladha, Natal) hingga 2031 agar `Jarak_Ke_Hari_Raya` tidak pernah negatif di 2028-2030.
   * Menambahkan jendela Ramadan 2017-2030 serta fitur vektorisasi `Hari_Dalam_Minggu`, `Is_Ramadan`, `Is_Pre_Holiday_14d`, dan `Is_Post_Holiday_7d`.
2. **Perombakan Model & Perbaikan *Train-Serve Skew* (`forecasting.py` & `update_harian.py`)**:
   * `build_combined_market_df()` menghitung ulang penuh `Lag_1`, `Lag_2`, `Lag_7`, `Rolling_Mean_7`, `Rolling_Std_7`, `Is_Reported`, dan fitur kalender untuk `"Semua Pasar (Gabungan)"` (menutup *train-serve skew* `NaN -> 0.0`).
   * Mengubah target prediksi dari level harga mentah ke perubahan relatif `(y_{t+h} - y_t) / y_t` dengan *Horizon-Conditioned Direct Differencing XGBoost* (`objective="reg:absoluteerror"`, `max_depth=2`, `reg_lambda=25-30`, `min_child_weight=25`, plus fitur *mean-reversion* 30 & 90 hari), dilatih pada hari laporan pasar riil (`Is_Reported == True`).
   * Menyertakan pembanding **Naive Persistence Baseline** (`Naive_MAPE`, `Naive_MAE`, `Skill_Score_MAE`), metrik `sMAPE` & `RMSE`, serta menandai pasangan tanpa laporan uji sebagai `no_reported_test_days` (`NaN`) tanpa ilusi `MAPE = 0% / 14/14`.
   * Menambahkan *pre-computed* **Walk-Forward Backtest 2026** (4 cutoff independen: `2026-07-15`, `2026-08-30`, `2026-10-15`, `2026-11-27`) ke `data/walkforward_backtest.csv`.

### Hasil Benchmark & Verifikasi Fase 3
* **Uji unit (`tests/test_forecasting.py`)**: **4/4 PASS** (total 13/13 unit test lulus).
* **`forecast_14_hari.csv`**: **4.984 baris, 0 `NaN`** (sebelumnya 182 `NaN`).
* **Holdout 14 Hari (334 pasangan aktif, laporan riil saja)**:
  * Model Lama: Mean APE `4,35%` | MAE `Rp 1.368,1`
  * Fase 3 XGBoost Direct Differencing: **Mean MAPE `2,68%` | MAE `Rp 874,3`** (mengungguli MAE Naive Baseline `Rp 875,6`, Mean MAPE Naive `2,66%`).
* **Walk-Forward 4 Cutoff 2026 (Gabungan, laporan riil, 3.696 baris)**:
  * Fase 3 XGBoost Direct Differencing: **Mean APE `1,85%` | MAE `Rp 555,2`** (mengungguli Naive Baseline `1,90%` | `Rp 568,1`).

---

## Fase 4 - Polish Dashboard `app.py`, CI/CD & Sinkronisasi Dokumentasi (SELESAI - 12 Desember 2026)

### Perubahan yang Diterapkan
1. **Sinkronisasi & Optimasi `app.py`**:
   * Menambahkan deteksi *staleness* otomatis `clean.csv` terhadap `master_historis_pangan_cirebon.csv` via `mtime` pada `load_clean_data()`.
   * Menghapus duplikasi `HOLIDAYS`, training ulang live 9-fitur `get_forecast()`, loop live >160 model pasca-deployment, dan `importlib.reload(update_harian)` (diganti `@st.cache_data(ttl=1800)`).
   * Menyinkronkan Halaman 3 (Peramalan) dengan Halaman 6 (NLQ) melalui `get_forecast_precalculated()` dari `forecast_14_hari.csv`, menampilkan metrik jujur **XGBoost vs Naive Baseline** (`MAPE`, `MAE`, `sMAPE`, `Skill Score`, status `no_reported_test_days`), serta menampilkan hasil *pre-computed* `data/walkforward_backtest.csv`.
   * Memperbarui Halaman 5 (Kualitas Data) agar memakai cache `df_raw_actual`, menampilkan jumlah karantina `data/quarantine_rows.csv`, distribusi `Anomaly_Reason`, `Is_Reported`, `Unit`, dan Audit Trail asli.
   * Membersihkan seluruh teks/prompt *hardcode*: rentang tanggal sidebar dinamis, perbaikan typo `"Total Koreksi/Imputasi"`, batas tanggal NLQ dinamis dari `df["Tanggal"].max()`, deskripsi model **XGBoost Direct Differencing** (mengganti `"Random Forest"`), daftar lengkap seluruh komoditas ke prompt NLQ, serta label dropdown `"OpenAI (GPT-4o-mini)"` sesuai payload API.
2. **CI/CD & Dependensi (`requirements.txt`, `.github/workflows/daily_update.yml`)**:
   * Menambahkan `streamlit>=1.32.0` dan `plotly>=5.18.0` serta pin versi minimum pada `requirements.txt`.
   * Memperbarui `daily_update.yml` agar jadwal backup (`23 13 * * *`) melewati commit duplikat bila `master_historis_pangan_cirebon.csv` tidak berubah, serta ikut menyimpan artifak `data/weather_history.csv`, `data/sentiment_daily_log.csv`, `data/quarantine_rows.csv`, dan `data/walkforward_backtest.csv`.
3. **Sinkronisasi Dokumentasi (`README.md`, `README.id.md`, `CLAUDE.md`)**:
   * Menyelaraskan seluruh dokumentasi berbahasa Inggris, Indonesia, dan panduan pengembangan dengan arsitektur v2, jadwal cron aktual, aturan `config/commodities.json`, AST sandbox, dan hasil benchmark terbaru.


---

## Fase 5 - Kebersihan Repo Non-Destruktif, Skrip Utilitas & Laporan Akhir (SELESAI - 12 Desember 2026)

### Perubahan yang Diterapkan
1. **Isolasi `.gitignore` Non-Destruktif**:
   * Menambahkan aturan abaikan untuk berkas hasil generate lokal berukuran besar (`master_historis_pangan_cirebon_clean.csv`, `master_historis_pangan_cirebon_filtered.csv`), folder lintas-proyek (`.hermes/`, `src/`), serta stub catatan Obsidian (`app.md`, `update_harian.md`, `get_forecast.md`, `get_mbg_status.md`) tanpa menghapus satu pun berkas lokal pengguna.
2. **Modernisasi 3 Skrip Utilitas**:
   * `scrape_historis_pandas.py`: Menghapus path Windows hardcoded, menambahkan argumen CLI (`--start-year`, `--start-month`, `--end-year`, `--end-month`, `--workers`, `--output`), memakai skema tunggal `Harga`, serta menyaring non-pangan & kanonisasi nama lewat `etl_rules.py`.
   * `filter_komoditas.py`: Menghapus path hardcoded dan ketergantungan pada kolom usang `Harga_Numerik`, mendukung `clean.csv` (`Harga_Bersih`) maupun master CSV (`Harga`) via argumen CLI.
   * `send_wa_report.py`: Menghapus tanggal statis `2026-09-02` dan periode hardcoded `"19 Agustus 2026 s.d. 02 September 2026"`, kini otomatis menghitung perbandingan dari `master_historis_pangan_cirebon_clean.csv` (`Harga_Bersih`, komoditas aktif) dengan opsi CLI `--days`, `--as-of`, dan `--input`.
3. **Laporan Akhir *Before vs After***:
   * Menyusun ringkasan transformasi menyeluruh Fase 1-5 beserta pemetaan 5 indikator kualitas data (DWDM) di `docs/audit/07_LAPORAN_AKHIR_BEFORE_VS_AFTER.md` dan memperbarui indeks `docs/audit/README.md`.
