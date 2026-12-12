# 05 - Roadmap Perbaikan Bertahap (PasarCirebon v2)

Rencana perbaikan disusun bertahap berdasarkan tingkat risiko dan dependensi teknis, agar setiap perubahan dapat diverifikasi dengan angka *before vs after* yang jelas (sekaligus layak dijadikan bukti eksperimen untuk mata kuliah DWDM maupun penelitian/skripsi).

---

## Fase 0 - Darurat Keamanan & Sanitasi Git (Wajib Pertama)

**Target**: Menghilangkan seluruh risiko kebocoran kredensial dan *code execution* di aplikasi.

1. **Rotasi & Pembersihan Token GitHub**:
   * *Revoke* token OAuth/PAT yang pernah tertanam di `.git/config` dan `.git_token`.
   * Hapus berkas lokal `.git_token`.
   * Ubah remote menjadi URL bersih tanpa token: `git remote set-url origin https://github.com/DarRahman/PasarCirebon.git`.
2. **Perketat Sandbox NLQ (`app.py`)**:
   * Ganti blacklist string di `validate_and_eval()` dengan parser **AST (`ast.parse`)** yang hanya mengizinkan ekspresi baca/filter/agregasi Pandas (blokir semua `read_*`, `to_*`, `eval`, `exec`, `pipe`, `apply`, atribut diawali `_`).
   * Hapus path lokal hardcoded `C:\Users\Pongo\.hermes\.env` dan gunakan `os.environ` / `st.secrets` standar Streamlit.

**Kriteria Selesai (DoD)**: Tidak ada token di `.git/config` maupun folder kerja; uji coba `pd.read_csv(...)` dan `df.to_csv(...)` di NLQ ditolak oleh AST guard.

---

## Fase 1 - Pembersihan Master Data & Perbaikan Total Pipeline ETL (`update_harian.py`)

**Target**: Memastikan 100% data bersih valid secara domain, *Audit Trail* utuh, 0 `NaN` palsu, dan fitur cuaca benar-benar hidup.

1. **Normalisasi Master Data & Skema Tunggal**:
   * Hapus kolom redundan `Harga_Numerik` setelah memastikan seluruh baris memakai kolom tunggal `Harga`.
   * Buat tabel referensi/konfigurasi eksplisit `config/commodities.json` (atau YAML) yang mendefinisikan:
     * **Daftar blacklist non-pangan**: `Gas Elpiji`, `Besi Beton 10 mm`, `Kayu Meranti`, dll.
     * **Peta kanonik nama komoditas (*canonical mapping*)**: menyatukan ejaan pecah (`Cakra Kembar` -> `Tepung Terigu Cakra Kembar`, `Segitiga Biru` / `Tepung Terigu Segitiga Biru` -> `Tepung Terigu Segi Tiga Biru`, `Ketela Pohon/Singkong` -> `Singkong`, kapitalisasi konsisten).
     * **Satuan resmi (`per_kg`, `per_liter`, `per_butir`, `per_bungkus`, `per_kaleng`)** dan **rentang wajar `[floor, ceiling]` per komoditas/satuan** — memperbaiki bug fatal pada `Telur Ayam Kampung`, `Telur Bebek Asin`, `Telur Bebek Mentah` (`per_butir`: `Rp 1.500 - Rp 8.000`) dan `Daging Ayam Kampung` (`Rp 40.000 - Rp 120.000`).
   * **Audit & Karantina Korupsi Juni 2026**: Cek ulang `2026-06-01..2026-06-29` langsung ke portal Kepokmas (atau karantina 16 komoditas korup seperti `Kangkung Rp 170.000`, `Tepung Terigu Segitiga Biru Rp 80.000-120.000`) dan investigasi perubahan satuan `Susu Bubuk Dancow Putih` pasca-Juni 2026.
2. **Perbaikan Detektor Outlier & Audit Trail**:
   * Simpan `Harga_Original = g_resampled["Harga"].copy()` **sebelum** filter `[floor, ceiling]` agar 100% angka typo asli tercatat di *Audit Trail*.
   * Tambahkan kolom `Anomaly_Reason` (`none`, `scale_lt_200`, `below_floor`, `above_ceiling`, `iqr_jump`, `pct_jump`, `missing_report`) dan kolom boolean terpisah `Is_Reported` (membedakan hari laporan asli vs hari hasil interpolasi/`ffill`).
   * Ganti `clean_prices[-1]` dengan **`last_valid_price`** (plus memperhitungkan jeda hari `delta_days` agar perubahan wajar selama libur 7 hari tidak disamakan dengan lonjakan 1 hari).
   * Tambahkan **validasi lintas-pasar (*cross-market consensus*)**: jika >= 3 pasar lain melaporkan lonjakan serupa pada tanggal yang sama, tandai sebagai **lonjakan riil pasar**, bukan outlier typo.
   * Ganti `reindex(start=min_date_global)` menjadi **`start=g.index.min()`** dan **`end=g.index.max()`** (atau tandai status komoditas `Active/Inactive` jika tidak ada laporan >60-90 hari) sehingga `bfill()` tidak menciptakan 9 tahun data palsu!
3. **Perbaikan Fitur Cuaca, Berita & Scraper**:
   * Pecah `fetch_weather_data()` menjadi `archive-api` (cached ke `data/weather_history.csv`) + `forecast-api` (16 hari ke depan). Verifikasi varians `Curah_Hujan > 0` dan `Suhu_Rata` bervariasi harian.
   * Catat sentimen berita harian secara inkremental per tanggal di `data/sentiment_daily_log.csv` (jangan pernah tempel mundur ke 2017) dan hapus dari fitur training historis hingga riwayat log cukup panjang.
   * Perbaiki scraper Kepokmas: `timeout=15`, retry 3x dengan backoff, dan pada tanggal 1-5 tiap bulan ikut menarik bulan sebelumnya agar laporan akhir bulan yang terlambat tidak terlewat.

**Kriteria Selesai (DoD)**:
* `forecast_14_hari.csv`: **0 nilai `NaN`**.
* `clean` dataset: `Curah_Hujan` & `Suhu_Rata` bervariasi nyata (bukan 100% konstan); `Harga_Original != Harga_Bersih` terekam utuh untuk 100% anomali; `Telur Ayam Kampung` & `Daging Ayam Kampung` memiliki median sesuai harga pasar riil; 0 komoditas non-pangan.

---

## Fase 2 - Perbaikan Pemodelan ML & Evaluasi Ilmiah yang Jujur

**Target**: Membuat model peramalan benar-benar mengalahkan *Naive Persistence Baseline* pada data laporan pasar riil.

1. **Perbaiki *Train-Serve Skew* & Sinkronisasi Model**:
   * Agregasikan `Rolling_Mean_7` dan `Rolling_Std_7` (atau hitung ulang dari seri gabungan) pada `df_gabungan`.
   * Pastikan Halaman 3 `app.py` memakai `get_forecast_precalculated()` sebagai sumber utama (identik dengan Halaman 6 NLQ), tanpa melatih ulang XGBoost 28 kali di browser.
2. **Ubah Target Prediksi dari Level Harga ke Perubahan Harga (*Differencing / Residual Target*)**:
   * Latih model memprediksi `Δy_{t+h} = y_{t+h} - y_t` (atau `log(y_{t+h} / y_t)`), lalu rekonstruksi `yhat_{t+h} = y_t + Δyhat_{t+h}`. Ini menyelesaikan kelemahan utama XGBoost yang tidak bisa mengekstrapolasi rezim inflasi baru.
   * Tambahkan fitur musiman & kalender yang relevan: indikator bulan **Ramadan**, jarak H-14..H+7 sekitar Idulfitri/Iduladha/Natal/Tahun Baru, day-of-week, dan daftar hari raya diperpanjang hingga >= 2030.
3. **Evaluasi Jujur & Benchmark Baseline**:
   * Hitung metrik **MAPE, MAE, RMSE, dan sMAPE** secara terpisah untuk: (a) **hanya tanggal laporan pasar RIIL (`Is_Reported == True`)**, dan (b) **seri aktif yang bergerak (`std > 0`)**.
   * Selalu sertakan kolom pembanding **`Naive_MAPE` & `Naive_MAE`** (serta *Skill Score* = `1 - MAE_model / MAE_naive`) di `validation_metrics.csv`.
   * Untuk pasangan yang tidak memenuhi syarat latih (komoditas mati / data < 60 hari), isi metrik dengan `NULL` dan status `Insufficient Data` (JANGAN pernah isi `MAPE = 0.0, Akurat = 14/14`).
   * Ganti expander pasca-deployment di `app.py` menjadi bacaan log historis pre-computed (*rolling walk-forward 14-day backtest* yang dihitung di pipeline), bukan melatih >160 model live di browser.

**Kriteria Selesai (DoD)**: Evaluasi *walk-forward* pada tanggal laporan riil menunjukkan XGBoost (dengan target differencing + fitur cuaca asli + data bersih tanpa bug telur/outlier) menghasilkan MAE/MAPE lebih rendah atau setara secara statistik dibanding Naive Baseline, dengan pelaporan metrik yang 100% transparan.

---

## Fase 3 - Pembenahan `app.py`, CI/CD & Dokumentasi

1. **Perbaikan UI & NLQ `app.py`**:
   * Deteksi otomatis kesegaran `clean` file via `mtime` / tanggal maksimum dibanding `master_historis_pangan_cirebon.csv`.
   * Hilangkan semua teks hardcoded (`"Juni 2026"`, `"2 Juli 2026"`, `"Random Forest"`, `"Total Korelasi"`, `"GPT-4o"` vs `gpt-4o-mini`), gunakan tanggal dinamis dari `df["Tanggal"].max()`, dan sediakan daftar lengkap komoditas aktif ke prompt NLQ.
   * Hapus `importlib.reload(update_harian)` dan bungkus pemanggilan berita RSS dengan `@st.cache_data(ttl=1800)`.
2. **Perbaikan `requirements.txt` & `daily_update.yml`**:
   * Tambahkan `streamlit` dan `plotly` (serta pin versi minimum yang teruji) ke `requirements.txt`.
   * Di `daily_update.yml`, tambahkan pengecekan diff pada `master_historis_pangan_cirebon.csv` agar run backup `20:23 WIB` tidak membuat commit duplikat bila tidak ada data harga baru.
   * Pertimbangkan konversi file data besar ke format `.parquet` untuk mencegah pembengkakan `.git` melampaui 200+ MB.
3. **Sinkronisasi Dokumentasi**:
   * Perbarui `README.md`, `README.id.md`, dan `CLAUDE.md` agar 100% faktual terhadap jadwal cron, aturan outlier, fitur aktif, dan angka benchmark terbaru.

---

## Fase 4 - Kebersihan Direktori Kerja & Kesiapan Skripsi / DWDM

1. **Pisahkan File Lintas-Proyek**: Pindahkan seluruh file Palworld (`src/`, `palworld_*`), dokumen pribadi (`CV_Badar_Rahman.tex`, `generate_laprak.*`), `.hermes/`, dan `langflow_env/` keluar dari folder repositori `PasarCIrebon`.
2. **Rapikan Skrip Utilitas**: Perbarui atau arsipkan `scrape_historis_pandas.py`, `filter_komoditas.py`, dan `send_wa_report.py` ke folder `scripts/` dengan parameter CLI (tanpa path/tanggal hardcoded).
3. **Pengemasan Bukti Riset**: Simpan laporan perbandingan *Before vs After* (jumlah outlier tertangkap, pengurangan `NaN`, perubahan distribusi telur/ayam kampung, serta peningkatan akurasi terhadap Naive Baseline) sebagai bahan bab metodologi & hasil untuk tugas DWDM maupun skripsi.
