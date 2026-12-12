# Laporan Audit Forensik Menyeluruh - Repositori PasarCirebon

**Tanggal Audit**: 12 Desember 2026  
**Commit Basis Audit**: `91dd768` (`origin/main`, data harian hingga `2026-12-11`)  
**Cakupan Audit**: Seluruh berkas CSV (`master_historis_pangan_cirebon.csv`, `master_historis_pangan_cirebon_clean.csv`, `master_historis_pangan_cirebon_filtered.csv`, `forecast_14_hari.csv`, `validation_metrics.csv`, `validation_detail.csv`), skrip utama (`update_harian.py`, `app.py`), skrip pendukung (`scrape_historis_pandas.py`, `filter_komoditas.py`, `send_wa_report.py`), CI/CD (`.github/workflows/daily_update.yml`, `requirements.txt`), dokumentasi (`README.md`, `README.id.md`, `CLAUDE.md`), keamanan kredensial, dan kesehatan repositori Git.

---

## Ringkasan Eksekutif

Arsitektur dasar **PasarCirebon** sudah memiliki arah yang tepat: memisahkan pipeline ETL/training (`update_harian.py`) dari antarmuka visual (`app.py`), menggunakan pendekatan *Direct Multi-Horizon Forecasting* (`H+1..H+14`), menyediakan modul *Audit Trail* kualitas data, dan membulatkan prediksi ke kelipatan pasar fisik Rp 500.

Namun, hasil audit forensik langsung terhadap **466.973 baris data mentah**, **1.765.800 baris data bersih**, **8.638 baris detail validasi**, serta seluruh baris kode menemukan **masalah kritis lintas lapisan** yang menyebabkan:

1. **Fitur eksternal utama mati total (varians nol)**: 100% nilai `Curah_Hujan` (`0.0`), `Suhu_Rata` (`27.0`), dan `Sentimen_Berita` (`-0.4`) bernilai konstan sepanjang 2017-2026.
2. **Aturan pembersihan justru merusak data valid dan menghasilkan `NaN` produksi**: Aturan `floor` telur (`Rp 15.000`) menghapus 99,4%-99,9% harga telur per butir (`Telur Ayam Kampung`, `Telur Bebek Asin`, `Telur Bebek Mentah`), dan aturan `ceiling` ayam (`Rp 60.000`) menghapus 77,3% data valid `Daging Ayam Kampung`. Dampaknya: **182 sel `NaN`** muncul di `forecast_14_hari.csv`.
3. **Detektor outlier meloloskan lebih banyak lonjakan daripada yang ditangkap**: Karena membandingkan ke `clean_prices[-1]` yang bernilai `NaN` setelah hari kosong, **5.105 lonjakan lolos** sementara hanya **2.887** yang tertangkap.
4. **Model XGBoost saat ini kalah oleh Naive Persistence Baseline**: Pada data evaluasi laporan riil (`2026-11-28` s.d. `2026-12-11`), XGBoost mencatat Mean APE **4,35%** (MAE **Rp 1.368**), sedangkan tebakan konstan harga terakhir (*Naive*) mencatat Mean APE **3,28%** (MAE **Rp 1.195**). Pada seri non-datar riil, XGBoost **7,08%** vs Naive **5,91%**.
5. **Ilusi metrik akurasi (`MAPE = 0,00%`)**: Sebanyak 61,2% baris validasi pasar fisik adalah data sintetis `ffill`, 79,6% seri validasi datar total (`std == 0`), dan 13 pasangan yang gagal prediksi (`NaN`) justru tercatat sebagai `MAPE = 0.0`, `Akurat = 14/14`.
6. **Paparan keamanan dan pembengkakan repo**: Token GitHub tertanam di URL remote lokal & file `.git_token`, sandbox `eval()` pada fitur NLQ masih bisa ditembus via I/O Pandas, dan folder `.git` sudah membengkak hingga **162,38 MB** hanya dalam 187 commit akibat commit CSV penuh 2x sehari.

---

## Peta Tingkat Keparahan Temuan

| Tingkat | Jumlah Temuan Utama | Contoh Kritis |
| :--- | :---: | :--- |
| **KRITIS (P0 - Keamanan & Integritas Produksi)** | 6 | Token GitHub di `.git/config` & `.git_token`; sandbox `eval()` tembus via `df.to_csv`/`pd.read_csv`; 182 `NaN` di `forecast_14_hari.csv`; 19.736 baris telur & 4.088 baris ayam kampung valid terhapus; 100% fitur cuaca & berita konstan; 13 pasangan `NaN` dilaporkan `MAPE=0%`. |
| **TINGGI (P1 - Akurasi ETL, ML & Evaluasi)** | 9 | Bug `clean_prices[-1]` meloloskan 5.105 lonjakan; 75,7% *Audit Trail* `Harga_Original` hilang; ekspansi `bfill` mundur 9 tahun pada komoditas 1-hari (`Kayu Meranti`); XGBoost kalah dari Naive Baseline; train-serve skew `Rolling_Mean_7`/`Rolling_Std_7` pada Gabungan; mismatch 11-fitur vs 9-fitur antara `update_harian.py` dan `app.py`; korupsi 16 komoditas Juni 2026; 61,2% evaluasi dihitung pada baris `ffill`. |
| **SEDANG (P2 - Aplikasi, CI/CD & Konsistensi)** | 8 | `requirements.txt` kurang `streamlit` & `plotly`; `clean.csv` lokal basi tanpa deteksi mtime; cron 2x sehari membengkakkan `.git` ke 162,38 MB; expander pasca-deployment melatih >160 model di browser; hardcode tanggal Juni/Juli 2026 & label "Random Forest" / "GPT-4o" di `app.py`; `importlib.reload` di Streamlit; batas akhir bulan terlewat saat scraping; skema ganda `Harga_Numerik` vs `Harga`. |
| **RENDAH (P3 - Kebersihan Repo & Dokumentasi)** | 5 | Ketidakcocokan dokumentasi README (`< 350` vs `< 200`); skrip usang (`scrape_historis_pandas.py`, `filter_komoditas.py`, `send_wa_report.py`); polusi file proyek lain (`palworld_*`, `src/`, `CV_Badar_Rahman.tex`, `langflow_env/`); path Windows pribadi hardcoded; catatan Obsidian/stub `.md` kosong. |

---

## Daftar Dokumen Audit

1. **[01_AUDIT_DATA_DAN_CSV.md](./01_AUDIT_DATA_DAN_CSV.md)**  
   Audit forensik seluruh berkas CSV: kelengkapan per pasar, skema ganda, duplikasi semantik komoditas, 24 komoditas nonaktif, korupsi periode Juni 2026, perubahan satuan komoditas, dan anomali nilai mentah.
2. **[02_AUDIT_ETL_DAN_OUTLIER.md](./02_AUDIT_ETL_DAN_OUTLIER.md)**  
   Audit kode `update_harian.py`: kelemahan scraper Kepokmas, bug cuaca 100% fallback, kebocoran waktu sentimen berita, heuristik MBG, kerusakan aturan `floor/ceiling`, bug detektor outlier `clean_prices[-1]`, hilangnya *Audit Trail*, dan distorsi `reindex` global + `bfill`.
3. **[03_AUDIT_ML_DAN_VALIDASI.md](./03_AUDIT_ML_DAN_VALIDASI.md)**  
   Audit model XGBoost & evaluasi: bukti empiris XGBoost vs Naive Persistence Baseline, train-serve skew Gabungan, ketidaksinkronan model `update_harian.py` vs `app.py`, ilusi `MAPE = 0%`, bug 13 pasangan `NaN` berstatus `14/14 Akurat`, bug evaluasi pasca-deployment, dan keterbatasan ekstrapolasi tree-model.
4. **[04_AUDIT_APP_SECURITY_CICD_REPO.md](./04_AUDIT_APP_SECURITY_CICD_REPO.md)**  
   Audit `app.py`, keamanan kredensial & sandbox NLQ, ketidaksesuaian dokumentasi & UI, analisis CI/CD `daily_update.yml` & pembengkakan `.git` (162,38 MB), `requirements.txt`, skrip pendukung usang, dan inventaris polusi file lintas-proyek.
5. **[05_ROADMAP_PERBAIKAN_BERTAHAP.md](./05_ROADMAP_PERBAIKAN_BERTAHAP.md)**  
   Rencana kerja perbaikan terstruktur dari Fase 0 (Darurat Keamanan) sampai Fase 4 (Kesiapan Riset/Skripsi), lengkap dengan prioritas, perubahan konkret per berkas, dan kriteria verifikasi (*Definition of Done*).

6. **[06_LOG_PERBAIKAN.md](./06_LOG_PERBAIKAN.md)**  
   Log riwayat eksekusi dan hasil verifikasi otomatis untuk setiap fase perbaikan (Fase 1 s.d. Fase 5).
7. **[07_LAPORAN_AKHIR_BEFORE_VS_AFTER.md](./07_LAPORAN_AKHIR_BEFORE_VS_AFTER.md)**  
   Ringkasan eksekutif perbandingan *Before vs After* menyeluruh (Keamanan, ETL, ML vs Naive Baseline, Dashboard/CI-CD, Utilitas, dan pemetaan 5 indikator kualitas data DWDM).
