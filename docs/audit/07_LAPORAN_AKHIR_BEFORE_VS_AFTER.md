# 07 - Laporan Akhir Transformasi Before vs After (PasarCirebon v2)

**Tanggal Penyelesaian**: 12 Desember 2026  
**Cakupan**: Fase 1 (Keamanan) s.d. Fase 5 (Kebersihan Repo & Skrip Utilitas)  
**Verifikasi**: 13/13 Unit Test Otomatis Lulus (`test_nlq_sandbox.py`, `test_etl_pipeline.py`, `test_forecasting.py`)

---

## 1. Ringkasan Eksekutif Before vs After

| Dimensi | Kondisi Awal (Audit `91dd768`) | Kondisi Akhir (PasarCirebon v2) | Dampak Nyata |
| :--- | :--- | :--- | :--- |
| **Keamanan Kredensial Git** | Token tertanam di `.git/config` & file `.git_token` | `.git_token` dihapus, remote HTTPS polos tanpa kredensial | Menutup kebocoran token lokal *(tetap disarankan rotate manual di GitHub)* |
| **Keamanan NLQ (`app.py`)** | Blacklist string lemah (`pd.read_csv`/`df.to_csv` tembus) + path lokal `C:\Users\Pongo\.hermes\.env` | AST Sandbox read-only (`nlq_sandbox.py`) + `os.environ` / `st.secrets` | **23/23 skenario serangan** I/O, dunder, dan RCE diblokir |
| **Skema Master Data** | 2 kolom harga (`Harga_Numerik` 41.392 NULL + `Harga`) | 1 skema tunggal `Harga` (0 NULL) | Menghilangkan redundansi & mencegah error skrip hilir |
| **Karantina Data Kotor** | 0 baris (non-pangan & batch rusak Juni 2026 tercampur) | **4.182 baris** dikarantina transparan ke `data/quarantine_rows.csv` | `2.994` non-pangan (`Gas Elpiji`, `Besi Beton`, `Kayu Meranti`) + `1.188` Juni 2026 terisolasi |
| **Ukuran & Kualitas `clean.csv`** | 1.765.800 baris (205 MB, 74,6% sintetis, ribuan `NaN`) | **1.192.737 baris** (182,49 MB, `-573.063` baris sintetis, **0 `NaN`**) | Tidak ada lagi `bfill` 9 tahun mundur & `ffill` seri mati |
| **Domain Integrity (Telur & Ayam)** | Telur per butir terhapus 99,4%-99,9% (`Rp 25k-35k`/`NaN`); Ayam Kampung terhapus 77,3% | Telur Ayam Kampung median **Rp 2.500** (`per_butir`); Ayam Kampung median **Rp 65.000** (`per_kg`), **0 `NaN`** | Data pangan riil pulih 100% sesuai satuan pasar |
| **Integritas Audit Trail** | 75,7% (`19.733/26.079`) kehilangan `Harga_Original` | **99,56% utuh** (`4.301` anomali, 0 NULL) + kolom `Anomaly_Reason`, `Is_Reported`, `Unit` | Jejak koreksi anomali dapat diaudit penuh |
| **Fitur Eksternal Cuaca** | 100% konstan (`0.0 mm`, `27.0 °C`) | Arsip 9 tahun cached (`3.339` hari di `data/weather_history.csv`): hujan `0,0-194,3 mm`, suhu `23,1-31,1 °C` | Fitur cuaca benar-benar hidup & cepat (`18,6s` ETL penuh) |
| **Output `forecast_14_hari.csv`** | 182 sel `NaN` + 13 pasangan `NaN` dilaporkan `MAPE=0% / 14/14` | **4.984 baris, 0 `NaN`**; 22 pasangan tanpa laporan uji ditandai `no_reported_test_days` (`NULL`) | Nol ilusi akurasi & nol prediksi rusak |
| **Performa Model Holdout 14 Hari (Laporan Riil)** | Level XGBoost: Mean APE `4,35%`, MAE `Rp 1.368,1` (kalah dari Naive) | **Direct Differencing L1**: Mean MAPE **`2,68%`**, MAE **`Rp 874,3`** (vs Naive `2,66%` / `Rp 875,6`) | Error turun `-1,67%` dan **mengungguli MAE Naive Baseline** |
| **Walk-Forward 2026 (4 Cutoff, Gabungan Riil)** | Tidak ada (diganti loop live >160 model di browser) | **Pre-computed (`3.696` baris)**: XGB Mean APE **`1,85%`**, MAE **`Rp 555,2`** vs Naive `1,90%` / `Rp 568,1` | **Unggul APE & MAE vs Naive** tanpa membebani browser |
| **Dashboard `app.py` & CI/CD** | Training live 28+160 model, hardcode Juni/Juli 2026 & "Random Forest", `requirements.txt` kurang, commit ganda harian | 100% *pre-computed*, deteksi *staleness* `mtime`, 0 hardcode basi, `requirements.txt` lengkap, skip commit duplikat di cron backup | Aplikasi sinkron, cepat, dan siap deployment produksi |
| **Utilitas & Kebersihan Repo** | 3 skrip utilitas hardcoded path/tanggal/kolom usang; file lintas-proyek & CSV 182 MB untracked | 3 skrip dimodernisasi dengan CLI & skema v2; `.gitignore` non-destruktif mengisolasi `.hermes/`, `src/`, stub `.md`, dan CSV besar | Repo aman dari salah commit tanpa menghapus file proyek lain |

---

## 2. Pemetaan Bukti Kualitas Data untuk Studi Kasus DWDM

Kelima indikator kualitas data terstruktur yang tervalidasi langsung dari audit forensik **PasarCirebon**:

1. **Completeness**: Ketimpangan pelaporan harian pasar fisik (`Pasar Jamblang` hanya melaporkan `13,0%` sel `(Tanggal, Komoditas)` dan `34,1%` hari aktif dari `3.343` hari kalender). Tanpa penanganan rentang aktif dan pemisahan `Is_Reported`, imputasi `reindex` global menciptakan `573.063` baris sintetis berlebih.
2. **Domain Integrity**: Pencampuran satuan tanpa metadata (`Telur Ayam Kampung` per butir terkena `floor = Rp 15.000` per kg -> 99,4% data valid hilang; `Daging Ayam Kampung` terkena `ceiling = Rp 60.000` -> 77,3% hilang) serta masuknya 2.994 baris non-pangan (`Gas Elpiji`, `Besi Beton 10 mm`, `Kayu Meranti`). Diselesaikan melalui `config/commodities.json` dan karantina.
3. **Accuracy**: Kesalahan input digit petugas pasar (`Garam Beryodium Rp 250`, `Ikan Tongkol Rp 260`, `Ikan Asin Tiga Wajan Rp 400.000`), pergeseran batch Juni 2026 (`Kangkung Rp 170.000`), bug detektor `clean_prices[-1]` yang meloloskan 5.105 lonjakan, dan bug Open-Meteo yang membuat cuaca 100% konstan. Diselesaikan melalui detektor `last_valid_price` + konsensus lintas-pasar dan arsip cuaca terpisah.
4. **Consistency**: Skema harga ganda (`Harga_Numerik` bernilai `NULL` pada 41.392 baris sejak Juni 2026 sementara kolom `Harga` terisi) serta variasi kapitalisasi (`Gula Pasir lokal` vs `Gula Pasir Lokal`). Diselesaikan melalui konsolidasi skema tunggal `Harga` dan kanonisasi teks.
5. **Duplication**: Duplikasi semantik nama komoditas yang memecah satu seri waktu menjadi beberapa entitas (`Cakra Kembar` vs `Tepung Terigu Cakra Kembar`, `Kunci Biru` vs `Tepung Terigu Kunci Biru`, `Segitiga Biru` vs `Tepung Terigu Segi Tiga Biru`, `Singkong` vs `Ketela Pohon/Singkong`). Diselesaikan lewat `canonical_map` dan deduplikasi kunci `(Tanggal, Pasar, Komoditas)`.

---

## 3. Catatan Tindakan Manual Pemilik Repositori

1. **Revoke/Rotate Token GitHub Lama**: Karena token GitHub lama pernah tersimpan *plaintext* di `.git/config` dan `.git_token` sebelum Fase 1, lakukan rotasi token melalui **GitHub Settings -> Developer Settings**.
2. **Review & Commit Perubahan**: Seluruh perubahan kode, tes, konfigurasi, dan dokumentasi siap ditinjau dengan `git status` dan di-commit ke branch utama tanpa risiko menyertakan berkas lintas-proyek atau `clean.csv` berukuran besar.
