# 04 - Audit Aplikasi (`app.py`), Keamanan, CI/CD, Skrip Pendukung & Kebersihan Repo

---

## 1. Temuan Keamanan (PRIORITAS DARURAT - P0)

### A. Paparan Token GitHub Lokal
* **URL remote di `.git/config`** pada repositori lokal `PasarCIrebon` (serta beberapa repo lain di mesin lokal) menyimpan kredensial token GitHub secara *plaintext* di dalam URL remote (`https://DarRahman:<token>@github.com/...`).
* Terdapat berkas **`.git_token`** (40 byte) di root folder proyek lokal. Meski sudah masuk `.gitignore`, menyimpan token mentah di folder kerja sangat berisiko ikut ter-zip, tersalin, atau terbaca oleh proses/skrip pihak ketiga.
* **Tindakan Wajib**: Segera *revoke/rotate* token lama di GitHub Settings, hapus `.git_token`, dan bersihkan URL remote menjadi `https://github.com/DarRahman/PasarCirebon.git` (andalkan Git Credential Manager / `gh auth`).

### B. Celah *Sandbox Escape* pada Fitur NLQ (`app.py:1164-1176`)
```python
forbidden = ["__", "import", "eval", "exec", "sys", "os", "subprocess", "requests", "open", "write", "builtins", "getattr", "setattr"]
safe_dict = {"df": context["df"], "pd": context["pd"], "np": context["np"], "get_forecast": context["get_forecast"], "__builtins__": {}}
return eval(code, safe_dict)
```
* **Mengapa masih bisa ditembus**: Objek `pd` (modul Pandas) dan `df` (DataFrame) diserahkan penuh ke `eval()`. Melalui *prompt injection*, LLM bisa menghasilkan ekspresi yang lolos seluruh blacklist string, misalnya:
  * Membaca file sensitif lokal: `pd.read_csv('C:/Users/Pongo/.hermes/.env')` atau `pd.read_table(...)`
  * Menulis/menimpa file lokal: `df.head(1).to_csv('target.txt')` atau `df.to_pickle(...)`
* **Perbaikan**: Gunakan validasi **AST (`ast.parse`)** ketat dengan *allowlist* node & atribut (hanya izinkan operasi baca/agregasi Pandas seperti `mean`, `min`, `max`, `median`, `groupby`, `sort_values`, `head`, `tail`, `loc`, `iloc`, `unique`, `nunique`, dan blokir seluruh `to_*`, `read_*`, `eval`, `query` ber-engine Python, `pipe`, `apply`).

### C. *Hardcode* Path Pribadi & API Key Fallback (`app.py:1012`)
* `with open(r"C:\Users\Pongo\.hermes\.env") as f:` menanamkan path akun lokal Windows milik pengembang di kode produksi publik. Jika dijalankan di server/komputer orang lain, baris ini gagal diam-diam (`except: pass`).

---

## 2. Bug & Ketidaksesuaian Fakta di `app.py`

1. **Staleness `clean.csv` tidak pernah terdeteksi (`app.py:27`)**:
   * Kode hanya memicu `update_harian.py` jika `clean_path` *belum ada* atau berukuran 0.
   * Saat `git pull` memperbarui `master_historis_pangan_cirebon.csv` sampai `2026-12-11`, `app.py` tetap diam-diam membaca `master_historis_pangan_cirebon_clean.csv` lama dari `2026-09-29` (basi 73 hari!).
   * Seharusnya cek `clean_path.stat().st_mtime < DATA_FILE.stat().st_mtime` (atau bandingkan tanggal maksimum).
2. **Teks & Prompt *Hardcode* Sudah Kedaluwarsa / Salah Fakta**:
   * Baris `279`: `st.sidebar.markdown("Rentang Data: 2017 - Juni 2026")` — seharusnya dinamis dari `df["Tanggal"].min()` s.d. `df["Tanggal"].max()`.
   * Baris `282`: Label `"Total Korelasi/Imputasi"` — typo kata *"Korelasi"*, seharusnya *"Koreksi/Imputasi"*.
   * Baris `1059-1060`: Prompt NLQ meng-hardcode `"Data historis di df hanya tersedia sampai tanggal 2 Juli 2026"`, sehingga pertanyaan untuk Agustus-Desember 2026 diarahkan ke `get_forecast` alih-alih query `df`!
   * Baris `1063-1066`: Prompt NLQ menyebut `get_forecast` menggunakan **"Random Forest"** dan mengembalikan `champion_name`, padahal modelnya **XGBoost** dan fungsi mengembalikan `(future_pred_df, mape, mae, test_df, pred_val_df)` (bukan `champion_name`).
   * Baris `1029` vs `1130`: Dropdown memilih **"OpenAI (GPT-4o)"**, tetapi payload API sebenarnya memanggil **`gpt-4o-mini`**.
   * Baris `1152`: Prompt NLQ hanya menyisipkan **10 komoditas pertama** (`df["Komoditas"].unique()[:10]`), sehingga LLM sering salah menebak nama eksak 80 komoditas sisanya (misal menulis `"Cabai Rawit Merah"` padahal di CSV `"Cabe Rawit Merah"`).
3. **`importlib.reload(update_harian)` di dalam runtime Streamlit (`app.py:662-665`)**:
   * Me-reload modul saat request user berjalan berisiko memicu kondisi balap (*race condition*) pada variabel global `MBG_INACTIVE_DATES`, memperlambat rendering, dan menembak jaringan eksternal RSS tanpa caching `@st.cache_data(ttl=...)`.
4. **Ketidakakuratan Metrik Halaman 5 "Kualitas Data" (`app.py:846, 877, 945`)**:
   * Baris `846`: `total_resampled = max(total_clean - total_raw, 0)` dilabeli *"Baris Tambahan Ffill"*, padahal mencakup `bfill` 9 tahun mundur + interpolasi linear.
   * Baris `877`: `kelengkapan = (baris_mentah / baris_clean * 100)` terdistorsi turun drastis oleh 24 komoditas mati dan 16 komoditas Juni 2026 yang diekspansi menjadi 3.343 hari per pasar.
   * Baris `940-972`: Logika *Audit Trail* mencoba menambal `Harga_Original` yang rusak dengan merge ke `df_raw_actual`, namun tidak menampilkan jenis anomali (pelanggaran floor/ceiling vs lonjakan IQR vs missing date) dan menyembunyikan statistik anomali per aturan.

---

## 3. Audit CI/CD, Dependensi & Pembengkakan Repositori Git

### A. `requirements.txt` Tidak Lengkap untuk Menjalankan Aplikasi
Isi saat ini hanya 7 paket backend:
`pandas`, `numpy`, `scikit-learn`, `xgboost`, `requests`, `beautifulsoup4`, `lxml`.
* **Hilang**: `streamlit` dan `plotly` tidak tercantum, sehingga pengguna/deployment baru yang menjalankan `pip install -r requirements.txt && streamlit run app.py` akan langsung error `ModuleNotFoundError`.
* **Tidak ada versi pin (`>=` / `==`)**: Rawan pecah saat ada breaking change major (seperti yang baru saja terlihat pada kompatibilitas `xgboost` vs `scikit-learn`).

### B. Pembengkakan `.git` (162,38 MB dalam 187 Commit)
* `.github/workflows/daily_update.yml:6-7` menjadwalkan 2 cron setiap hari (`17 6 * * *` dan `23 13 * * *`).
* Bukti log git 3-10 Desember 2026: hampir setiap hari tercipta **2 commit penuh** (`Auto-update`) yang menulis ulang file teks `master_historis_pangan_cirebon.csv` (26 MB), `forecast_14_hari.csv`, `validation_detail.csv`, dan `validation_metrics.csv`.
* Akibatnya `.git` sudah membengkak menjadi **162,38 MB** dan terus bertambah puluhan MB per bulan.
* **Rekomendasi Arsitektur**:
  1. Cek dulu di CI apakah ada **baris harga baru** di `master_historis_pangan_cirebon.csv` sebelum menjalankan retraining & commit kedua di hari yang sama (skip commit jika tidak ada data pasar baru pada run backup `13:23 UTC`).
  2. Pertimbangkan migrasi penyimpanan data master/clean ke **Parquet (kompresi Zstd/Snappy)** atau **SQLite/DuckDB** (ukuran `205 MB` clean CSV biasanya menyusut menjadi ~15-25 MB dalam Parquet dan loading 10x lebih cepat).

---

## 4. Ketidaksesuaian Dokumentasi (`README.md`, `README.id.md`, `CLAUDE.md`)

| Klaim Dokumentasi | Fakta Aktual di Kode |
| :--- | :--- |
| `README`: Koreksi typo `Rp 3.500 -> Rp 350` | `update_harian.py:274` hanya mengoreksi `< 200.0`; angka `350` tidak pernah dikoreksi. |
| `README`: *"Cron Job setiap hari pukul 13:00 WIB"* | `daily_update.yml` sudah berubah jadi 2 jadwal: `13:17 WIB` & `20:23 WIB`. |
| `README` & `CLAUDE.md`: Dashboard menggunakan data hasil *pre-generate* tanpa training ulang di sisi pengguna | Halaman 3 `app.py:577` memanggil `get_forecast()` (training ulang 28 model) & Expander pasca-deployment (`app.py:715`) melatih ulang >160 model langsung di Streamlit. |
| `README`: XGBoost memanfaatkan cuaca Open-Meteo & sentimen Google News | Di `clean.csv`, 100% nilai cuaca (`0.0`, `27.0`) dan sentimen (`-0.4`) konstan. |
| `README`: `master_historis_pangan_cirebon.csv` (~24-25 MB) | Saat ini sudah ~26+ MB (`466.973` baris) dan terus tumbuh. |

---

## 5. Audit Skrip Pendukung Usang & Polusi File Lintas-Proyek

### A. Skrip Pendukung yang Usang / Patah
1. **`scrape_historis_pandas.py`**:
   * Path output hardcoded ke `C:\Users\Pongo\Documents\Codingan\Hermes\Data Science\PasarCIrebon`.
   * Batas bulan berhenti di Juni 2026 (`if year == 2026 and month > 6: continue`).
   * Menulis kolom `Harga_Numerik` (bukan `Harga`) dan **tidak memfilter non-pangan** (`Gas Elpiji`, `Besi Beton 10 mm`, `Kayu Meranti`) — inilah sumber utama anomali Juni 2026.
2. **`filter_komoditas.py`**:
   * Membaca `row["Harga_Numerik"]` yang sudah `NULL` sejak `2026-06-01`, sehingga membuang seluruh data terbaru (Juni-Desember 2026).
   * Path hardcoded ke direktori Windows lokal.
3. **`send_wa_report.py`** *(untracked)*:
   * Tanggal disaring statis: `df = df[df["Tanggal"] <= "2026-09-02"]` dan teks periode di-hardcode `"19 Agustus 2026 s.d. 02 September 2026"`.
   * Menghitung perubahan dari data mentah `Harga` tanpa pembersihan anomali/outlier terlebih dahulu.

### B. Polusi Direktori Kerja Lokal (`10 untracked` + `71 ignored`)
Folder lokal `PasarCIrebon` tercampur banyak file proyek lain yang tidak berhubungan dengan pemantauan pangan Cirebon:
* **Proyek Palworld & Next.js** (`untracked` `src/app/page.tsx`, `src/components/PalCard.tsx`, `PalSelectorModal.tsx`, `palworld_research/`, `palworld_xgp_import_temp/`, `palworld_breeding_research.md`, `research_palworld_gg.md`).
* **Berkas Akademik & Pribadi Lain** (`CV_Badar_Rahman.tex`, `generate_laprak.py`, `fix_generate_laprak.py`, `all_pdf_text.txt`, `extracted_slides_text.txt`, `extracted_p*.png`, `page*_img*.png`, `section_*_footer.xml`, `.hermes/desktop-attachments/IBM_Slide...`, `TUGAS UAS - BAHAN AJARdocx.docx`).
* **Environment & Vault Lain** (`langflow_env/`, `.obsidian/`, `.codegraph/`, file kosong `2026-07-26.md`, `Untitled*.md`, `get_forecast.md`, `get_mbg_status.md`).
* **Risiko**: Menjalankan `git add .` secara tidak sengaja dapat langsung mengunggah folder `src/`, `.hermes/`, `master_historis_pangan_cirebon_clean.csv` (205 MB, ditolak GitHub!), atau file pribadi ke repo publik `DarRahman/PasarCirebon`.
