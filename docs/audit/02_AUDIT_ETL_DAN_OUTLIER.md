# 02 - Audit Pipeline ETL, Scraping, Fitur Eksternal & Deteksi Outlier

Berkas target utama: `update_harian.py` (749 baris) dan `scrape_historis_pandas.py` (180 baris).

---

## 1. Bug Fitur Cuaca: 100% Jatuh ke Fallback Konstan (`update_harian.py:81-124`)

### Bukti Kode
Pada fungsi `fetch_weather_data(start_date, end_date)` (`baris 84-90`):
* Jika `end_date >= today_ts`, kode mengirim `start_date` dan `end_date` langsung ke endpoint forecast Open-Meteo (`api.open-meteo.com/v1/forecast`).
* Saat `main()` memanggil `fetch_weather_data(min_date, max_date)` pada baris `348`:
  1. `min_date` bernilai `2017-10-17` dan `max_date` bernilai hari ini (`end_date >= today_ts` bernilai `True`).
  2. Permintaan `start_date=2017-10-17` ke endpoint forecast langsung ditolak (HTTP 400 Bad Request) karena endpoint forecast tidak melayani rentang historis 9 tahun.
  3. Kode lalu mencoba endpoint archive Open-Meteo (`archive-api.open-meteo.com/v1/archive`) untuk rentang 9 tahun sekaligus sampai hari ini (archive API memiliki jeda 2-5 hari dan `timeout=10` sering habis).
  4. Ketika keduanya gagal, kode diam-diam jatuh ke fallback baris `120-124`: mengisi `Curah_Hujan = 0.0` dan `Suhu_Rata = 27.0` untuk seluruh hari.

### Bukti Faktual di `master_historis_pangan_cirebon_clean.csv`
* `Curah_Hujan == 0.0`: **1.765.800 / 1.765.800 baris (100,0%)**
* `Suhu_Rata == 27.0`: **1.765.800 / 1.765.800 baris (100,0%)**

### Solusi yang Benar
* Pisahkan pengambilan menjadi dua tahap bersih: endpoint archive (sampai `today - 5 days`, disimpan inkremental di `data/weather_history.csv` agar tidak unduh 9 tahun setiap hari) + endpoint forecast (dari `today - 5 days` s.d. `today + 16 days`), lalu gabungkan dan deduplikasi berdasarkan `Tanggal`.

---

## 2. Kebocoran Waktu & Varians Nol pada `Sentimen_Berita` (`update_harian.py:169-211, 349, 441`)

### Masalah Logika
* `news_sent = fetch_news_sentiment()` dipanggil **satu kali** mengambil maksimal 15 headline RSS Google News terbaru hari ini.
* Baris `441`: `df_clean["Sentimen_Berita"] = news_sent` menempelkan angka skalar tunggal hari ini ke **seluruh 1.765.800 baris mulai tahun 2017 sampai 2026**.

### Bukti Faktual
* Nilai unik `Sentimen_Berita` di seluruh dataset bersih: **`{-0.4}` (hanya 1 nilai)**.
* Secara metodologi *machine learning*, ini menggabungkan dua cacat: **varians nol** (fitur tidak pernah digunakan untuk split oleh pohon keputusan) dan **temporal leakage** secara konseptual (informasi berita 2026 ditempel ke data latih 2017).

### Solusi yang Benar
* Hapus `Sentimen_Berita` dari fitur latih historis XGBoost sampai tersedia arsip log sentimen harian historis yang disimpan inkremental per tanggal (`data/sentiment_daily_log.csv`), atau gunakan khusus sebagai sinyal indikator deskriptif/alert di dashboard saja.

---

## 3. Kelemahan Heuristik `MBG_Aktif` (`update_harian.py:23-78`)

* **Logika asumsi keras (*hardcoded*)**: Program MBG diasumsikan aktif merata sejak `2026-03-01` (baris 74), nonaktif hari Minggu, dan nonaktif pada rentang libur sekolah statis (`22 Jun - 11 Jul 2026`, `22 Des - 3 Jan`). Hari libur nasional tanggal merah di luar Minggu tidak diperhitungkan.
* **Berita penundaan MBG tidak persisten**: `fetch_mbg_news_events()` hanya membaca RSS Google News yang tersedia saat script berjalan. Berita jeda MBG beberapa bulan lalu akan hilang dari RSS, sehingga label historis `MBG_Aktif` di masa lalu berubah-ubah setiap kali ETL dijalankan ulang (*non-reproducible pipeline*).
* **Distribusi timpang**: Dari `1.765.800` baris, hanya `73.440` (4,16%) bernilai `1` (semua di tahun 2026), sehingga efeknya sangat mudah bercampur (*confounded*) dengan tren inflasi tahun 2026.

---

## 4. Kerusakan Masif Akibat Aturan `get_price_floor()` & `get_price_ceiling()` (`update_harian.py:127-167`)

Fungsi pemfilteran berbasis *substring* kasar menyebabkan *false positive* berskala puluhan ribu baris sekaligus *false negative* pada 57 komoditas lain:

### A. *False Positive* Parah (Data Pasar Valid Dihancurkan)
1. **Substring `"telur"` (`floor = 15.000`, `ceiling = 50.000`)**:
   * Dirancang untuk `Telur Ayam Broiler` (per kg, median `Rp 27.000`), tetapi ikut menyapu tiga komoditas yang di Kepokmas dijual **per butir**:
     * `Telur Ayam Kampung` (median `Rp 3.000`): **7.229 / 7.272 baris (99,4%) dihapus!**
     * `Telur Bebek Asin` (median `Rp 3.300`): **6.420 / 6.434 baris (99,8%) dihapus!**
     * `Telur Bebek Mentah` (median `Rp 3.000`): **6.087 / 6.095 baris (99,9%) dihapus!**
   * **Efek berantai parah di `clean.csv`**:
     * Di pasar yang tidak punya satu pun typo `>= Rp 15.000` (misal Pasar Sumber untuk ketiga telur, Pasar Ciledug & Palimanan untuk Telur Bebek Mentah), seluruh seri menjadi **100% `NaN`** dan menghasilkan **182 `NaN`** di `forecast_14_hari.csv`.
     * Di pasar yang kebetulan memiliki 1-2 typo `Rp 25.000-35.000` (misal Pasar Babakan, Ciledug, Pasalaran), justru hanya angka typo itulah yang selamat dari `floor = 15.000`, lalu `ffill().bfill()` menyalin angka typo tersebut ke seluruh **3.270 hari**, menjadikan harga bersih telur per butir **Rp 25.000 - Rp 35.000** (10x lipat harga nyata)!
2. **Substring `"daging ayam"` (`ceiling = 60.000`)**:
   * Dirancang untuk `Daging Ayam Broiler` (median `Rp 34.000`), tetapi ikut menghantam `Daging Ayam Kampung` (median asli `Rp 70.000`, p95 `Rp 75.000`): **4.088 / 5.289 baris (77,3%) terhapus!**
   * Akibatnya median `Daging Ayam Kampung` di `clean.csv` turun tidak realistis ke `Rp 30.000 - Rp 57.000`.
3. **Substring `"beras"` (`ceiling = 30.000`) & `"minyak"` (`ceiling = 30.000`)**:
   * Menghapus **100%** data `Beras Bulog Premium` (`95/95` baris, `Rp 32.000-40.000`) dan `Minyak Goreng Sania` (`1/1` baris, `Rp 80.000`), memicu tambahan `NaN` di `forecast_14_hari.csv`.

### B. *False Negative* (57 dari 90 Komoditas Jatuh ke Default `[0, 300.000]`)
* Karena `floor = 0` dan `ceiling = 300.000`, typo 3 digit pada 57 komoditas (seperti `Garam Beryodium Rp 250`, `Ikan Tongkol Rp 260`, `Susu Kental Manis Rp 370`, `Margarine Blue Band Rp 700`, `Tepung Terigu Rp 1.000`) tidak tersaring oleh batas domain.

---

## 5. Bug Kritis Detektor Outlier: 5.105 Lonjakan Lolos (`update_harian.py:393-416`)

### Bukti Kode
```python
elif i > 0:
    diff = p - clean_prices[-1] if not pd.isna(p) else np.nan
    if not pd.isna(diff):
        ...
    else:
        clean_prices.append(p)
```

### Mengapa Fatal
* Karena data di-reindex harian penuh (`freq='D'`) dan 34%-66% hari per pasar tidak ada laporan (`NaN`), maka `clean_prices[-1]` sangat sering bernilai `NaN`.
* Demikian pula jika hari `t-1` baru saja ditandai outlier (`clean_prices.append(np.nan)`), maka pada hari `t`, `clean_prices[-1]` bernilai `NaN`.
* Saat `clean_prices[-1]` adalah `NaN`, `diff` menjadi `NaN`, lalu eksekusi langsung melompat ke `else: clean_prices.append(p)` **tanpa pernah menguji IQR maupun batas persentase `40%`/`80%`**.

### Hasil Simulasi Audit pada 466.973 Baris Mentah
* Lonjakan outlier yang **tertangkap** oleh loop saat ini: **2.887 baris**.
* Lonjakan outlier yang **lolos total** hanya karena hari sebelumnya `NaN`/outlier: **5.105 baris** (1,77x lebih banyak daripada yang tertangkap!).

### Catatan Tambahan pada Logika IQR & Persentase
* `diffs = g_resampled["Harga"].diff()` di baris `369` juga dihitung pada seri harian ber-`NaN`, sehingga hanya menghitung selisih untuk **dua hari berturut-turut yang sama-sama tidak kosong**. Pada pasar jarang melapor (seperti Jamblang), sebagian besar pasang pengamatan terpisah 2-7 hari sehingga `diffs` jauh lebih sedikit dan bisa bias.
* Pengali `6.0 * IQR` digabung `max(5000, 0.25 * median)` dan `pct_change > 0.4` kadang tetap menandai lonjakan nyata pasar (misal fluktuasi `Bawang Bombay` 2020 saat awal pandemi dari Rp 30.000 ke Rp 120.000 dalam 1 bulan) jika tidak menggunakan perbandingan multi-pasar (*cross-market consensus*): jika mayoritas pasar Cirebon naik bersama pada tanggal yang sama, itu **kenaikan riil pasar**, bukan typo petugas.

---

## 6. Rusaknya 75,7% *Audit Trail* (`update_harian.py:365-367, 390, 428`)

### Kronologi Bug
1. Baris `365-367`: Nilai yang melanggar `[floor, ceiling]` langsung ditimpa menjadi `np.nan` di kolom `g_resampled["Harga"]`.
2. Baris `390`: `original_prices = g_resampled["Harga"].tolist()` baru menyalin *setelah* nilai typo itu terhapus jadi `NaN`.
3. Baris `428`: `g_resampled["Harga_Original"] = g_resampled["Harga_Original"].fillna(g_resampled["Harga_Bersih"])` mengisi `NaN` tersebut dengan `Harga_Bersih`.

### Bukti Faktual
* Total `Is_Imputed == True` di `clean.csv`: **26.079 baris**.
* Baris `Is_Imputed == True` yang memiliki `Harga_Original == Harga_Bersih`: **19.733 baris (75,7%)**.
* Akibatnya, 3 dari 4 anomali pada tab **Deteksi Anomali Harga** di `app.py` tidak menampilkan angka typo aslinya (seolah-olah `Harga_Original == Harga_Bersih`).

---

## 7. Ekspansi Sintetis Global `min_date` + `bfill()` (`update_harian.py:343, 356, 423`)

### Bukti Kode
```python
min_date = df_total["Tanggal"].min() # 2017-10-17 (GLOBAL!)
...
g_resampled = g.reindex(pd.date_range(start=min_date, end=max_date, freq='D'))
...
g_resampled["Harga_Bersih"] = g_resampled["Harga_Bersih"].interpolate(method="linear").ffill().bfill()
```

### Dampak Fatal
* Komoditas yang baru mulai dicatat pada `2026-06-01` (termasuk `Kayu Meranti` yang **hanya memiliki 1 baris** pada `2026-06-03` dan `Minyak Goreng Sania` 1 baris pada `2026-06-29`) dipaksa di-`reindex` mundur ke `2017-10-17` dan diisi dengan `bfill()` + `ffill()` menjadi **3.343 baris sintetis** per pasar!
* Data mentah `447.883` baris membengkak **3,94x lipat** menjadi `1.765.800` baris (`74,6%` sintetis).
* Hal ini pula yang memicu `app.py:851` melaporkan *"Baris Tambahan Ffill"* secara keliru karena mayoritas baris tambahan berasal dari `bfill` mundur bertahun-tahun untuk komoditas baru dan `ffill` maju bertahun-tahun untuk 24 komoditas yang sudah mati sejak 2023-2025.

---

## 8. Kelemahan Scraper Kepokmas (`update_harian.py:214-306`)

1. **Hanya men-scrape bulan berjalan (`today.year, today.month`)**: Jika petugas pasar baru menginput laporan tanggal 30/31 bulan lalu pada tanggal 1-3 bulan baru, data akhir bulan lalu tidak pernah ditarik (sebaiknya pada tanggal 1-5 setiap bulan ikut menarik bulan sebelumnya).
2. **Timeout terlalu sempit (`timeout=4`) & tanpa retry**: Server pemda sering lambat; berbeda dengan `scrape_historis_pandas.py` yang memakai `timeout=15` dan 3x retry.
3. **Koreksi `< 200.0` menimpa data mentah sebelum audit**: Baris `274-275` mengalikan harga `< 200` dengan `1000` *sebelum* menyimpan ke `master_historis_pangan_cirebon.csv`, sehingga menghilangkan jejak angka mentah asli dari web dan tidak sinkron dengan dokumentasi README yang mencontohkan `Rp 350 -> Rp 3.500`.
4. **Protokol HTTP polos tanpa validasi skema tabel**: Mengakses portal `kepokmas.cirebonkab.go.id/statistik-wilayah` tanpa verifikasi/fallback HTTPS dan tanpa validasi struktur header kolom sebelum membaca `cols[1]` dan `cols[2 + idx]`.
5. **Filter non-pangan parsial**: Baris `263` hanya melewati `"elpiji"`, tidak menyaring barang konstruksi/non-pangan (`besi beton`, `kayu`, `semen`, `paku`, `triplek`, dll.).
