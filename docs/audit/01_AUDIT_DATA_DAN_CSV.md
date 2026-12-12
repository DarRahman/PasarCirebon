# 01 - Audit Forensik Dataset & Seluruh Berkas CSV

Audit dilakukan langsung terhadap berkas CSV pasca-pull commit `91dd768` (`2026-12-11`) dan berkas CSV lokal *untracked* di direktori `PasarCIrebon`.

---

## 1. Inventaris & Status Berkas CSV

| Berkas | Status Git | Ukuran / Baris | Rentang Tanggal | Temuan Utama |
| :--- | :--- | :--- | :--- | :--- |
| `master_historis_pangan_cirebon.csv` | Tracked | ~26 MB / **466.973 baris** | `2017-10-17` s.d. `2026-12-11` | Skema 2 kolom harga redundan; 16 komoditas korup Juni 2026; barang non-pangan; 24 komoditas mati; duplikasi semantik nama. |
| `master_historis_pangan_cirebon_clean.csv` | Untracked (lokal) | ~205 MB / **1.765.800 baris** | `2017-10-17` s.d. `2026-09-29` | **Basi 73 hari** dibanding raw; membengkak 3,94x (74,6% sintetis); 100% cuaca & sentimen konstan; 75,7% audit trail rusak; `NaN` pada seri telur. |
| `master_historis_pangan_cirebon_filtered.csv` | Untracked (lokal) | ~2,38 MB / **48.418 baris** | `2017-10-17` s.d. `2026-06-29` | Basi di Juni 2026; bergantung pada kolom usang `Harga_Numerik`. |
| `forecast_14_hari.csv` | Tracked | **8.820 baris** (`8 pasar x 90 komoditas` parsial) | `2026-12-12` s.d. `2026-12-25` | Mengandung **182 nilai `NaN`** (13 pasangan pasar-komoditas gagal prediksi total). |
| `validation_metrics.csv` | Tracked | **630 baris** | Periode uji 14 hari | **272/630 (43,2%) `MAPE = 0,00%`**; 13 pasangan `NaN` tercatat `MAPE=0.0, Akurat=14/14`. |
| `validation_detail.csv` | Tracked | **8.638 baris** (`7.406` pasar fisik) | `2026-11-28` s.d. `2026-12-11` | **61,2% (4.530 baris)** pasar fisik bukan data laporan riil melainkan `ffill`; 79,6% seri datar (`std == 0`). |

---

## 2. Masalah Skema & Redundansi Kolom (`master_historis_pangan_cirebon.csv`)

* **Kolom harga ganda (`Harga_Numerik` dan `Harga`)**:
  * `Harga_Numerik`: `425.581` non-null, **`41.392` NULL** (100% NULL mulai `2026-06-01` s.d. `2026-12-11` karena `scrape_historis_pandas.py` menulis `Harga_Numerik` sedangkan `update_harian.py` menulis `Harga`).
  * `Harga`: `466.973` non-null, `0` NULL.
  * Pada irisan non-null (`425.581` baris), keduanya identik (`0` mismatch), sehingga `Harga_Numerik` sepenuhnya redundan namun tidak pernah dihapus dari master CSV.
  * **Dampak**: Memperbesar ukuran CSV di Git tanpa nilai tambah dan mematahkan skrip lama (`filter_komoditas.py`) yang masih membaca `Harga_Numerik`.
* **Duplikasi kunci `(Tanggal, Pasar, Komoditas)`**: `0` baris duplikat eksak (sudah terjaga oleh `drop_duplicates(keep="last")`).
* **Presisi nominal non-kelipatan Rp 500**: Terdapat **6.010 baris mentah (1,29%)** yang bukan kelipatan Rp 500 (misalnya `Rp 118.020`, `Rp 53.700`, `Rp 370`, `Rp 260`).

---

## 3. Ketimpangan Kelengkapan Data Mentah (*Completeness*) per Pasar

Rentang kalender penuh `2017-10-17` s.d. `2026-12-11` mencakup **3.343 hari**. Tidak satu pun pasar melaporkan setiap hari secara konsisten:

| Pasar | Baris Mentah | Hari Melapor / 3.343 | % Hari Aktif | Jumlah Komoditas | *Cell Fill Rate* | Rentang Laporan |
| :--- | ---: | :---: | :---: | :---: | :---: | :--- |
| **Pasar Ciledug** | 129.380 | 2.188 | 65,5% | 88 | 44,0% | `2017-10-24` .. `2026-12-11` |
| **Pasar Babakan** | 74.071 | 1.959 | 58,6% | 75 | 29,5% | `2017-10-23` .. `2026-12-11` |
| **Pasar Sumber** | 71.306 | 1.666 | 49,8% | 82 | 26,0% | `2017-10-24` .. `2026-12-11` |
| **Pasar Pasalaran** | 67.246 | 1.831 | 54,8% | 76 | 26,5% | `2017-11-22` .. `2026-12-11` |
| **Pasar Palimanan** | 58.255 | 1.624 | 48,6% | 86 | 20,3% | `2017-10-17` .. `2026-12-11` |
| **Pasar Cipeujeuh** | 36.617 | 1.497 | 44,8% | 64 | 17,1% | `2017-10-20` .. `2026-12-08` |
| **Pasar Jamblang** | 30.098 | 1.139 | 34,1% | 69 | **13,0%** | `2017-12-22` .. `2026-12-11` |

**Implikasi Kritis**: Di Pasar Jamblang, **87% sel `(Tanggal, Komoditas)` kosong** di data mentah. Mengisi seluruh celah tersebut secara otomatis dengan `reindex` global + `ffill().bfill()` membuat mayoritas dataset bersih menjadi data buatan, bukan observasi pasar.

---

## 4. Temuan Forensik Korupsi Khusus Periode Juni 2026 (`2026-06-01` s.d. `2026-06-29`)

Audit lintas bulan (Mei vs Juni vs Juli 2026) menemukan anomali struktural berat yang **hanya terjadi di Juni 2026**:
* Jumlah baris melonjak dari `6.317` (Mei) menjadi `7.535` (Juni), lalu kembali ke `6.618` (Juli).
* Jumlah komoditas unik melonjak dari `63` (Mei) menjadi `80` (Juni), lalu kembali ke `64` (Juli).
* **16 komoditas muncul EKSKLUSIF di Juni 2026** (tidak ada di Mei maupun Juli 2026), dan **100% memiliki `Harga_Numerik` non-null** (artinya berasal dari proses scraping historis batch awal `scrape_historis_pandas.py` sebelum `update_harian.py` aktif):

| Komoditas (Hanya Juni 2026) | Baris | Min (Rp) | Median (Rp) | Max (Rp) | Analisis Masalah |
| :--- | ---: | ---: | ---: | ---: | :--- |
| `Kangkung` | 56 | 170.000 | 170.000 | 170.000 | Mustahil secara ekonomi; kuat dugaan pergeseran baris/kolom tabel HTML dari komoditas daging. |
| `Tepung Terigu Segitiga Biru` | 64 | 80.000 | 80.000 | 120.000 | Duplikat ejaan dari `Tepung Terigu Segi Tiga Biru` (normal Rp 12.000/kg), harga 7x-10x lipat. |
| `Ikan Kembung Layang` | 62 | 110.000 | 110.000 | 120.000 | Harga tidak wajar (~3,5x harga ikan kembung normal Rp 32.000/kg). |
| `Mie Instan Sedaap Soto` | 161 | 24.000 | 45.000 | 80.000 | Kemungkinan satuan per karton/dus atau pergeseran baris (bandingkan Indomie satuan Rp 2.800). |
| `Minyak Goreng Sania` | 1 | 80.000 | 80.000 | 80.000 | Hanya 1 baris tunggal; kemungkinan kemasan jerigen/2-5L atau salah baris. |
| `Beras Bulog Premium` | 95 | 32.000 | 38.000 | 40.000 | Kemungkinan kemasan sak/5 kg, tetapi diperlakukan setara per kg lalu habis terhapus oleh `ceiling=30.000`. |
| `Besi Beton 10 mm` | 94 | 20.000 | 20.000 | 21.000 | **Non-pangan (material bangunan)** lolos masuk ke dataset pangan pokok. |
| `Kayu Meranti` | 1 | 35.000 | 35.000 | 35.000 | **Non-pangan (material bangunan)**, hanya 1 baris, namun di-`bfill` jadi 3.343 baris di `clean.csv`. |
| `Garam Beryodium Bata` | 52 | 7.000 | 7.000 | 7.000 | Hanya muncul 1 bulan. |
| `Ikan Asin Kembung`, `Peda`, `Teri` | 365 | 10.000 | 16.000-20.000 | 24.000 | Hanya muncul 1 bulan; setelahnya mati dan di-`ffill` datar sampai Desember 2026. |
| `Jagung Manis`, `Jagung Pipilan Kering` | 115 | 3.000 | 4.000-9.500 | 9.500 | Duplikat semantik dari `Jagung Pipilan`. |
| `Kacang Panjang`, `Ketela Pohon/Singkong` | 217 | 3.500 | 3.500-22.000 | 23.000 | `Ketela Pohon/Singkong` duplikat semantik dari `Singkong`. |

---

## 5. Komoditas Non-Pangan, Perubahan Satuan & Duplikasi Semantik

1. **Komoditas Non-Pangan Masih Bercampur**:
   * `Gas Elpiji`: **2.899 baris** (`2018-01-01` s.d. `2026-06-29`). Meskipun `update_harian.py:263` memfilter `"elpiji"` untuk scraping baru, data historis 2018-2026 dari `scrape_historis_pandas.py` tidak pernah dibersihkan dari master CSV.
   * `Besi Beton 10 mm` (`94` baris) dan `Kayu Meranti` (`1` baris) tidak difilter sama sekali.
2. **Perubahan Satuan Kemasan di Tengah Seri (*Unit Shift*)**:
   * `Susu Bubuk Dancow Putih` memiliki median **Rp 52.700** pada Mei-Juni 2026 lalu jatuh mendadak ke **Rp 11.500** pada Juli 2026 (penurunan >78%, kuat indikasi perubahan satuan pelaporan dari kotak 400g ke kemasan kecil/sachet tanpa kolom `Satuan`).
   * Kelompok **Telur** mencampur satuan **per kg** (`Telur Ayam Broiler`, median `Rp 27.000`) dan **per butir** (`Telur Ayam Kampung` median `Rp 3.000`, `Telur Bebek Asin` `Rp 3.300`, `Telur Bebek Mentah` `Rp 3.000`) tanpa atribut satuan eksplisit.
3. **Duplikasi Semantik & Inkonsistensi Penamaan Komoditas**:
   * Tepung terigu terpecah menjadi 6 entitas: `Cakra Kembar`, `Tepung Terigu Cakra Kembar`, `Kunci Biru`, `Tepung Terigu Kunci Biru`, `Segitiga Biru`, `Tepung Terigu Segi Tiga Biru`, dan `Tepung Terigu Segitiga Biru`.
   * Singkong terpecah: `Singkong` vs `Ketela Pohon/Singkong`.
   * Jagung terpecah: `Jagung Pipilan` vs `Jagung Pipilan Kering`.
   * Kacang tanah terpecah: `Kacang Tanah kupas` vs `Kacang Tanah/Suuk`.
   * Inkonsistensi kapitalisasi (*Title Case*): `Bawang putih Katingan`, `Gula Pasir lokal`, `Kacang Tanah kupas`.
4. **24 dari 90 Komoditas (26,7%) Sudah Tidak Aktif (>90 Hari)**:
   * Termasuk komoditas yang berhenti sejak 2023-2025 (`Cakra Kembar` terakhir `2023-10-10`, `Kunci Biru` `2023-10-10`, `Tepung Terigu Cakra Kembar` `2024-01-15`, `Segitiga Biru` `2025-07-14`, `Minyak Goreng Filma` `2025-08-18`) dan seluruh 16 komoditas anomali Juni 2026.

---

## 6. Sampel Anomali Nilai Ekstrem Nyata di Data Mentah

* **Typo nilai terlalu kecil (kekurangan 1-2 angka nol, lolos filter `< 200`)**:
  * `Garam Beryodium`: `Rp 250` (5+ baris di Pasar Babakan, 2020)
  * `Ikan Tongkol`: `Rp 260` (1 baris; median asli `Rp 30.000`)
  * `Susu Kental Manis` (Bendera Putih, Bendera Cokelat, Indomilk): `Rp 370` (median asli `Rp 11.000-12.000`)
  * `Margarine Blue Band`: `Rp 700` (median asli `Rp 9.500`)
  * `Gula Pasir lokal`, `Tepung Terigu Segi Tiga Biru`, `Kol`: `Rp 1.000`
  * `Buncis`, `Minyak Goreng Bimoli`: `Rp 1.200`
* **Typo nilai terlalu besar (kelebihan 1 angka nol)**:
  * `Ikan Asin Tiga Wajan`: `Rp 400.000` (median asli `Rp 40.000`)
  * `Cabe Rawit Hijau`: `Rp 350.000` (median asli `Rp 35.000`)
  * `Ikan Bandeng`: `Rp 335.000` (median asli `Rp 32.000`)
  * `Daging Ayam Kampung`: `Rp 320.000` (median asli `Rp 70.000`)
  * `Bawang Putih`: `Rp 320.000` (median asli `Rp 33.000`)
  * `Gas Elpiji`: `Rp 200.003` (typo `20.000` + digit liar `3`)
  * `Beras Medium`: `Rp 118.020` (median asli `Rp 12.500`)
  * `Indomie Kari Ayam`: `Rp 108.000` (median asli `Rp 2.800`; kemungkinan harga 1 kardus)
