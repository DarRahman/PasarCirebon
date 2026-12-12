# 03 - Audit Pemodelan Machine Learning (XGBoost) & Validasi

Berkas target: `update_harian.py:488-745`, `app.py:76-250, 544-764`, `forecast_14_hari.csv`, `validation_metrics.csv`, dan `validation_detail.csv`.

---

## 1. Temuan Utama: XGBoost Kalah dari *Naive Persistence Baseline* di Semua Irisan Evaluasi

Untuk menguji apakah model **Direct Multi-Horizon XGBoost 14 Hari** saat ini benar-benar memberikan nilai tambah dibanding metode paling sederhana (**Naive Persistence**: menebak harga 14 hari ke depan sama dengan harga terakhir pada cutoff `2026-11-27`, dibulatkan ke Rp 500), dilakukan benchmark langsung terhadap `validation_detail.csv` (`2026-11-28` s.d. `2026-12-11`, pasar fisik, pasangan non-korup):

| Irisan Evaluasi (`2026-11-28` .. `2026-12-11`) | Jumlah Baris | XGBoost Mean APE | Naive Mean APE | XGBoost MAE | Naive MAE | Pemenang |
| :--- | ---: | :---: | :---: | :---: | :---: | :---: |
| **Semua baris validasi (pasangan wajar)** | 7.196 | 2,98% | **2,44%** | Rp 814,8 | **Rp 757,2** | **Naive** |
| **Hanya baris laporan pasar RIIL (non-ffill)** | 2.778 | 4,35% | **3,28%** | Rp 1.368,1 | **Rp 1.195,1** | **Naive** |
| **Seri tidak datar (`std > 0`), semua baris** | 1.512 | 7,48% | **6,65%** | Rp 2.285,7 | **Rp 2.200,7** | **Naive** |
| **Seri tidak datar + laporan pasar RIIL saja** | 1.116 | 7,08% | **5,91%** | Rp 2.283,2 | **Rp 2.071,7** | **Naive** |

### Akar Penyebab Mengapa XGBoost Kalah
1. **3 dari 11 fitur bernilai konstan (*dead features*)**: `Curah_Hujan` (`0.0`), `Suhu_Rata` (`27.0`), dan `Sentimen_Berita` (`-0.4`) tidak menyumbang informasi apa pun.
2. **Model pohon (*tree-based*) memprediksi level harga mentah, bukan perubahan (`Δy`)**: XGBoost tidak dapat melakukan ekstrapolasi di atas nilai maksimum historis. Saat rezim harga naik di 2026 (inflasi beras/minyak/daging dibanding 2017-2022), prediksi level mentah cenderung tertarik turun (*mean reversion bias*) ke rezim harga tahun-tahun sebelumnya.
3. **Pelatihan didominasi 74,6% data sintetis datar (`ffill`/`bfill`)**: Pohon keputusan berkapasitas kecil (`n_estimators=35`) mempelajari pola split semu dari `Hari_Dalam_Tahun` dan `Jarak_Ke_Hari_Raya` alih-alih dinamika pasokan-permintaan riil.
4. **Lag statis pada horizon jauh (`H+1` s.d. `H+14`) dengan split tunggal**: Tanpa validasi silang runtun waktu (*rolling origin / walk-forward backtest*), hiperparameter dan fitur tidak pernah teruji pada beberapa musim berbeda (misalnya menjelang Ramadan/Idulfitri vs bulan biasa).

---

## 2. Ilusi Akurasi Evaluasi & Bug `MAPE = 0,00%` pada Pasangan `NaN`

Audit `validation_metrics.csv` (630 baris) dan `validation_detail.csv` (`7.406` baris pasar fisik) menunjukkan metrik yang ditampilkan saat ini sangat menyesatkan:

1. **61,2% evaluasi dihitung pada data sintetis `ffill`**:
   * Baris laporan riil: `2.876` (`38,8%`) -> Mean APE **4,24%**, MAE **Rp 1.336,1**.
   * Baris sintetis `ffill`: `4.530` (`61,2%`) -> Mean APE **2,06%**, Median APE **0,00%**, MAE **Rp 455,3**.
2. **79,6% seri validasi datar sempurna (`std == 0`)**:
   * Sebanyak `421 / 529` pasangan pasar-komoditas tidak mengalami perubahan harga sama sekali selama 14 hari uji (termasuk 24 komoditas yang sudah mati berbulan-bulan/bertahun-tahun!).
   * Sebanyak **272 / 630 pasangan (43,2%)** menghasilkan `MAPE = 0,00%` dan `MAE = Rp 0`.
3. **Bug Parah: 13 Pasangan yang Gagal Prediksi (`NaN`) Dilaporkan `MAPE = 0.0` dan `Akurat = 14/14`**:
   * Di `update_harian.py:567-574` dan `597-604`, pasangan yang datanya habis terhapus jadi `NaN` (oleh bug `floor/ceiling` pada `Telur`, `Beras Bulog Premium`, `Minyak Goreng Sania`, `Minyak Goreng Filma`) masuk ke cabang fallback yang secara harfiah mengembalikan:
     ```python
     "MAPE_Validasi": 0.0, "MAE_Validasi": 0.0, "Akurat_Count": 14, "Total_Count": 14
     ```
   * Akibatnya, 13 pasangan yang prediksinya **100% `NaN`** di `forecast_14_hari.csv` (182 baris `NaN`) justru menaikkan rata-rata akurasi di `validation_metrics.csv`!
4. **Error ekstrem pada komoditas aktif bergejolak**:
   * Contoh 5 MAPE terburuk pada periode `2026-11-28..2026-12-11`:
     * `Pasar Palimanan | Indomie Kari Ayam`: **54,76%** (`MAE Rp 1.643`)
     * `Pasar Palimanan | Ubi Jalar`: **39,99%** (`MAE Rp 2.429`)
     * `Pasar Pasalaran | Kol`: **31,19%** (`MAE Rp 5.321`)
     * `Pasar Palimanan | Sawi Petsay`: **29,84%** (`MAE Rp 3.643`)
     * `Pasar Palimanan | Teri Medan Kering`: **24,29%** (`MAE Rp 18.464`, `0/14` hari akurat)

---

## 3. *Train-Serve Skew* pada `"Semua Pasar (Gabungan)"` (`update_harian.py:498-514, 633-649`)

* Saat membangun `df_gabungan` di baris `498-510`, agregasi hanya menyertakan `Harga_Bersih`, `Curah_Hujan`, `Suhu_Rata`, `MBG_Aktif`, `Sentimen_Berita`, `Is_Imputed`, `Hari_Dalam_Tahun`, `Jarak_Ke_Hari_Raya`, `Lag_1`, `Lag_2`, `Lag_7`.
* **Kolom `Rolling_Mean_7` dan `Rolling_Std_7` terlupa tidak diagregasikan**, sehingga di `df_gabungan` nilainya `NaN`.
* Saat `fit()` (`baris 633 & 685`), `.fillna(0)` mengubah kedua fitur menjadi **`0.0` di seluruh data latih**.
* Namun saat `predict()` (`baris 645-646 & 695-696`), keduanya dihitung ulang dari `Harga_Bersih` dan diisi nilai rupiah riil (misal `Rolling_Mean_7 = 35000.0`).
* **Dampak**: Distribusi fitur saat pelatihan (`0.0`) bertolak belakang dengan saat inferensi (`Rp 10.000 - Rp 150.000`).

---

## 4. Ketidaksinkronan Model antara `update_harian.py` dan `app.py`

Dokumentasi (`README.md`, `CLAUDE.md`) mengklaim dashboard `app.py` menyajikan hasil *pre-calculated* dari `update_harian.py` tanpa melatih ulang model di sisi pengguna. **Faktanya bertentangan**:

| Aspek | `update_harian.py` (CI / Pre-calc) | `app.py` Halaman 3 (`get_forecast`) |
| :--- | :--- | :--- |
| **Dipakai oleh** | `forecast_14_hari.csv`, Halaman 6 NLQ (`get_forecast_precalculated`) | Halaman 3 Dashboard Peramalan (`app.py:577`) |
| **Jumlah Fitur** | **11 fitur** (termasuk `Rolling_Mean_7`, `Rolling_Std_7`) | **9 fitur** (tanpa rolling features) |
| **Hiperparameter** | `n_estimators=35`, `lr=0.08`, `depth=4/5`, `reg_lambda=1.0/0.0` | `n_estimators=30`, `lr=0.1`, `depth=5`, `reg_lambda=default` |
| **Eksekusi** | Offline di GitHub Actions | Melatih **28 model XGBoost langsung di Streamlit** setiap ganti pilihan komoditas/pasar |
| **Hasil Prediksi** | Bisa berbeda dari Halaman 3 | Bisa berbeda dari Halaman 6 NLQ untuk komoditas & pasar yang sama! |

---

## 5. Cacat Logika Evaluasi Pasca-Deployment (`app.py:680-762`)

* Expander *"Evaluasi Akurasi Pasca-Deployment (Mulai 30 Juni 2026)"* memotong `train < 2026-06-30` dan `actual >= 2026-06-30`.
* Pada 12 Desember 2026, `len(post_deploy_actual)` sudah mencapai **~165 hari** (atau 92 hari di `clean.csv` lokal).
* Loop baris `715-737` melatih **~165 model XGBoost terpisah secara langsung di browser** (`H+1` sampai `H+165`), memakai `Lag_1/2/7` beku dari **29 Juni 2026** untuk meramalkan harga **Desember 2026**!
* Ini melanggar desain proyek sendiri (yang menegaskan horizon realistis hanya 14 hari), membuat halaman macet berat saat dibuka, dan secara metodologi salah (seharusnya *rolling 14-day walk-forward evaluation* yang dihitung offline).

---

## 6. Cacat Fitur Kalender & `HOLIDAYS` (`update_harian.py:461-478`, `app.py:51-74, 97-100`)

1. **Duplikasi daftar `HOLIDAYS` di 3 tempat terpisah** (`app.py:51`, `update_harian.py:461`, `update_harian.py:519`).
2. **Bug setelah `2027-12-25`**: `idx = np.clip(idx, 0, len(HOLIDAYS) - 1)` akan menjepit ke tanggal `2027-12-25`, sehingga `Jarak_Ke_Hari_Raya` menjadi **bilangan negatif** yang makin besar setiap hari mulai 2028.
3. **Asimetri efek hari raya**: Hanya menghitung jarak *menuju* hari raya berikutnya (`> 0`), tidak menangkap lonjakan harga *sesaat sebelum* (H-7..H-1) vs *sesaat setelah* (H+1..H+7) atau periode bulan **Ramadan** (30 hari penuh menjelang Idulfitri yang secara historis paling dominan memengaruhi harga pangan di Indonesia).
4. **Cakupan hari raya terbatas**: Hanya memuat Tahun Baru Masehi, Idulfitri, Iduladha, dan Natal (belum memasukkan Tahun Baru Imlek atau fase Ramadan).
