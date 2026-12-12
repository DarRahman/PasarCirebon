import argparse
import requests
from bs4 import BeautifulSoup
import pandas as pd
import numpy as np
import datetime
import os
import time
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
import xgboost as xgb

from calendar_features import add_calendar_features
from etl_rules import (
    clean_and_detect_outliers,
    consolidate_raw_price_schema,
    filter_and_canonicalize,
    get_commodity_rule,
    is_non_food_commodity,
    load_commodity_config,
)
from forecasting import (
    build_combined_market_df,
    evaluate_and_forecast_group,
    run_walkforward_backtest,
)

TARGET_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(TARGET_DIR, "data")
DATA_FILE = os.path.join(TARGET_DIR, "master_historis_pangan_cirebon.csv")
CLEAN_FILE = os.path.join(TARGET_DIR, "master_historis_pangan_cirebon_clean.csv")
QUARANTINE_FILE = os.path.join(DATA_DIR, "quarantine_rows.csv")
WEATHER_CACHE_FILE = os.path.join(DATA_DIR, "weather_history.csv")
SENTIMENT_LOG_FILE = os.path.join(DATA_DIR, "sentiment_daily_log.csv")
WALKFORWARD_FILE = os.path.join(DATA_DIR, "walkforward_backtest.csv")

# KOORDINAT CIREBON (Sumber) UNTUK CUACA
LAT = -6.759
LON = 108.479
OPEN_METEO_ARCHIVE_HOST = "archive-api.open-meteo.com"
OPEN_METEO_FORECAST_HOST = "api.open-meteo.com"
KEPOKMAS_HOST = "kepokmas.cirebonkab.go.id"

# Cache global untuk tanggal nonaktif MBG dari berita
MBG_INACTIVE_DATES = None

def fetch_mbg_news_events():
    url = "https://news.google.com/rss/search?q=makan+bergizi+gratis+cirebon+OR+MBG+cirebon&hl=id&gl=ID&ceid=ID:id"
    headers = {'User-Agent': 'Mozilla/5.0'}
    inactive_dates = set()
    pause_keywords = ["jeda", "berhenti", "tunda", "libur", "dana belum cair", "tutup"]
    
    try:
        r = requests.get(url, headers=headers, timeout=10)
        if r.status_code == 200:
            soup = BeautifulSoup(r.text, 'xml')
            items = soup.find_all('item')
            for item in items:
                title = item.title.text.lower()
                pub_dt = pd.to_datetime(item.pubDate.text)
                if any(kw in title for kw in pause_keywords):
                    for offset in range(10):  # Anggap jeda berlangsung 10 hari sejak berita dirilis
                        d = pub_dt + pd.Timedelta(days=offset)
                        inactive_dates.add(d.strftime("%Y-%m-%d"))
    except Exception as e:
        print("Gagal mendeteksi berita penundaan MBG:", e)
    return inactive_dates

# 1. KELAS KALENDER AKADEMIK & MBG (DENGAN SUMBER BERITA DITAMBAH PROXIES)
def get_mbg_status(date_obj):
    global MBG_INACTIVE_DATES
    # Hari Minggu tidak ada program MBG sekolah
    if date_obj.weekday() == 6:
        return 0
    
    date_str = date_obj.strftime("%Y-%m-%d")
    if MBG_INACTIVE_DATES is None:
        MBG_INACTIVE_DATES = fetch_mbg_news_events()
        
    if date_str in MBG_INACTIVE_DATES:
        return 0
        
    y, m, d = date_obj.year, date_obj.month, date_obj.day
    
    # Simulasi Libur Semester 2 Jawa Barat (22 Juni 2026 - 11 Juli 2026)
    if y == 2026 and m == 6 and d >= 22:
        return 0
    if y == 2026 and m == 7 and d <= 11:
        return 0
        
    # Libur Semester 1 (Desember akhir - Januari awal)
    if m == 12 and d >= 22:
        return 0
    if m == 1 and d <= 3:
        return 0
        
    # Asumsi program MBG resmi bergulir/aktif di Cirebon mulai 1 Maret 2026
    start_date = pd.Timestamp("2026-03-01")
    if date_obj < start_date:
        return 0
        
    return 1 # MBG Aktif

# 2. FETCH HISTORIS & PREDIKSI CUACA DARI OPEN-METEO (ARCHIVE CACHED + FORECAST TERPISAH)
def _request_open_meteo_daily(host: str, path: str, start_ts: pd.Timestamp, end_ts: pd.Timestamp, timeout: int = 15) -> pd.DataFrame:
    if start_ts > end_ts:
        return pd.DataFrame(columns=["Tanggal", "Curah_Hujan", "Suhu_Rata"])
    url = f"https://{host}{path}"
    params = {
        "latitude": LAT,
        "longitude": LON,
        "start_date": start_ts.strftime("%Y-%m-%d"),
        "end_date": end_ts.strftime("%Y-%m-%d"),
        "daily": "rain_sum,temperature_2m_mean",
        "timezone": "Asia/Jakarta",
    }
    for attempt in range(2):
        try:
            r = requests.get(url, params=params, timeout=timeout)
            if r.status_code == 200:
                data = r.json()
                daily = data.get("daily", {})
                if daily and "time" in daily:
                    return pd.DataFrame({
                        "Tanggal": pd.to_datetime(daily["time"]),
                        "Curah_Hujan": pd.to_numeric(daily.get("rain_sum"), errors="coerce"),
                        "Suhu_Rata": pd.to_numeric(daily.get("temperature_2m_mean"), errors="coerce"),
                    })
        except Exception as exc:
            if attempt == 1:
                print(f"Peringatan Open-Meteo ({host} {params['start_date']}..{params['end_date']}): {exc}", flush=True)
        time.sleep(0.5 * (attempt + 1))
    return pd.DataFrame(columns=["Tanggal", "Curah_Hujan", "Suhu_Rata"])


def _fetch_archive_chunked(start_ts: pd.Timestamp, end_ts: pd.Timestamp) -> pd.DataFrame:
    # Fast path: single archive request for the whole span (usually <2s for ~9 years of daily data)
    df_single = _request_open_meteo_daily(OPEN_METEO_ARCHIVE_HOST, "/v1/archive", start_ts, end_ts, timeout=18)
    if not df_single.empty:
        return df_single

    # Fallback: parallel 3-year chunks
    spans = []
    cur = start_ts
    while cur <= end_ts:
        chunk_end = min(end_ts, pd.Timestamp(year=cur.year + 2, month=12, day=31))
        spans.append((cur, chunk_end))
        cur = chunk_end + pd.Timedelta(days=1)

    parts = []
    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(_request_open_meteo_daily, OPEN_METEO_ARCHIVE_HOST, "/v1/archive", s, e, 15) for s, e in spans]
        for fut in as_completed(futs):
            df_part = fut.result()
            if not df_part.empty:
                parts.append(df_part)
    if not parts:
        return pd.DataFrame(columns=["Tanggal", "Curah_Hujan", "Suhu_Rata"])
    return pd.concat(parts, ignore_index=True)


def fetch_weather_data(start_date, end_date):
    start_ts = pd.Timestamp(start_date).normalize()
    end_ts = pd.Timestamp(end_date).normalize()
    today_ts = pd.Timestamp(datetime.date.today())
    # Archive API typically lags 2-5 days; split cleanly at today - 5 days
    archive_cutoff = today_ts - pd.Timedelta(days=5)

    os.makedirs(DATA_DIR, exist_ok=True)
    cached = pd.DataFrame(columns=["Tanggal", "Curah_Hujan", "Suhu_Rata"])
    if os.path.exists(WEATHER_CACHE_FILE):
        try:
            cached = pd.read_csv(WEATHER_CACHE_FILE)
            cached["Tanggal"] = pd.to_datetime(cached["Tanggal"])
            cached = cached.dropna(subset=["Tanggal", "Curah_Hujan", "Suhu_Rata"])
        except Exception:
            cached = pd.DataFrame(columns=["Tanggal", "Curah_Hujan", "Suhu_Rata"])

    frames = []
    if not cached.empty:
        frames.append(cached)

    # 1. Fetch missing archive spans (up to min(end_ts, archive_cutoff))
    archive_target_end = min(end_ts, archive_cutoff)
    if start_ts <= archive_target_end:
        if cached.empty:
            df_arch = _fetch_archive_chunked(start_ts, archive_target_end)
            if not df_arch.empty:
                frames.append(df_arch)
        else:
            cache_min = cached["Tanggal"].min()
            cache_max = cached["Tanggal"].max()
            if start_ts < cache_min:
                df_pre = _fetch_archive_chunked(start_ts, cache_min - pd.Timedelta(days=1))
                if not df_pre.empty:
                    frames.append(df_pre)
            if archive_target_end > cache_max:
                df_post = _fetch_archive_chunked(cache_max + pd.Timedelta(days=1), archive_target_end)
                if not df_post.empty:
                    frames.append(df_post)

    # Update persistent archive cache with real archive rows (<= archive_cutoff)
    if frames:
        merged_arch = pd.concat(frames, ignore_index=True)
        merged_arch = merged_arch.dropna(subset=["Tanggal", "Curah_Hujan", "Suhu_Rata"])
        merged_arch = merged_arch.sort_values("Tanggal").drop_duplicates(subset=["Tanggal"], keep="last")
        arch_only = merged_arch[merged_arch["Tanggal"] <= archive_cutoff]
        if not arch_only.empty:
            arch_only.to_csv(WEATHER_CACHE_FILE, index=False)

    # 2. Fetch recent + future window via forecast endpoint (capped to forecast max +15d)
    if end_ts > archive_cutoff:
        fc_start = max(start_ts, archive_cutoff + pd.Timedelta(days=1))
        fc_end = min(end_ts, today_ts + pd.Timedelta(days=15))
        if fc_start <= fc_end:
            df_fc = _request_open_meteo_daily(OPEN_METEO_FORECAST_HOST, "/v1/forecast", fc_start, fc_end, timeout=20)
            if not df_fc.empty:
                frames.append(df_fc)

    full_range = pd.DataFrame({"Tanggal": pd.date_range(start=start_ts, end=end_ts, freq="D")})
    if frames:
        df_w = pd.concat(frames, ignore_index=True)
        df_w = df_w.sort_values("Tanggal").drop_duplicates(subset=["Tanggal"], keep="last")
        df_out = full_range.merge(df_w, on="Tanggal", how="left")
        if df_out["Suhu_Rata"].notna().any():
            df_out["Curah_Hujan"] = df_out["Curah_Hujan"].interpolate(method="linear").ffill().bfill().fillna(0.0)
            df_out["Suhu_Rata"] = df_out["Suhu_Rata"].interpolate(method="linear").ffill().bfill().fillna(27.0)
            return df_out

    print("PERINGATAN: Gagal memuat cuaca Open-Meteo, memakai fallback darurat (0.0 mm / 27.0 C).")
    full_range["Curah_Hujan"] = 0.0
    full_range["Suhu_Rata"] = 27.0
    return full_range


# 3. ATURAN BATAS HARGA KOMODITAS (DELEGASI KE config/commodities.json)
_COMMODITY_CFG = load_commodity_config()


def get_price_ceiling(commodity):
    """Batas atas harga realistis per komoditas dari config/commodities.json."""
    return float(get_commodity_rule(commodity, _COMMODITY_CFG)["ceiling"])


def get_price_floor(commodity):
    """Batas bawah harga realistis per komoditas dari config/commodities.json."""
    return float(get_commodity_rule(commodity, _COMMODITY_CFG)["floor"])

def fetch_news_headlines_and_sentiment():
    url = "https://news.google.com/rss/search?q=harga+pangan+cirebon+OR+pasar+cirebon&hl=id&gl=ID&ceid=ID:id"
    neg_words = ["mahal", "melonjak", "langka", "naik", "meroket", "gagal panen", "kekeringan", "banjir", "rusak", "kurang"]
    pos_words = ["stabil", "turun", "murah", "melimpah", "panen raya", "subsidi", "normal", "aman", "cukup", "terkendali"]
    
    headlines = []
    sentiment_score = 0.0
    
    try:
        r = requests.get(url, headers={'User-Agent': 'Mozilla/5.0'}, timeout=10)
        if r.status_code == 200:
            soup = BeautifulSoup(r.text, 'xml')
            items = soup.find_all('item')
            for item in items[:15]:
                title = item.title.text
                pub_date = item.pubDate.text
                link = item.link.text
                
                item_score = 0.0
                title_lower = title.lower()
                for w in neg_words:
                    if w in title_lower:
                        item_score -= 0.2
                for w in pos_words:
                    if w in title_lower:
                        item_score += 0.2
                        
                headlines.append({
                    "title": title,
                    "pub_date": pub_date,
                    "link": link,
                    "score": item_score
                })
                sentiment_score += item_score
    except Exception as e:
        print("Gagal mengambil berita:", e)
        
    final_score = max(min(sentiment_score, 1.0), -1.0)
    return headlines, final_score

def fetch_news_sentiment():
    _, score = fetch_news_headlines_and_sentiment()
    return score


def update_and_load_sentiment_log(today_date: datetime.date, today_score: float) -> pd.DataFrame:
    """Persist daily sentiment score incrementally per date without back-stamping history."""
    os.makedirs(DATA_DIR, exist_ok=True)
    today_ts = pd.Timestamp(today_date).normalize()
    new_row = pd.DataFrame([{"Tanggal": today_ts, "Sentimen_Berita": round(float(today_score), 4)}])
    if os.path.exists(SENTIMENT_LOG_FILE):
        try:
            old = pd.read_csv(SENTIMENT_LOG_FILE)
            old["Tanggal"] = pd.to_datetime(old["Tanggal"])
            df_log = pd.concat([old, new_row], ignore_index=True)
        except Exception:
            df_log = new_row
    else:
        df_log = new_row
    df_log = df_log.sort_values("Tanggal").drop_duplicates(subset=["Tanggal"], keep="last").reset_index(drop=True)
    df_log.to_csv(SENTIMENT_LOG_FILE, index=False)
    return df_log

# 4. METODE PARSING DATA KEMENDAG / KEPOKMAS
def fetch_and_parse_pandas(pasar_id, year, month):
    url = f"http://{KEPOKMAS_HOST}/statistik-wilayah"
    params = {"pasar": pasar_id, "bulan": f"{int(month):02d}-{int(year)}"}
    headers = {
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36'
    }

    pasar_map = {
        3: "Pasar Sumber",
        16: "Pasar Pasalaran",
        17: "Pasar Jamblang",
        18: "Pasar Palimanan",
        19: "Pasar Cipeujeuh",
        20: "Pasar Babakan",
        21: "Pasar Ciledug"
    }
    pasar_name = pasar_map.get(pasar_id, f"Pasar {pasar_id}")

    for attempt in range(3):
        try:
            r = requests.get(url, params=params, headers=headers, timeout=15)
            if r.status_code != 200 or not r.text.strip():
                time.sleep(1.0 * (attempt + 1))
                continue

            soup = BeautifulSoup(r.text, 'html.parser')
            table = soup.find('table', class_='table-pasar')
            if not table:
                return []

            thead = table.find('thead')
            if not thead:
                return []
            thead_rows = thead.find_all('tr')
            if len(thead_rows) < 2:
                return []

            days = []
            for th in thead_rows[1].find_all('th'):
                text = th.text.strip()
                if text.isdigit():
                    days.append(int(text))
            if not days:
                return []

            tbody = table.find('tbody')
            if not tbody:
                return []

            records = []
            for row in tbody.find_all('tr'):
                cols = [td.text.strip() for td in row.find_all('td')]
                if len(cols) < 2:
                    continue

                commodity = " ".join(cols[1].split())
                if not commodity or is_non_food_commodity(commodity, _COMMODITY_CFG):
                    continue

                for idx, d in enumerate(days):
                    col_idx = 2 + idx
                    if col_idx < len(cols):
                        price_str = cols[col_idx].replace('Rp', '').replace('.', '').replace(',', '').strip()
                        if price_str and price_str != '0':
                            try:
                                price_val = float(price_str)
                                if price_val <= 0:
                                    continue
                                # Koreksi nominal < Rp 200 (kasus kurang tiga nol, misal 35 -> 35000)
                                if price_val < 200.0:
                                    price_val *= 1000.0

                                valid_dt = datetime.date(int(year), int(month), int(d))
                                records.append({
                                    "Tanggal": valid_dt.isoformat(),
                                    "Pasar": pasar_name,
                                    "Komoditas": commodity,
                                    "Harga": price_val
                                })
                            except ValueError:
                                pass
            return records
        except Exception as e:
            if attempt == 2:
                print(f"Error fetching pasar {pasar_name} ({month:02d}-{year}): {e}")
            time.sleep(1.0 * (attempt + 1))
    return []


def _get_scrape_months(today: datetime.date) -> list[tuple[int, int]]:
    months = [(today.year, today.month)]
    if today.day <= 5:
        prev_last = today.replace(day=1) - datetime.timedelta(days=1)
        months.append((prev_last.year, prev_last.month))
    return months


def main(
    skip_scrape: bool = False,
    etl_only: bool = False,
    forecast_only: bool = False,
    consolidate_master: bool = True,
    with_walkforward: bool = True,
):
    today = datetime.date.today()
    cfg = load_commodity_config()
    os.makedirs(DATA_DIR, exist_ok=True)

    if forecast_only:
        if not os.path.exists(CLEAN_FILE):
            print("File clean tidak ditemukan untuk --forecast-only! Jalankan ETL terlebih dahulu.", flush=True)
            return
        print(f"Mode --forecast-only aktif: memuat {CLEAN_FILE}...", flush=True)
        df_clean = pd.read_csv(CLEAN_FILE, low_memory=False)
        df_clean["Tanggal"] = pd.to_datetime(df_clean["Tanggal"])
        if "Is_Ramadan" not in df_clean.columns:
            df_clean = add_calendar_features(df_clean, date_col="Tanggal")
            df_clean.to_csv(CLEAN_FILE, index=False)
        precalculate_forecasts(df_clean, cfg=cfg, with_walkforward=with_walkforward)
        return

    all_new_records = []
    if not skip_scrape:
        target_months = _get_scrape_months(today)
        print(f"Memulai update harian untuk periode: {target_months}")
        pasar_ids = [3, 16, 17, 18, 19, 20, 21]
        tasks = [(pid, y, m) for (y, m) in target_months for pid in pasar_ids]

        with ThreadPoolExecutor(max_workers=4) as executor:
            futures = {executor.submit(fetch_and_parse_pandas, pid, y, m): (pid, y, m) for pid, y, m in tasks}
            for future in as_completed(futures):
                pid, y, m = futures[future]
                res = future.result()
                print(f"Pasar ID {pid} ({m:02d}-{y}): Berhasil menarik {len(res)} baris data.")
                all_new_records.extend(res)
    else:
        print("Mode --skip-scrape aktif: memakai data master lokal.")

    if os.path.exists(DATA_FILE):
        df_master_raw = pd.read_csv(DATA_FILE, low_memory=False)
        had_legacy_col = "Harga_Numerik" in df_master_raw.columns
        df_master = consolidate_raw_price_schema(df_master_raw)
    else:
        if not all_new_records:
            print("File master tidak ditemukan dan tidak ada data baru! Keluar.")
            return
        had_legacy_col = False
        df_master = pd.DataFrame(columns=["Pasar", "Tanggal", "Komoditas", "Harga"])

    if all_new_records:
        df_new = consolidate_raw_price_schema(pd.DataFrame(all_new_records))
        df_total = pd.concat([df_master, df_new], ignore_index=True)
    else:
        df_total = df_master

    df_total = (
        df_total.drop_duplicates(subset=["Tanggal", "Pasar", "Komoditas"], keep="last")
        .sort_values(["Pasar", "Komoditas", "Tanggal"])
        .reset_index(drop=True)
    )
    df_total = df_total[["Pasar", "Tanggal", "Komoditas", "Harga"]]

    if all_new_records or (consolidate_master and had_legacy_col):
        df_total.to_csv(DATA_FILE, index=False)
        print(f"File master tersimpan (skema tunggal Harga) ke {DATA_FILE}. Total baris: {len(df_total)}")

    # 3. Proses ETL data bersih: karantina, kanonisasi, deteksi outlier & audit trail
    print("Memulai pembersihan data, karantina anomali, dan pengayaan fitur eksternal...", flush=True)
    t0 = time.time()
    df_food, df_quarantined = filter_and_canonicalize(df_total, cfg)
    df_quarantined.to_csv(QUARANTINE_FILE, index=False)
    print(f"Data pangan valid: {len(df_food):,} baris | Dikarantina: {len(df_quarantined):,} baris -> {QUARANTINE_FILE} ({time.time()-t0:.1f}s)", flush=True)

    t1 = time.time()
    df_clean = clean_and_detect_outliers(df_food, cfg)
    print(f"Deteksi outlier & resampling selesai: {len(df_clean):,} baris ({time.time()-t1:.1f}s)", flush=True)

    min_date = df_clean["Tanggal"].min()
    max_date = df_clean["Tanggal"].max()

    # Ambil data cuaca riil (archive cached + forecast)
    t2 = time.time()
    print("Mengambil data cuaca Cirebon dari Open-Meteo (archive cached + forecast)...", flush=True)
    df_weather = fetch_weather_data(min_date, max_date)
    df_clean = df_clean.merge(df_weather, on="Tanggal", how="left")
    df_clean["Curah_Hujan"] = df_clean["Curah_Hujan"].fillna(0.0)
    df_clean["Suhu_Rata"] = df_clean["Suhu_Rata"].fillna(27.0)
    print(f"Cuaca terintegrasi ({time.time()-t2:.1f}s)", flush=True)

    # Catat sentimen berita harian secara inkremental (tanpa menempel mundur ke 2017)
    t3 = time.time()
    news_sent = fetch_news_sentiment()
    df_sent_log = update_and_load_sentiment_log(today, news_sent)
    df_clean = df_clean.merge(df_sent_log, on="Tanggal", how="left")
    df_clean["Sentimen_Berita"] = df_clean["Sentimen_Berita"].fillna(0.0)

    # Gabungkan fitur MBG secara vektorisasi per tanggal unik (jauh lebih cepat dari apply per baris)
    unique_dates = df_clean["Tanggal"].drop_duplicates()
    mbg_map = {dt: get_mbg_status(dt) for dt in unique_dates}
    df_clean["MBG_Aktif"] = df_clean["Tanggal"].map(mbg_map).astype(int)
    print(f"Sentimen & MBG terintegrasi ({time.time()-t3:.1f}s)", flush=True)

    t4 = time.time()
    df_clean = df_clean.sort_values(["Pasar", "Komoditas", "Tanggal"]).reset_index(drop=True)
    grp_price = df_clean.groupby(["Pasar", "Komoditas"])["Harga_Bersih"]
    df_clean["Lag_1"] = grp_price.shift(1)
    df_clean["Lag_2"] = grp_price.shift(2)
    df_clean["Lag_7"] = grp_price.shift(7)

    grp_lag1 = df_clean.groupby(["Pasar", "Komoditas"])["Lag_1"]
    df_clean["Rolling_Mean_7"] = grp_lag1.transform(lambda s: s.rolling(7, min_periods=1).mean())
    df_clean["Rolling_Std_7"] = grp_lag1.transform(lambda s: s.rolling(7, min_periods=1).std()).fillna(0.0)

    df_clean["Lag_1"] = df_clean["Lag_1"].fillna(df_clean["Harga_Bersih"])
    df_clean["Lag_2"] = df_clean["Lag_2"].fillna(df_clean["Harga_Bersih"])
    df_clean["Lag_7"] = df_clean["Lag_7"].fillna(df_clean["Harga_Bersih"])
    df_clean["Rolling_Mean_7"] = df_clean["Rolling_Mean_7"].fillna(df_clean["Harga_Bersih"])
    df_clean["Rolling_Std_7"] = df_clean["Rolling_Std_7"].fillna(0.0)

    # Fitur kalender terpusat: Hari_Dalam_Tahun, Hari_Dalam_Minggu, Jarak_Ke_Hari_Raya, Ramadan, H-14..H+7
    df_clean = add_calendar_features(df_clean, date_col="Tanggal")

    df_clean.to_csv(CLEAN_FILE, index=False)
    reason_counts = df_clean["Anomaly_Reason"].value_counts().to_dict()
    print(f"Pembersihan sukses ({time.time()-t4:.1f}s lag+save). File bersih: {CLEAN_FILE}. Total baris: {len(df_clean):,}", flush=True)
    print(f"Ringkasan Anomaly_Reason: {reason_counts}", flush=True)
    print(
        f"Validasi Cuaca: Curah_Hujan min={df_clean['Curah_Hujan'].min():.1f} max={df_clean['Curah_Hujan'].max():.1f} std={df_clean['Curah_Hujan'].std():.2f} "
        f"| Suhu_Rata min={df_clean['Suhu_Rata'].min():.1f} max={df_clean['Suhu_Rata'].max():.1f} std={df_clean['Suhu_Rata'].std():.2f}",
        flush=True,
    )

    if not etl_only:
        precalculate_forecasts(df_clean, cfg=cfg, with_walkforward=with_walkforward)
    else:
        print("Mode --etl-only aktif: melewati pelatihan ulang peramalan.", flush=True)



def precalculate_forecasts(df_clean, cfg=None, with_walkforward: bool = True):
    t_start = time.time()
    if cfg is None:
        cfg = load_commodity_config()

    print("Memulai pra-kalkulasi peramalan 14 hari (XGBoost Direct Differencing + Evaluasi Naive Baseline)...", flush=True)
    df_work = df_clean.copy()
    df_work["Tanggal"] = pd.to_datetime(df_work["Tanggal"])
    if "Is_Active" in df_work.columns:
        df_work = df_work[df_work["Is_Active"].astype(bool)].copy()
    df_work = df_work.dropna(subset=["Harga_Bersih"]).copy()

    # Bangun dataset 'Semua Pasar (Gabungan)' dengan recompute penuh Lag & Rolling (0 train-serve skew)
    df_gabungan = build_combined_market_df(df_work)
    df_all = pd.concat([df_work, df_gabungan], ignore_index=True)

    # Fitur eksogen masa depan 14 hari (cuaca forecast + MBG + kalender Ramadan/hari raya)
    max_date = df_work["Tanggal"].max()
    future_dates = pd.date_range(start=max_date + pd.Timedelta(days=1), periods=14, freq="D")
    df_w_fut = fetch_weather_data(future_dates.min(), future_dates.max())

    future_features = pd.DataFrame({"Tanggal": future_dates})
    future_features = future_features.merge(df_w_fut, on="Tanggal", how="left")
    future_features["Curah_Hujan"] = future_features["Curah_Hujan"].fillna(0.0)
    future_features["Suhu_Rata"] = future_features["Suhu_Rata"].fillna(27.0)
    future_features["MBG_Aktif"] = [get_mbg_status(dt) for dt in future_features["Tanggal"]]
    future_features = add_calendar_features(future_features, date_col="Tanggal")

    groups = list(df_all.groupby(["Pasar", "Komoditas"], sort=True))
    print(f"Total pasangan aktif (pasar fisik + gabungan): {len(groups)}", flush=True)

    all_f_rows = []
    all_m_rows = []
    all_val_dfs = []

    with ThreadPoolExecutor(max_workers=8) as exec_model:
        futures = {
            exec_model.submit(evaluate_and_forecast_group, pasar, komoditas, g, future_features, cfg, 14): (pasar, komoditas)
            for (pasar, komoditas), g in groups
        }
        for future in as_completed(futures):
            f_rows, m_row, val_df = future.result()
            all_f_rows.extend(f_rows)
            all_m_rows.append(m_row)
            if not val_df.empty:
                all_val_dfs.append(val_df)

    df_forecast_out = pd.DataFrame(all_f_rows).sort_values(["Pasar", "Komoditas", "Tanggal"]).reset_index(drop=True)
    df_metrics_out = pd.DataFrame(all_m_rows).sort_values(["Pasar", "Komoditas"]).reset_index(drop=True)
    df_val_out = (
        pd.concat(all_val_dfs, ignore_index=True).sort_values(["Pasar", "Komoditas", "Tanggal"]).reset_index(drop=True)
        if all_val_dfs
        else pd.DataFrame()
    )

    df_forecast_out.to_csv(os.path.join(TARGET_DIR, "forecast_14_hari.csv"), index=False)
    df_metrics_out.to_csv(os.path.join(TARGET_DIR, "validation_metrics.csv"), index=False)
    if not df_val_out.empty:
        df_val_out.to_csv(os.path.join(TARGET_DIR, "validation_detail.csv"), index=False)

    # Ringkasan evaluasi jujur (hanya pasangan dengan laporan riil pada window uji)
    ok_m = df_metrics_out[df_metrics_out["Eval_Status"] == "ok_reported"]
    print(
        f"Forecast selesai dalam {time.time() - t_start:.1f}s | "
        f"forecast rows={len(df_forecast_out):,} (NaN={int(df_forecast_out['Harga_Prediksi'].isna().sum())}) | "
        f"eval ok_reported={len(ok_m)}/{len(df_metrics_out)}",
        flush=True,
    )
    if not ok_m.empty:
        print(
            f"Benchmark Reported-Only ({len(ok_m)} pasangan) -> "
            f"XGBoost Mean MAPE={ok_m['MAPE_Validasi'].mean():.2f}% (MAE=Rp {ok_m['MAE_Validasi'].mean():.1f}) | "
            f"Naive Mean MAPE={ok_m['Naive_MAPE'].mean():.2f}% (MAE=Rp {ok_m['Naive_MAE'].mean():.1f})",
            flush=True,
        )

    if with_walkforward:
        t_wf = time.time()
        print("Menjalankan pre-computed Walk-Forward Backtest (Gabungan, 4 cutoff 2026)...", flush=True)
        df_wf = run_walkforward_backtest(df_gabungan, cfg=cfg, horizons=14, max_workers=8)
        if not df_wf.empty:
            os.makedirs(DATA_DIR, exist_ok=True)
            df_wf.to_csv(WALKFORWARD_FILE, index=False)
            wf_rep = df_wf[df_wf["Is_Reported"].astype(bool)]
            if not wf_rep.empty:
                xgb_ape = np.abs((wf_rep["Harga_Bersih"] - wf_rep["yhat"]) / wf_rep["Harga_Bersih"]).mean() * 100
                nv_ape = np.abs((wf_rep["Harga_Bersih"] - wf_rep["yhat_naive"]) / wf_rep["Harga_Bersih"]).mean() * 100
                xgb_mae = np.abs(wf_rep["Harga_Bersih"] - wf_rep["yhat"]).mean()
                nv_mae = np.abs(wf_rep["Harga_Bersih"] - wf_rep["yhat_naive"]).mean()
                print(
                    f"Walk-Forward tersimpan -> {WALKFORWARD_FILE} ({len(df_wf):,} baris, {time.time()-t_wf:.1f}s) | "
                    f"Reported XGB APE={xgb_ape:.2f}% (MAE Rp {xgb_mae:.1f}) vs Naive APE={nv_ape:.2f}% (MAE Rp {nv_mae:.1f})",
                    flush=True,
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Pipeline ETL & Peramalan Harian PasarCirebon")
    parser.add_argument("--skip-scrape", action="store_true", help="Lewati scraping Kepokmas, pakai CSV master lokal.")
    parser.add_argument("--etl-only", action="store_true", help="Jalankan ETL pembersihan & cuaca saja tanpa training XGBoost.")
    parser.add_argument("--forecast-only", action="store_true", help="Latih ulang model & evaluasi dari file clean yang ada.")
    parser.add_argument("--skip-walkforward", action="store_true", help="Lewati walk-forward backtest multi-cutoff.")
    args = parser.parse_args()
    main(
        skip_scrape=args.skip_scrape,
        etl_only=args.etl_only,
        forecast_only=args.forecast_only,
        with_walkforward=not args.skip_walkforward,
    )
