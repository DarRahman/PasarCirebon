import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path
import os
import subprocess
import sys
import requests
from nlq_sandbox import validate_and_eval

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DATA_FILE = BASE_DIR / "master_historis_pangan_cirebon.csv"
CLEAN_FILE = BASE_DIR / "master_historis_pangan_cirebon_clean.csv"
FORECAST_FILE = BASE_DIR / "forecast_14_hari.csv"
METRICS_FILE = BASE_DIR / "validation_metrics.csv"
VAL_DETAIL_FILE = BASE_DIR / "validation_detail.csv"
WALKFORWARD_FILE = DATA_DIR / "walkforward_backtest.csv"
QUARANTINE_FILE = DATA_DIR / "quarantine_rows.csv"

# Konfigurasi Halaman Streamlit
st.set_page_config(
    page_title="Pantau Pangan Cirebon",
    layout="wide"
)


def _file_mtime(path: Path) -> float:
    return path.stat().st_mtime if path.exists() else 0.0


# Load data bersih kaya fitur dengan deteksi staleness otomatis terhadap master CSV
@st.cache_data
def load_clean_data(clean_path: Path, clean_mtime: float, raw_mtime: float):
    is_missing = (not clean_path.exists()) or (clean_path.stat().st_size == 0)
    is_stale = raw_mtime > 0 and clean_mtime < raw_mtime
    if is_missing or is_stale:
        cmd = [sys.executable, str(BASE_DIR / "update_harian.py"), "--skip-scrape"]
        if FORECAST_FILE.exists() and METRICS_FILE.exists() and not is_stale:
            cmd.append("--etl-only")
        subprocess.run(cmd, check=True)

    df_c = pd.read_csv(clean_path, low_memory=False)
    df_c["Tanggal"] = pd.to_datetime(df_c["Tanggal"])
    df_c["Is_Imputed"] = df_c["Is_Imputed"].astype(bool)
    if "Is_Reported" in df_c.columns:
        df_c["Is_Reported"] = df_c["Is_Reported"].astype(bool)
    else:
        df_c["Is_Reported"] = True
    if "Is_Active" in df_c.columns:
        df_c["Is_Active"] = df_c["Is_Active"].astype(bool)
    else:
        df_c["Is_Active"] = True
    if "Unit" not in df_c.columns:
        df_c["Unit"] = "per_kg"
    if "Anomaly_Reason" not in df_c.columns:
        df_c["Anomaly_Reason"] = np.where(df_c["Is_Imputed"], "outlier", "none")
    return df_c


# Membaca tanggal data mentah asli yang dilaporkan untuk menyaring visualisasi ffill
@st.cache_data
def load_raw_dataset(raw_path: Path, mtime: float):
    df_r = pd.read_csv(raw_path, low_memory=False)
    df_r["Tanggal"] = pd.to_datetime(df_r["Tanggal"])
    if "Harga" not in df_r.columns and "Harga_Numerik" in df_r.columns:
        df_r["Harga"] = df_r["Harga_Numerik"]
    return df_r[["Tanggal", "Pasar", "Komoditas", "Harga"]].dropna()


@st.cache_data
def load_precomputed_artifacts(f_mtime: float, m_mtime: float, v_mtime: float, wf_mtime: float):
    f_df = pd.read_csv(FORECAST_FILE) if FORECAST_FILE.exists() else pd.DataFrame()
    if not f_df.empty and "Tanggal" in f_df.columns:
        f_df["Tanggal"] = pd.to_datetime(f_df["Tanggal"])

    m_df = pd.read_csv(METRICS_FILE) if METRICS_FILE.exists() else pd.DataFrame()

    v_df = pd.read_csv(VAL_DETAIL_FILE) if VAL_DETAIL_FILE.exists() else pd.DataFrame()
    if not v_df.empty and "Tanggal" in v_df.columns:
        v_df["Tanggal"] = pd.to_datetime(v_df["Tanggal"])
        if "Is_Reported" in v_df.columns:
            v_df["Is_Reported"] = v_df["Is_Reported"].astype(bool)

    wf_df = pd.read_csv(WALKFORWARD_FILE) if WALKFORWARD_FILE.exists() else pd.DataFrame()
    if not wf_df.empty and "Tanggal" in wf_df.columns:
        wf_df["Tanggal"] = pd.to_datetime(wf_df["Tanggal"])
        if "Is_Reported" in wf_df.columns:
            wf_df["Is_Reported"] = wf_df["Is_Reported"].astype(bool)

    return f_df, m_df, v_df, wf_df


@st.cache_data(ttl=1800)
def get_cached_news_headlines():
    try:
        from update_harian import fetch_news_headlines_and_sentiment
        return fetch_news_headlines_and_sentiment()
    except Exception:
        return [], 0.0


try:
    df = load_clean_data(CLEAN_FILE, _file_mtime(CLEAN_FILE), _file_mtime(DATA_FILE))
    df_raw_actual = load_raw_dataset(DATA_FILE, _file_mtime(DATA_FILE))
    df_forecast_all, df_metrics_all, df_val_detail_all, df_walkforward_all = load_precomputed_artifacts(
        _file_mtime(FORECAST_FILE),
        _file_mtime(METRICS_FILE),
        _file_mtime(VAL_DETAIL_FILE),
        _file_mtime(WALKFORWARD_FILE),
    )
except Exception as e:
    st.error(f"Gagal memuat data: {e}")
    st.stop()


def get_forecast_precalculated(commodity: str, market: str, _df=None):
    """Ambil hasil peramalan 14 hari & metrik validasi pre-calculated (sinkron Halaman 3 & NLQ)."""
    f_sub = pd.DataFrame(columns=["Tanggal", "Harga_Prediksi"])
    v_sub = pd.DataFrame()
    m_info: dict = {}

    if not df_forecast_all.empty:
        f_sub = (
            df_forecast_all[
                (df_forecast_all["Komoditas"] == commodity) & (df_forecast_all["Pasar"] == market)
            ][["Tanggal", "Harga_Prediksi"]]
            .sort_values("Tanggal")
            .reset_index(drop=True)
        )

    if not df_metrics_all.empty:
        m_match = df_metrics_all[
            (df_metrics_all["Komoditas"] == commodity) & (df_metrics_all["Pasar"] == market)
        ]
        if not m_match.empty:
            m_info = m_match.iloc[0].to_dict()

    if not df_val_detail_all.empty:
        v_sub = (
            df_val_detail_all[
                (df_val_detail_all["Komoditas"] == commodity) & (df_val_detail_all["Pasar"] == market)
            ]
            .sort_values("Tanggal")
            .reset_index(drop=True)
        )

    mape = m_info.get("MAPE_Validasi", np.nan)
    mae = m_info.get("MAE_Validasi", np.nan)
    return f_sub, mape, mae, v_sub, m_info


def format_tanggal_indonesia(tanggal):
    bulan = {
        1: "Januari", 2: "Februari", 3: "Maret", 4: "April",
        5: "Mei", 6: "Juni", 7: "Juli", 8: "Agustus",
        9: "September", 10: "Oktober", 11: "November", 12: "Desember"
    }
    return f"{tanggal.day} {bulan[tanggal.month]} {tanggal.year}"


tanggal_awal = df["Tanggal"].min()
tanggal_terakhir = df["Tanggal"].max()
status_data_text = f"Status Data: Data harga pasar telah diperbarui hingga {format_tanggal_indonesia(tanggal_terakhir)}."

# Navigasi Halaman
st.sidebar.title("Navigasi Analisis")
page = st.sidebar.radio(
    "Pilih Halaman:",
    [
        "Dashboard Tren Harga",
        "Deteksi Anomali Harga",
        "Peramalan Harga (Forecasting)",
        "Disparitas & Korelasi Pasar",
        "Kualitas Data",
        "Tanya Jawab AI (NLQ)"
    ]
)

active_comm_count = int(df[df["Is_Active"]]["Komoditas"].nunique()) if "Is_Active" in df.columns else int(df["Komoditas"].nunique())

st.sidebar.markdown("---")
st.sidebar.markdown("**Data Pangan Kabupaten Cirebon**")
st.sidebar.markdown(f"Rentang Data: {tanggal_awal.year} - {format_tanggal_indonesia(tanggal_terakhir)}")
st.sidebar.markdown(f"Komoditas aktif: {active_comm_count} / {df['Komoditas'].nunique()} total")
st.sidebar.markdown(f"Jumlah baris bersih: {len(df):,}")
st.sidebar.markdown(f"Total Koreksi/Imputasi: {int(df['Is_Imputed'].sum()):,}")

st.sidebar.markdown("---")
st.sidebar.markdown("### Pembuat & Kontributor")
st.sidebar.markdown("**Oleh Badar Rahman**")
st.sidebar.markdown("[GitHub: DarRahman](https://github.com/DarRahman)")

st.sidebar.markdown("### Sumber Data Utama")
st.sidebar.markdown("- **[Kemendag Kepokmas Cirebon](http://kepokmas.cirebonkab.go.id)**: Data Harga Harian")
st.sidebar.markdown("- **[Open-Meteo API](https://open-meteo.com)**: Suhu & Curah Hujan (Archive + Forecast)")
st.sidebar.markdown("- **[Google News RSS](https://news.google.com)**: Sentimen & Kebijakan MBG")

# ==========================================
# HALAMAN 1: DASHBOARD TREN HARGA
# ==========================================
if page == "Dashboard Tren Harga":
    st.title("Dashboard Tren Harga Pangan Pokok")
    st.info(status_data_text)
    st.write("Visualisasi tren perkembangan harga pangan di berbagai pasar Kabupaten Cirebon.")

    col1, col2 = st.columns(2)
    with col1:
        selected_commodity = st.selectbox("Pilih Komoditas:", df["Komoditas"].unique())
    with col2:
        market_options = list(df["Pasar"].unique()) + ["Semua Pasar (Gabungan)"]
        selected_markets = st.multiselect(
            "Pilih Pasar:",
            market_options,
            default=list(df["Pasar"].unique())
        )

    if selected_markets:
        real_markets = [m for m in selected_markets if m != "Semua Pasar (Gabungan)"]
        has_gabungan = "Semua Pasar (Gabungan)" in selected_markets
        
        dfs_to_concat = []
        actual_subsets = []
        
        if real_markets:
            df_real = df[
                (df["Komoditas"] == selected_commodity) & 
                (df["Pasar"].isin(real_markets))
            ].copy()
            dfs_to_concat.append(df_real)
            
            actual_subsets.append(df_raw_actual[
                (df_raw_actual["Komoditas"] == selected_commodity) & 
                (df_raw_actual["Pasar"].isin(real_markets))
            ])
            
        if has_gabungan:
            df_all_comm = df[df["Komoditas"] == selected_commodity].copy()
            df_gabungan = df_all_comm.groupby("Tanggal").agg({
                "Harga_Bersih": "mean",
                "Curah_Hujan": "mean",
                "Suhu_Rata": "mean",
                "MBG_Aktif": "max",
                "Sentimen_Berita": "mean",
                "Is_Imputed": "max"
            }).reset_index()
            df_gabungan["Pasar"] = "Semua Pasar (Gabungan)"
            df_gabungan["Komoditas"] = selected_commodity
            dfs_to_concat.append(df_gabungan)
            
            df_raw_all = df_raw_actual[df_raw_actual["Komoditas"] == selected_commodity].copy()
            dates_with_reports = df_raw_all[["Tanggal", "Komoditas"]].drop_duplicates().copy()
            dates_with_reports["Pasar"] = "Semua Pasar (Gabungan)"
            actual_subsets.append(dates_with_reports)
            
        filtered_df = pd.concat(dfs_to_concat, ignore_index=True) if dfs_to_concat else pd.DataFrame()
        actual_subset = pd.concat(actual_subsets, ignore_index=True) if actual_subsets else pd.DataFrame()
        
        if not filtered_df.empty and not actual_subset.empty:
            filtered_visual_df = filtered_df.merge(
                actual_subset[["Tanggal", "Pasar", "Komoditas"]],
                on=["Tanggal", "Pasar", "Komoditas"],
                how="inner"
            )
        else:
            filtered_visual_df = filtered_df.copy()
            
        if filtered_visual_df.empty:
            filtered_visual_df = filtered_df.copy()

        # Buat Line Chart dengan Plotly untuk visualisasi tren harga historis dinamis yang dilaporkan asli
        fig = px.line(
            filtered_visual_df,
            x="Tanggal",
            y="Harga_Bersih",
            color="Pasar",
            title=f"Tren Harga {selected_commodity} (Data Bersih Aktual)",
            labels={"Harga_Bersih": "Harga (Rp)", "Tanggal": "Tanggal"},
            template="plotly_white",
            markers=True
        )
        
        # Optimasi UI Plotly (Legend Click behavior)
        fig.update_layout(
            legend=dict(
                title="Pasar (Klik legenda untuk filter)",
                orientation="h",
                yanchor="bottom",
                y=-0.3,
                xanchor="center",
                x=0.5
            ),
            legend_itemclick="toggle", # Klik legenda menyembunyikan/menampilkan garis pasar
            legend_itemdoubleclick="toggleothers" # Klik ganda menyembunyikan pasar lain
        )
        
        st.plotly_chart(fig, use_container_width=True)

        # Analisis Insight Otomatis (Tahap 4)
        st.subheader("Analisis Tren dan Ringkasan Informasi")
        
        # Ekstrak metrik untuk analisis insight
        latest_date = filtered_df["Tanggal"].max()
        df_latest = filtered_df[filtered_df["Tanggal"] == latest_date]
        df_latest_real = df_latest[df_latest["Pasar"] != "Semua Pasar (Gabungan)"]
        
        if len(df_latest_real) > 0:
            highest_row = df_latest_real.loc[df_latest_real["Harga_Bersih"].idxmax()]
            lowest_row = df_latest_real.loc[df_latest_real["Harga_Bersih"].idxmin()]
            disparitas = highest_row["Harga_Bersih"] - lowest_row["Harga_Bersih"]
            
            # Hitung perubahan tren 7 hari terakhir
            tgl_7_hari_lalu = latest_date - pd.Timedelta(days=7)
            df_past = filtered_df[filtered_df["Tanggal"] == tgl_7_hari_lalu]
            
            perubahan_teks = []
            for m in selected_markets:
                m_latest = df_latest[df_latest["Pasar"] == m]
                m_past = df_past[df_past["Pasar"] == m]
                if not m_latest.empty and not m_past.empty and pd.notna(m_latest["Harga_Bersih"].iloc[0]) and pd.notna(m_past["Harga_Bersih"].iloc[0]):
                    p_diff = int(m_latest["Harga_Bersih"].iloc[0] - m_past["Harga_Bersih"].iloc[0])
                    if p_diff > 0:
                        perubahan_teks.append(f"kenaikan sebesar Rp {p_diff:,} di {m}")
                    elif p_diff < 0:
                        perubahan_teks.append(f"penurunan sebesar Rp {abs(p_diff):,} di {m}")
            
            tren_desc = "Harga cenderung stabil tanpa ada fluktuasi signifikan dalam tujuh hari terakhir."
            if perubahan_teks:
                tren_desc = f"Dalam tujuh hari terakhir, tercatat perubahan harga berupa " + ", ".join(perubahan_teks) + "."
            
            st.info(
                f"Berdasarkan data tanggal {latest_date.strftime('%Y-%m-%d')}, komoditas {selected_commodity} memiliki harga tertinggi di {highest_row['Pasar']} "
                f"(Rp {int(highest_row['Harga_Bersih']):,}) dan harga terendah di {lowest_row['Pasar']} (Rp {int(lowest_row['Harga_Bersih']):,}), "
                f"dengan selisih disparitas antar pasar fisik sebesar Rp {int(disparitas):,}. {tren_desc}"
            )
        else:
            st.write("Data tidak mencukupi untuk menyusun analisis informasi otomatis.")

        # Ringkasan Statistik
        st.subheader("Statistik Ringkas (Data Bersih)")
        summary_data = []
        for m in selected_markets:
            m_df = filtered_df[filtered_df["Pasar"] == m]
            if not m_df.empty:
                m_df_clean = m_df.dropna(subset=["Harga_Bersih"])
                if not m_df_clean.empty:
                    latest_row = m_df_clean.iloc[-1]
                    summary_data.append({
                        "Pasar": m,
                        "Harga Terakhir": f"Rp {int(latest_row['Harga_Bersih']):,}",
                        "Harga Minimum": f"Rp {int(m_df_clean['Harga_Bersih'].min()):,}",
                        "Harga Maksimum": f"Rp {int(m_df_clean['Harga_Bersih'].max()):,}",
                        "Rata-rata Harga": f"Rp {int(m_df_clean['Harga_Bersih'].mean()):,}"
                    })
        st.table(pd.DataFrame(summary_data))
    else:
        st.warning("Silakan pilih minimal satu pasar untuk menampilkan grafik.")

# ==========================================
# HALAMAN 2: DETEKSI ANOMALI HARGA (AUDIT TRAIL VIEW)
# ==========================================
elif page == "Deteksi Anomali Harga":
    st.title("Deteksi Anomali Lonjakan Harga")
    st.info(status_data_text)
    st.write("Mengidentifikasi data input yang salah (typo/anomali) dan melacak nilai asli vs nilai bersih hasil imputasi.")

    col1, col2 = st.columns(2)
    with col1:
        selected_commodity = st.selectbox("Pilih Komoditas:", df["Komoditas"].unique())
    with col2:
        selected_market = st.selectbox("Pilih Pasar:", df["Pasar"].unique())

    # Filter data spesifik
    sub_df = df[(df["Komoditas"] == selected_commodity) & (df["Pasar"] == selected_market)].copy()
    sub_df = sub_df.sort_values("Tanggal").reset_index(drop=True)

    if len(sub_df) > 10:
        imputed_points = sub_df[sub_df["Is_Imputed"] == True]
        total_anomali = len(imputed_points)
        
        # Cari koreksi terbesar (selisih absolut Harga_Original - Harga_Bersih)
        if total_anomali > 0:
            diff_series = np.abs(sub_df["Harga_Original"] - sub_df["Harga_Bersih"])
            max_diff_idx = diff_series.idxmax()
            max_diff_row = sub_df.loc[max_diff_idx]
            tgl_koreksi_terbesar = max_diff_row["Tanggal"].strftime("%Y-%m-%d")
            nilai_koreksi_terbesar = int(diff_series.max())
            
            # Summary Metric Banner
            st.info(
                f"Ditemukan {total_anomali} anomali pada komoditas ini, "
                f"dengan koreksi terbesar pada tanggal {tgl_koreksi_terbesar} (Selisih: Rp {nilai_koreksi_terbesar:,})."
            )
        else:
            st.success("Tidak ada anomali input atau pembersihan harga terdeteksi pada komoditas ini.")

        # Plot Perbandingan Audit Trail
        fig = go.Figure()
        
        # Harga Original
        fig.add_trace(go.Scatter(
            x=sub_df["Tanggal"],
            y=sub_df["Harga_Original"],
            mode='lines',
            name='Harga Original (Asli Web)',
            line=dict(color='red', width=1, dash='dot')
        ))

        # Harga Bersih (Imputasi)
        fig.add_trace(go.Scatter(
            x=sub_df["Tanggal"],
            y=sub_df["Harga_Bersih"],
            mode='lines',
            name='Harga Bersih (Hasil Imputasi)',
            line=dict(color='blue', width=2)
        ))

        # Titik Anomali yang Diperbaiki
        if total_anomali > 0:
            fig.add_trace(go.Scatter(
                x=imputed_points["Tanggal"],
                y=imputed_points["Harga_Original"],
                mode='markers',
                name='Outlier Terdeteksi & Dikoreksi',
                marker=dict(color='red', size=8, symbol='x')
            ))

        fig.update_layout(
            title=f"Audit Trail Data: Harga Original vs Harga Bersih untuk {selected_commodity} di {selected_market}",
            xaxis_title="Tanggal",
            yaxis_title="Harga (Rp)",
            yaxis=dict(rangemode="tozero"),
            template="plotly_white"
        )
        st.plotly_chart(fig, use_container_width=True)

        st.subheader("Daftar Riwayat Perbaikan Data (Audit Trail)")
        if total_anomali > 0:
            imputed_view = imputed_points[["Tanggal", "Harga_Original", "Harga_Bersih"]]
            st.dataframe(imputed_view.tail(20))
        else:
            st.write("Tidak ada riwayat perbaikan data.")
    else:
        st.warning("Data tidak mencukupi untuk melakukan analisis runtun waktu.")

# ==========================================
# HALAMAN 3: PERAMALAN HARGA (FORECASTING)
# ==========================================
elif page == "Peramalan Harga (Forecasting)":
    st.title("Peramalan Harga Pangan Cirebon (XGBoost Direct Differencing 14 Hari)")
    st.info(status_data_text)
    st.write(
        "Prediksi pergerakan harga pangan 14 hari ke depan berbasis hasil *pre-computed* dari pipeline "
        "**XGBoost Direct Differencing (L1)** dengan fitur cuaca Open-Meteo, kalender Ramadan & Hari Raya, "
        "kebijakan MBG, serta evaluasi transparan terhadap *Naive Persistence Baseline*."
    )

    if not df_forecast_all.empty:
        comm_options = sorted(df_forecast_all["Komoditas"].unique().tolist())
    else:
        comm_options = sorted(df[df["Is_Active"]]["Komoditas"].unique().tolist())

    col1, col2 = st.columns(2)
    with col1:
        selected_commodity = st.selectbox("Pilih Komoditas Aktif:", comm_options)
    with col2:
        if not df_forecast_all.empty:
            avail_markets = sorted(
                df_forecast_all[df_forecast_all["Komoditas"] == selected_commodity]["Pasar"].unique().tolist()
            )
            if "Semua Pasar (Gabungan)" in avail_markets:
                avail_markets = ["Semua Pasar (Gabungan)"] + [m for m in avail_markets if m != "Semua Pasar (Gabungan)"]
            market_options = avail_markets
        else:
            market_options = ["Semua Pasar (Gabungan)"] + sorted(df["Pasar"].unique().tolist())
        selected_market = st.selectbox("Pilih Pasar:", market_options)

    # Filter data historis spesifik komoditas dan pasar
    if selected_market == "Semua Pasar (Gabungan)":
        sub_df = df[df["Komoditas"] == selected_commodity].groupby("Tanggal", as_index=False).agg({
            "Harga_Bersih": "mean",
            "Curah_Hujan": "mean",
            "Suhu_Rata": "mean",
            "MBG_Aktif": "max",
            "Sentimen_Berita": "mean",
            "Is_Imputed": "max",
            "Unit": "first",
        })
        sub_df["Pasar"] = "Semua Pasar (Gabungan)"
        sub_df["Komoditas"] = selected_commodity
    else:
        sub_df = df[(df["Komoditas"] == selected_commodity) & (df["Pasar"] == selected_market)].copy()

    sub_df = sub_df.sort_values("Tanggal").drop_duplicates(subset=["Tanggal"]).reset_index(drop=True)
    unit_label = str(sub_df["Unit"].iloc[-1]) if (not sub_df.empty and "Unit" in sub_df.columns) else "per_kg"

    future_pred, best_mape, best_mae, val_df, m_info = get_forecast_precalculated(selected_commodity, selected_market, df)

    if not future_pred.empty and not sub_df.empty:
        # Plot Grafik Prediksi Utama
        fig = go.Figure()

        # Historis 6 bulan terakhir
        recent_df = sub_df.loc[sub_df["Tanggal"] >= sub_df["Tanggal"].max() - pd.Timedelta(days=180)]
        fig.add_trace(go.Scatter(
            x=recent_df["Tanggal"],
            y=recent_df["Harga_Bersih"],
            mode='lines',
            name='Harga Historis Bersih (180 Hari Terakhir)',
            line=dict(color='#00BFFF', width=2)
        ))

        # Prediksi masa depan (pre-computed)
        fig.add_trace(go.Scatter(
            x=future_pred["Tanggal"],
            y=future_pred["Harga_Prediksi"],
            mode='lines+markers',
            name='Prediksi 14 Hari (XGBoost Direct Diff)',
            line=dict(color='green', dash='dash')
        ))

        fig.update_layout(
            title=f"Peramalan Harga {selected_commodity} ({unit_label}) di {selected_market} - 14 Hari",
            xaxis_title="Tanggal",
            yaxis_title=f"Harga (Rp / {unit_label})",
            yaxis=dict(rangemode="tozero"),
            template="plotly_white"
        )
        st.plotly_chart(fig, use_container_width=True)

        # Tabel prediksi masa depan
        step_lbl = "Rp 100" if (unit_label in {"per_butir", "per_bungkus"} or sub_df["Harga_Bersih"].median() < 5000) else "Rp 500"
        st.subheader(f"Tabel Prediksi Harga 14 Hari (Kelipatan {step_lbl} Terdekat)")
        pred_display = future_pred.copy()
        pred_display["Tanggal"] = pred_display["Tanggal"].dt.strftime("%Y-%m-%d")
        pred_display["Harga_Prediksi"] = pred_display["Harga_Prediksi"].apply(lambda x: f"Rp {int(round(x)):,}")
        st.dataframe(pred_display.set_index("Tanggal"), use_container_width=True)

        # EXPANDER 1: DETAIL AKURASI VALIDASI VS NAIVE BASELINE
        st.markdown("---")
        with st.expander("Detail Akurasi Validasi (Holdout 14 Hari - Laporan Pasar Riil vs Naive Baseline)", expanded=True):
            eval_status = str(m_info.get("Eval_Status", "unknown"))
            reported_cnt = int(m_info.get("Reported_Count", 0)) if pd.notna(m_info.get("Reported_Count", np.nan)) else 0

            if eval_status == "ok_reported" and pd.notna(best_mape):
                naive_mape = float(m_info.get("Naive_MAPE", np.nan))
                naive_mae = float(m_info.get("Naive_MAE", np.nan))
                smape_val = float(m_info.get("sMAPE_Validasi", np.nan))
                skill_mae = float(m_info.get("Skill_Score_MAE", np.nan))

                st.write(
                    f"Metrik dihitung khusus pada **{reported_cnt} hari laporan pasar riil** (non-`ffill`) "
                    f"selama jendela uji 14 hari terakhir dan dibandingkan terhadap **Naive Persistence Baseline**."
                )
                c_acc1, c_acc2, c_acc3, c_acc4 = st.columns(4)
                c_acc1.metric(
                    "XGBoost MAPE (Riil)",
                    f"{best_mape:.2f}%",
                    delta=f"{(best_mape - naive_mape):+.2f}% vs Naive" if pd.notna(naive_mape) else None,
                    delta_color="inverse",
                )
                c_acc2.metric(
                    "XGBoost MAE (Riil)",
                    f"Rp {int(round(best_mae)):,}",
                    delta=f"Rp {int(round(best_mae - naive_mae)):+,} vs Naive" if pd.notna(naive_mae) else None,
                    delta_color="inverse",
                )
                c_acc3.metric(
                    "Naive Baseline (MAPE / MAE)",
                    f"{naive_mape:.2f}%" if pd.notna(naive_mape) else "N/A",
                    delta=f"MAE Rp {int(round(naive_mae)):,}" if pd.notna(naive_mae) else None,
                    delta_color="off",
                )
                c_acc4.metric(
                    "sMAPE / Skill Score",
                    f"{smape_val:.2f}%" if pd.notna(smape_val) else "N/A",
                    delta=f"Skill MAE: {skill_mae:+.2f}" if pd.notna(skill_mae) else None,
                    delta_color="off",
                )
            elif eval_status == "no_reported_test_days":
                st.info(
                    "Tidak ada laporan survei pasar fisik (non-`ffill`) pada 14 hari terakhir untuk pasangan ini. "
                    "Metrik sengaja ditampilkan sebagai **N/A** agar tidak menciptakan ilusi akurasi `MAPE = 0%`."
                )
            else:
                st.info("Data historis belum mencukupi untuk validasi holdout 14 hari (`insufficient_data`).")

            if not val_df.empty:
                fig_eval = go.Figure()
                fig_eval.add_trace(go.Scatter(
                    x=val_df["Tanggal"],
                    y=val_df["Harga_Bersih"],
                    mode='lines+markers',
                    name='Harga Aktual Bersih',
                    line=dict(color='#00BFFF', width=3)
                ))
                if "Is_Reported" in val_df.columns:
                    rep_pts = val_df[val_df["Is_Reported"]]
                    if not rep_pts.empty:
                        fig_eval.add_trace(go.Scatter(
                            x=rep_pts["Tanggal"],
                            y=rep_pts["Harga_Bersih"],
                            mode='markers',
                            name='Titik Laporan Riil (Dievaluasi)',
                            marker=dict(color='#0055aa', size=9, symbol='circle')
                        ))
                fig_eval.add_trace(go.Scatter(
                    x=val_df["Tanggal"],
                    y=val_df["yhat"],
                    mode='lines+markers',
                    name='XGBoost Direct Diff',
                    line=dict(dash='dash', color='green')
                ))
                if "yhat_naive" in val_df.columns:
                    fig_eval.add_trace(go.Scatter(
                        x=val_df["Tanggal"],
                        y=val_df["yhat_naive"],
                        mode='lines',
                        name='Naive Persistence Baseline',
                        line=dict(dash='dot', color='gray')
                    ))
                fig_eval.update_layout(
                    title="Komparasi Aktual vs XGBoost Direct Differencing vs Naive Baseline (14 Hari Uji)",
                    xaxis_title="Tanggal",
                    yaxis_title=f"Harga (Rp / {unit_label})",
                    yaxis=dict(rangemode="tozero"),
                    template="plotly_white"
                )
                st.plotly_chart(fig_eval, use_container_width=True)

        # EXPANDER 2: FAKTOR EKSTERNAL REAL-TIME CIREBON (CACHED, TANPA importlib.reload)
        with st.expander("Faktor Eksternal Real-Time Cirebon (Cuaca Open-Meteo, Kalender & Berita)"):
            st.write("Faktor lingkungan, kalender, dan kebijakan lokal terkini yang dibaca pipeline:")
            col_f1, col_f2, col_f3, col_f4 = st.columns(4)

            cur_rain = float(sub_df["Curah_Hujan"].iloc[-1]) if "Curah_Hujan" in sub_df.columns else 0.0
            cur_temp = float(sub_df["Suhu_Rata"].iloc[-1]) if "Suhu_Rata" in sub_df.columns else 27.0
            cur_mbg = "Aktif (Hari Sekolah)" if ("MBG_Aktif" in sub_df.columns and sub_df["MBG_Aktif"].iloc[-1] == 1) else "Nonaktif (Libur)"
            headlines, live_sent = get_cached_news_headlines()

            col_f1.metric("Curah Hujan Terakhir", f"{cur_rain:.1f} mm")
            col_f2.metric("Suhu Rata-Rata Cirebon", f"{cur_temp:.1f} °C")
            col_f3.metric("Status Makan Gratis (MBG)", cur_mbg)

            news_label = "Netral"
            if live_sent < -0.1:
                news_label = "Negatif (Isu Mahal/Langka)"
            elif live_sent > 0.1:
                news_label = "Positif (Pasokan Aman)"
            col_f4.metric("Sentimen Berita Hari Ini", news_label, delta=f"Skor: {live_sent:+.2f}", delta_color="off")

            if headlines:
                st.write("---")
                st.write("**Berita Pangan Cirebon Terkini (Google News RSS, cache 30 menit):**")
                for hl in headlines[:5]:
                    score_indicator = "Negatif" if hl["score"] < 0 else "Positif" if hl["score"] > 0 else "Netral"
                    st.markdown(f"- **[{hl['title']}]({hl['link']})**")
                    st.markdown(f"  *Sentimen: {score_indicator} ({hl['score']:.1f}) | Rilis: {hl['pub_date']}*")

        # EXPANDER 3: EVALUASI WALK-FORWARD BACKTEST 2026 (PRE-COMPUTED)
        st.markdown("---")
        with st.expander("Evaluasi Walk-Forward Backtest 2026 (Multi-Cutoff Pre-computed)"):
            st.write(
                "Evaluasi *rolling-origin* 14 hari pada 4 titik potong (*cutoff*) independen sepanjang 2026 "
                "untuk **Semua Pasar (Gabungan)**, dihitung secara offline agar bebas beban komputasi browser."
            )
            if not df_walkforward_all.empty:
                wf_sub = df_walkforward_all[df_walkforward_all["Komoditas"] == selected_commodity].copy()
                wf_rep = wf_sub[wf_sub["Is_Reported"]] if ("Is_Reported" in wf_sub.columns) else wf_sub
                if not wf_rep.empty:
                    wf_rep = wf_rep.copy()
                    wf_rep["XGB_APE_%"] = np.abs((wf_rep["Harga_Bersih"] - wf_rep["yhat"]) / wf_rep["Harga_Bersih"]) * 100
                    wf_rep["Naive_APE_%"] = np.abs((wf_rep["Harga_Bersih"] - wf_rep["yhat_naive"]) / wf_rep["Harga_Bersih"]) * 100
                    wf_rep["XGB_MAE"] = np.abs(wf_rep["Harga_Bersih"] - wf_rep["yhat"])
                    wf_rep["Naive_MAE"] = np.abs(wf_rep["Harga_Bersih"] - wf_rep["yhat_naive"])

                    w1, w2, w3, w4 = st.columns(4)
                    w1.metric("Walk-Forward XGB APE", f"{wf_rep['XGB_APE_%'].mean():.2f}%")
                    w2.metric("Walk-Forward Naive APE", f"{wf_rep['Naive_APE_%'].mean():.2f}%")
                    w3.metric("Walk-Forward XGB MAE", f"Rp {int(round(wf_rep['XGB_MAE'].mean())):,}")
                    w4.metric("Walk-Forward Naive MAE", f"Rp {int(round(wf_rep['Naive_MAE'].mean())):,}")

                    cutoff_summary = (
                        wf_rep.groupby("Cutoff", as_index=False)[["XGB_APE_%", "Naive_APE_%", "XGB_MAE", "Naive_MAE"]]
                        .mean()
                        .round(2)
                    )
                    st.dataframe(cutoff_summary, use_container_width=True)

                    fig_wf = go.Figure()
                    fig_wf.add_trace(go.Scatter(x=wf_sub["Tanggal"], y=wf_sub["Harga_Bersih"], mode='markers+lines', name='Aktual (Gabungan)', line=dict(color='#00BFFF')))
                    fig_wf.add_trace(go.Scatter(x=wf_sub["Tanggal"], y=wf_sub["yhat"], mode='markers', name='XGBoost Direct Diff', marker=dict(color='green', symbol='diamond')))
                    fig_wf.add_trace(go.Scatter(x=wf_sub["Tanggal"], y=wf_sub["yhat_naive"], mode='markers', name='Naive Baseline', marker=dict(color='gray', symbol='x')))
                    fig_wf.update_layout(
                        title=f"Walk-Forward Backtest 2026 - {selected_commodity} (Semua Pasar Gabungan)",
                        xaxis_title="Tanggal",
                        yaxis_title=f"Harga (Rp / {unit_label})",
                        yaxis=dict(rangemode="tozero"),
                        template="plotly_white"
                    )
                    st.plotly_chart(fig_wf, use_container_width=True)
                else:
                    st.info("Belum ada baris laporan riil pada hasil walk-forward untuk komoditas ini.")
            else:
                st.info("Berkas `data/walkforward_backtest.csv` belum tersedia. Jalankan `python update_harian.py --forecast-only` untuk membuatnya.")
    else:
        st.warning("Data peramalan belum tersedia untuk pasangan komoditas dan pasar ini.")

# ==========================================
# HALAMAN 4: DISPARITAS & KORELASI PASAR
# ==========================================
elif page == "Disparitas & Korelasi Pasar":
    st.title("Analisis Disparitas & Korelasi Harga Antar Pasar")
    st.info(status_data_text)
    st.write("Analisis korelasi pergerakan harga pangan bersih untuk melacak keterkaitan supply chain antarpasar.")

    selected_comm_corr = st.selectbox("Pilih Komoditas:", df["Komoditas"].unique(), key="corr_comm_select")
    
    # Filter 180 hari terakhir untuk melihat korelasi terbaru
    df_comm = df[df["Komoditas"] == selected_comm_corr].copy()
    max_date = df_comm["Tanggal"].max()
    df_recent = df_comm[df_comm["Tanggal"] >= max_date - pd.Timedelta(days=180)].copy()
    
    if not df_recent.empty:
        # Pivot untuk mendapatkan kolom per pasar
        df_pivot = df_recent.pivot(index="Tanggal", columns="Pasar", values="Harga_Bersih")
        
        # Hitung korelasi
        corr_matrix = df_pivot.corr().fillna(0.0)
        
        st.subheader(f"Matriks Korelasi Pergerakan Harga {selected_comm_corr} Antar Pasar")
        
        # Heatmap menggunakan plotly go dengan skala warna terang (dari biru/low ke merah/high, yaitu 'RdBu_r' yang merupakan standar korelasi)
        fig_heat = go.Figure(data=go.Heatmap(
            z=corr_matrix.values,
            x=list(corr_matrix.columns),
            y=list(corr_matrix.index),
            colorscale='RdBu_r',
            zmin=0.0, zmax=1.0,
            text=np.round(corr_matrix.values, 2),
            texttemplate="%{text}",
            hoverongaps=False,
            colorbar=dict(title="Korelasi")
        ))
        fig_heat.update_layout(
            xaxis_title="Pasar",
            yaxis_title="Pasar"
        )
        st.plotly_chart(fig_heat, use_container_width=True)
        
        # Tampilkan Tingkat Disparitas Harga Bersih Saat Ini
        st.subheader("Tingkat Disparitas Harga Bersih Saat Ini")
        
        # Mengambil harga bersih pada tanggal terakhir tercatat untuk komoditas tersebut per pasar
        latest_prices = df_comm.sort_values("Tanggal").groupby("Pasar").last()["Harga_Bersih"]
        
        disparity_df = pd.DataFrame({
            "Harga Terakhir Bersih (Rp)": latest_prices.apply(lambda x: f"Rp {int(x):,}")
        })
        st.dataframe(disparity_df)
        
        max_market = latest_prices.idxmax()
        min_market = latest_prices.idxmin()
        selisih = latest_prices.max() - latest_prices.min()
        
        st.info(
            f"Pada tanggal terakhir data tercatat, **{selected_comm_corr}** memiliki harga bersih tertinggi di **{max_market}** "
            f"dan terendah di **{min_market}**, dengan selisih disparitas bersih sebesar **Rp {int(selisih):,}**."
        )
    else:
        st.warning("Data tidak cukup untuk melakukan analisis disparitas.")

# ==========================================
# HALAMAN 5: KUALITAS DATA
# ==========================================
elif page == "Kualitas Data":
    st.title("Kualitas Data dan Audit Pipeline")
    st.info(status_data_text)
    st.write("Ringkasan kualitas data hasil scraping, karantina non-pangan/anomali batch, deteksi outlier, resampling harian, dan Audit Trail.")

    total_raw = len(df_raw_actual)
    total_clean = len(df)
    total_reported = int(df["Is_Reported"].sum()) if "Is_Reported" in df.columns else total_raw
    total_imputed = int(df["Is_Imputed"].sum())
    rasio_imputasi_reported = (total_imputed / total_reported * 100) if total_reported else 0.0
    total_gap_filled = max(total_clean - total_reported, 0)
    quar_count = len(pd.read_csv(QUARANTINE_FILE)) if QUARANTINE_FILE.exists() else 0

    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("Baris Master Mentah", f"{total_raw:,}")
    col2.metric("Laporan Pangan Valid", f"{total_reported:,}")
    col3.metric("Baris Resampling Celah", f"{total_gap_filled:,}")
    col4.metric("Anomali Dikoreksi", f"{total_imputed:,}", delta=f"{rasio_imputasi_reported:.2f}% dr laporan", delta_color="off")
    col5.metric("Dikarantina (Non-Pangan/Batch)", f"{quar_count:,}")

    if "Anomaly_Reason" in df.columns:
        st.subheader("Distribusi Penyebab Koreksi Anomali")
        reason_df = (
            df[df["Is_Imputed"]]["Anomaly_Reason"]
            .value_counts()
            .rename_axis("Anomaly_Reason")
            .reset_index(name="Jumlah_Baris")
        )
        if not reason_df.empty:
            st.dataframe(reason_df, use_container_width=True)

    st.subheader("Kualitas Data per Pasar")
    stats_list = []
    for market in sorted(df["Pasar"].unique()):
        df_m = df[df["Pasar"] == market]
        baris_clean = len(df_m)
        baris_reported = int(df_m["Is_Reported"].sum()) if "Is_Reported" in df_m.columns else len(df_raw_actual[df_raw_actual["Pasar"] == market])
        imputed_m = int(df_m["Is_Imputed"].sum())
        rasio_imp = (imputed_m / baris_reported * 100) if baris_reported else 0.0
        kelengkapan = (baris_reported / baris_clean * 100) if baris_clean else 0.0
        tgl_awal = df_m["Tanggal"].min()
        tgl_akhir = df_m["Tanggal"].max()

        stats_list.append({
            "Pasar": market,
            "Laporan_Riil": baris_reported,
            "Jumlah_Baris_Clean": baris_clean,
            "Kelengkapan_Riil_%": f"{kelengkapan:.2f}%",
            "Tanggal_Awal": tgl_awal.strftime("%Y-%m-%d") if not pd.isnull(tgl_awal) else "N/A",
            "Tanggal_Akhir": tgl_akhir.strftime("%Y-%m-%d") if not pd.isnull(tgl_akhir) else "N/A",
            "Jumlah_Komoditas": df_m["Komoditas"].nunique(),
            "Jumlah_Koreksi": imputed_m,
            "Rasio_Koreksi_%": f"{rasio_imp:.2f}%",
            "val_imputation": imputed_m
        })

    df_stats = pd.DataFrame(stats_list)
    st.dataframe(df_stats.drop(columns=["val_imputation"]), use_container_width=True)

    st.subheader("Jumlah Koreksi Anomali Harga per Pasar")
    fig_imp = go.Figure(data=go.Bar(
        x=df_stats["Pasar"],
        y=df_stats["val_imputation"],
        marker=dict(color='#1f77b4')
    ))
    fig_imp.update_layout(
        xaxis_title="Pasar",
        yaxis_title="Jumlah Koreksi Anomali"
    )
    st.plotly_chart(fig_imp, use_container_width=True)

    st.subheader("Komoditas dengan Anomali Terbanyak")
    anomaly_comm = []
    for comm in df["Komoditas"].unique():
        df_c = df[df["Komoditas"] == comm]
        total_imp = int(df_c["Is_Imputed"].sum())
        if total_imp > 0:
            markets_affected = df_c[df_c["Is_Imputed"]]["Pasar"].nunique()
            last_date = df_c[df_c["Is_Imputed"]]["Tanggal"].max()
            anomaly_comm.append({
                "Komoditas": comm,
                "Unit": str(df_c["Unit"].iloc[0]) if "Unit" in df_c.columns else "per_kg",
                "Jumlah_Koreksi": total_imp,
                "Pasar_Terdampak": markets_affected,
                "Tanggal_Terakhir": last_date.strftime("%Y-%m-%d") if not pd.isnull(last_date) else "N/A"
            })
    if anomaly_comm:
        df_anomaly = pd.DataFrame(anomaly_comm).sort_values("Jumlah_Koreksi", ascending=False).head(10)
        st.dataframe(df_anomaly, use_container_width=True)
    else:
        st.info("Tidak ada data anomali terdeteksi.")

    st.subheader("Catatan Audit Trail Imputasi Terbaru")
    st.write("Daftar 50 anomali (outlier) terbaru beserta nilai asli sebelum pembersihan dan alasan koreksinya:")

    df_imputed = df[(df["Is_Imputed"]) & (df["Harga_Bersih"].notnull())].copy()
    if not df_imputed.empty:
        df_imputed_sorted = df_imputed.sort_values("Tanggal", ascending=False).head(50)
        df_audit_display = pd.DataFrame({
            "Tanggal": df_imputed_sorted["Tanggal"].dt.strftime("%Y-%m-%d"),
            "Pasar": df_imputed_sorted["Pasar"],
            "Komoditas": df_imputed_sorted["Komoditas"],
            "Unit": df_imputed_sorted["Unit"] if "Unit" in df_imputed_sorted.columns else "per_kg",
            "Harga_Original": df_imputed_sorted["Harga_Original"],
            "Harga_Bersih": df_imputed_sorted["Harga_Bersih"],
            "Anomaly_Reason": df_imputed_sorted["Anomaly_Reason"] if "Anomaly_Reason" in df_imputed_sorted.columns else "outlier",
        }).dropna(subset=["Harga_Original", "Harga_Bersih"])
        st.dataframe(df_audit_display, use_container_width=True)
    else:
        st.success("Tidak ada tindakan imputasi terdeteksi.")

    st.subheader("Kelengkapan Update Tanggal Terakhir per Pasar")
    max_date_all = df["Tanggal"].max()
    stats_dates = []
    for market in sorted(df["Pasar"].unique()):
        df_m = df[df["Pasar"] == market]
        df_m_rep = df_m[df_m["Is_Reported"]] if "Is_Reported" in df_m.columns else df_m
        last_date_clean = df_m["Tanggal"].max()
        last_date_rep = df_m_rep["Tanggal"].max() if not df_m_rep.empty else pd.NaT
        rows_last_date = len(df_m[df_m["Tanggal"] == last_date_clean])
        comm_total = df_m["Komoditas"].nunique()
        status = "Terkini" if last_date_clean == max_date_all else "Terlambat"
        stats_dates.append({
            "Pasar": market,
            "Laporan_Riil_Terakhir": last_date_rep.strftime("%Y-%m-%d") if not pd.isnull(last_date_rep) else "N/A",
            "Tanggal_Terakhir_Clean": last_date_clean.strftime("%Y-%m-%d") if not pd.isnull(last_date_clean) else "N/A",
            "Baris_Tanggal_Terakhir": rows_last_date,
            "Komoditas_Total": comm_total,
            "Status": status
        })
    df_dates = pd.DataFrame(stats_dates)
    st.dataframe(df_dates, use_container_width=True)

    if all(d["Status"] == "Terkini" for d in stats_dates):
        st.success("Seluruh pasar memiliki tanggal pembaruan terbaru yang sama pada seri aktif.")
    else:
        st.warning("Terdapat perbedaan tanggal pembaruan terakhir antarpasar.")


elif page == "Tanya Jawab AI (NLQ)":
    st.title("💬 Tanya Jawab AI (Natural Language Query)")
    st.markdown(f"**Oleh Badar Rahman** (GitHub: [@DarRahman](https://github.com/DarRahman))")
    st.write("Analisis data pangan Kabupaten Cirebon menggunakan model kecerdasan buatan berbasis Natural Language Query (NLQ) ke Pandas.")

    # Deteksi API Keys secara aman dari environment atau st.secrets
    def _get_api_key(key_name: str) -> str:
        val = os.environ.get(key_name, "").strip()
        if not val:
            try:
                val = str(st.secrets.get(key_name, "")).strip()
            except Exception:
                val = ""
        return val

    env_openai_key = _get_api_key("OPENAI_API_KEY")
    if "sk_9router" in env_openai_key:
        env_openai_key = ""

    env_groq_key = _get_api_key("GROQ_API_KEY")
    env_gemini_key = _get_api_key("GEMINI_API_KEY")

    # Sidebar LLM Config
    st.sidebar.subheader("Konfigurasi NLQ")
    llm_provider = st.sidebar.selectbox(
        "Pilih Provider LLM:",
        ["Gemini (Google)", "Groq (Llama 3.3)", "OpenAI (GPT-4o-mini)"]
    )

    # Pilih key default
    default_key = ""
    if llm_provider == "OpenAI (GPT-4o-mini)":
        default_key = env_openai_key
    elif llm_provider == "Groq (Llama 3.3)":
        default_key = env_groq_key
    elif llm_provider == "Gemini (Google)":
        default_key = env_gemini_key

    api_key_input = st.sidebar.text_input(
        "Masukkan API Key:",
        value=default_key,
        type="password",
        help="Silakan masukkan API Key Anda jika tidak terdeteksi otomatis dari environment."
    )

    max_date_iso = tanggal_terakhir.strftime("%Y-%m-%d")
    max_date_id = format_tanggal_indonesia(tanggal_terakhir)
    next_day_iso = (tanggal_terakhir + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    forecast_end_iso = (tanggal_terakhir + pd.Timedelta(days=14)).strftime("%Y-%m-%d")

    sys_prompt = f"""
Anda adalah asisten AI yang menganalisis dataset pangan Kabupaten Cirebon.
Dataset historis disimpan dalam DataFrame pandas bernama `df`.
Kolom yang tersedia:
- 'Tanggal': tanggal data (format datetime64)
- 'Pasar': nama pasar
- 'Komoditas': nama komoditas
- 'Unit': satuan komoditas (per_kg, per_butir, per_liter, per_bungkus, per_kaleng, per_kotak)
- 'Harga_Bersih': harga bersih dalam rupiah
- 'Is_Imputed': boolean penanda data koreksi anomali
- 'Is_Reported': boolean penanda hari laporan survei pasar riil (True) vs resampling (False)

Batas Akhir Data Historis:
- Data historis di `df` tersedia sampai tanggal {max_date_id} ({max_date_iso}).
- PENTING: Untuk pertanyaan mengenai perkiraan harga, ramalan, atau nilai pada tanggal setelah {max_date_iso} ({next_day_iso} s.d. {forecast_end_iso}), gunakan fungsi peramalan `get_forecast` di bawah. Jangan memfilter `df` langsung karena hasilnya akan kosong.

Anda memiliki akses ke fungsi peramalan (forecasting) 14 hari ke depan:
- `get_forecast(komoditas, pasar)`: mengembalikan hasil peramalan pre-computed **XGBoost Direct Differencing (L1)** 14 hari ke depan dalam bentuk tuple `(future_pred_df, mape, mae, val_detail_df, metrics_dict)`.
  - `get_forecast(k, p)[0]` adalah DataFrame dengan kolom `['Tanggal', 'Harga_Prediksi']`.
  - `get_forecast(k, p)[1]` adalah nilai MAPE validasi pada hari laporan riil (float atau NaN).
  - `get_forecast(k, p)[2]` adalah nilai MAE validasi dalam Rupiah (float atau NaN).

Tugas Anda:
1. Jika pertanyaan membutuhkan analisis data kuantitatif dari `df` ATAU peramalan harga setelah {max_date_iso}, kembalikan HANYA satu baris ekspresi Python read-only yang valid untuk dijalankan di AST sandbox.
Contoh:
- Tanya: "Berapa rata-rata harga Bawang Bombay di Pasar Sumber?"
  Kembalikan: [PANDAS] df[(df['Pasar']=='Pasar Sumber') & (df['Komoditas']=='Bawang Bombay')]['Harga_Bersih'].mean()
- Tanya: "Pasar mana yang paling murah untuk Daging Ayam Broiler pada {max_date_iso}?"
  Kembalikan: [PANDAS] df[(df['Komoditas']=='Daging Ayam Broiler') & (df['Tanggal']=='{max_date_iso}')].sort_values('Harga_Bersih').iloc[0]['Pasar']
- Tanya: "Bagaimana peramalan harga Beras Medium di Pasar Sumber 14 hari ke depan?"
  Kembalikan: [PANDAS] get_forecast('Beras Medium', 'Pasar Sumber')[0]
- Tanya: "Perkiraan harga Daging Ayam Broiler pada {next_day_iso} untuk semua pasar berapa?"
  Kembalikan: [PANDAS] get_forecast('Daging Ayam Broiler', 'Semua Pasar (Gabungan)')[0].loc[get_forecast('Daging Ayam Broiler', 'Semua Pasar (Gabungan)')[0]['Tanggal'] == '{next_day_iso}', 'Harga_Prediksi'].values[0]
- Tanya: "Berapa MAPE validasi peramalan Bawang Merah di Pasar Pasalaran?"
  Kembalikan: [PANDAS] get_forecast('Bawang Merah', 'Pasar Pasalaran')[1]

2. Jika pertanyaan tidak dapat dijawab dengan satu baris kode pandas/get_forecast atau merupakan obrolan biasa, kembalikan penjelasan teks biasa.
Format Output wajib dimulai dengan [PANDAS] diikuti satu baris ekspresi tunggal, atau [TEXT] diikuti penjelasan teks biasa.
"""

    def call_llm(provider, api_key, prompt):
        if provider == "Gemini (Google)":
            url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key={api_key}"
            headers = {"Content-Type": "application/json"}
            payload = {
                "contents": [{"parts": [{"text": prompt}]}],
                "generationConfig": {"temperature": 0.0}
            }
            r = requests.post(url, json=payload, headers=headers, timeout=15)
            if r.status_code == 200:
                res = r.json()
                return res['candidates'][0]['content']['parts'][0]['text']
            else:
                raise Exception(f"Gemini API Error {r.status_code}: {r.text}")

        elif provider == "Groq (Llama 3.3)":
            url = "https://api.groq.com/openai/v1/chat/completions"
            headers = {
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json"
            }
            payload = {
                "model": "llama-3.3-70b-versatile",
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.0
            }
            r = requests.post(url, json=payload, headers=headers, timeout=15)
            if r.status_code == 200:
                res = r.json()
                return res['choices'][0]['message']['content']
            else:
                raise Exception(f"Groq API Error {r.status_code}: {r.text}")

        elif provider == "OpenAI (GPT-4o-mini)":
            url = "https://api.openai.com/v1/chat/completions"
            headers = {
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json"
            }
            payload = {
                "model": "gpt-4o-mini",
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.0
            }
            r = requests.post(url, json=payload, headers=headers, timeout=15)
            if r.status_code == 200:
                res = r.json()
                return res['choices'][0]['message']['content']
            else:
                raise Exception(f"OpenAI API Error {r.status_code}: {r.text}")

    if not api_key_input:
        st.warning("Silakan masukkan API Key di sidebar terlebih dahulu.")
    else:
        st.info("API Key terdeteksi. AI siap menjawab pertanyaan Anda.")
        user_query = st.text_input("Ketik pertanyaan Anda tentang data pangan Cirebon:")

        if st.button("Kirim"):
            if user_query:
                with st.spinner("AI sedang memproses pertanyaan..."):
                    try:
                        markets_str = ", ".join(sorted(df["Pasar"].unique().tolist()) + ["Semua Pasar (Gabungan)"])
                        commodities_str = ", ".join(sorted(df["Komoditas"].unique().tolist()))

                        prompt_full = f"{sys_prompt}\n\nKonteks:\n- Pasar yang tersedia: {markets_str}\n- Daftar lengkap komoditas ({df['Komoditas'].nunique()} item): {commodities_str}\n\nPertanyaan User: {user_query}"
                        
                        raw_response = call_llm(llm_provider, api_key_input, prompt_full)
                        raw_response = raw_response.strip()
                        
                        # Parsing response
                        if raw_response.startswith("[PANDAS]"):
                            code_to_eval = raw_response.replace("[PANDAS]", "").strip()

                            # Eksekusi kode di dalam AST sandbox read-only (nlq_sandbox.py)
                            result = validate_and_eval(code_to_eval, {
                                "df": df,
                                "pd": pd,
                                "np": np,
                                "get_forecast": lambda c, m: get_forecast_precalculated(c, m, df)
                            })
                            
                            st.success("Query Data Sukses!")
                            st.write("**Kode Pandas yang Dijalankan AI:**")
                            st.code(code_to_eval, language="python")
                            
                            st.write("**Hasil:**")
                            if isinstance(result, (pd.DataFrame, pd.Series)):
                                st.dataframe(result)
                            elif isinstance(result, (int, float, np.integer, np.floating)):
                                st.metric("Nilai Terhitung", f"Rp {result:,.0f}" if result > 1000 else f"{result:.2f}")
                            else:
                                st.write(result)
                                
                        elif raw_response.startswith("[TEXT]"):
                            st.info(raw_response.replace("[TEXT]", "").strip())
                        else:
                            st.write(raw_response)
                            
                    except Exception as e:
                        st.error(f"Gagal memproses pertanyaan: {e}")
