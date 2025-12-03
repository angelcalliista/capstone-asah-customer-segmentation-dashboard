import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.preprocessing import StandardScaler

# ===================================================================
# 1. PAGE CONFIGURATION
# ===================================================================
st.set_page_config(
    page_title="Retail Customer Segmentation Dashboard",
    page_icon="🛍️",
    layout="wide"
)

# ===================================================================
# 2. CSS STYLING (PERBAIKAN DARK MODE)
# ===================================================================
st.markdown("""
<style>
    /* Mengatur style kartu Metric agar cocok dengan Dark Mode */
    [data-testid="stMetric"] {
        background-color: rgba(255, 255, 255, 0.04); /* Transparan gelap */
        border: 1px solid rgba(255, 255, 255, 0.1); /* Border tipis */
        padding: 15px;
        border-radius: 10px;
        color: white; /* Memaksa teks menjadi putih */
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
    }
    
    /* Mengatur warna label kecil di atas angka (misal: "Total Revenue") */
    [data-testid="stMetricLabel"] {
        color: #e0e0e0 !important; /* Abu terang */
        font-weight: bold;
    }
    
    /* Mengatur warna angka (value) */
    [data-testid="stMetricValue"] {
        color: #ffffff !important; /* Putih bersih */
    }
</style>
""", unsafe_allow_html=True)

st.title("🛍️ Retail Customer Segmentation Dashboard")
st.markdown("Analisis perilaku pelanggan menggunakan metode **RFM Analysis** + **K-Means Clustering**.")

# ===================================================================
# 3. LOAD DATA FUNCTIONS
# ===================================================================
@st.cache_data
def load_data(file):
    try:
        return pd.read_csv(file, encoding="utf-8")
    except:
        try:
            return pd.read_csv(file, encoding="latin1")
        except:
            return pd.read_csv(file, encoding="ISO-8859-1")

# ===================================================================
# 4. SIDEBAR SETUP
# ===================================================================
st.sidebar.header("📂 Data Configuration")
uploaded_file = st.sidebar.file_uploader("Upload RFM Result (CSV)", type=["csv"])

if uploaded_file is not None:
    df = load_data(uploaded_file)
    st.sidebar.success("✅ File loaded successfully!")

    # --- COLUMN MAPPING AUTOMATION ---
    st.sidebar.subheader("🔧 Map Columns")
    st.sidebar.caption("Pastikan nama kolom sesuai dengan data Anda:")
    
    all_cols = df.columns.tolist()
    
    # Helper untuk auto-select index jika kata kunci ditemukan
    def get_index(keyword, columns):
        matches = [i for i, col in enumerate(columns) if keyword.lower() in col.lower()]
        return matches[0] if matches else 0

    # Dropdown pemilihan kolom
    col_cluster = st.sidebar.selectbox("Cluster Column", all_cols, index=get_index("luster", all_cols))
    col_recency = st.sidebar.selectbox("Recency Column", all_cols, index=get_index("ecency", all_cols))
    col_frequency = st.sidebar.selectbox("Frequency Column", all_cols, index=get_index("requency", all_cols))
    col_monetary = st.sidebar.selectbox("Monetary Column", all_cols, index=get_index("onetary", all_cols))

    # Pastikan Cluster jadi string/kategori agar warna plot konsisten
    df[col_cluster] = df[col_cluster].astype(str)
    clusters = sorted(df[col_cluster].unique())

    # ===================================================================
    # 5. MAIN DASHBOARD TABS
    # ===================================================================
    
    # Membuat Tabs
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "📊 Executive Summary", 
        "🧩 Cluster Profiling", 
        "🐍 Snake Plot (Behavior)",
        "🔍 3D & PCA View", 
        "📥 Data Export"
    ])

    # -------------------------------------------------------------------
    # TAB 1: EXECUTIVE SUMMARY (KPIs)
    # -------------------------------------------------------------------
    with tab1:
        st.header("Global Business Overview")
        
        # Kalkulasi KPI Utama
        total_customers = len(df)
        total_sales = df[col_monetary].sum()
        avg_sales = df[col_monetary].mean()
        avg_freq = df[col_frequency].mean()

        # Menampilkan KPI Cards
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Total Customers", f"{total_customers:,}")
        col2.metric("Total Revenue", f"${total_sales:,.2f}")
        col3.metric("Avg Spend/Cust", f"${avg_sales:,.2f}")
        col4.metric("Avg Frequency", f"{avg_freq:.2f}x")

        st.divider()

        # Grafik Distribusi Cluster
        c1, c2 = st.columns(2)
        
        cluster_counts = df[col_cluster].value_counts().reset_index()
        cluster_counts.columns = [col_cluster, "Count"]

        with c1:
            st.subheader("Customer Count by Cluster")
            fig_pie = px.pie(cluster_counts, values='Count', names=col_cluster, 
                             hole=0.4,
                             color_discrete_sequence=px.colors.qualitative.Pastel)
            st.plotly_chart(fig_pie, use_container_width=True)
        
        with c2:
            st.subheader("Avg Monetary by Cluster")
            avg_monetary_cluster = df.groupby(col_cluster)[col_monetary].mean().reset_index()
            fig_bar = px.bar(avg_monetary_cluster, x=col_cluster, y=col_monetary, color=col_cluster,
                             text_auto='.2s')
            fig_bar.update_layout(showlegend=False)
            st.plotly_chart(fig_bar, use_container_width=True)

    # -------------------------------------------------------------------
    # TAB 2: CLUSTER PROFILING
    # -------------------------------------------------------------------
    with tab2:
        st.header("Cluster Profiling Statistics")
        st.caption("Statistik rata-rata untuk setiap segmen pelanggan.")

        # Tabel Summary Statistik
        summary_df = df.groupby(col_cluster)[[col_recency, col_frequency, col_monetary]].agg(['mean', 'median', 'count'])
        st.dataframe(summary_df.style.highlight_max(axis=0, color='darkgreen'), use_container_width=True)

        st.divider()
        st.subheader("RFM Distribution (Boxplots)")
        
        # Boxplots
        b_col1, b_col2, b_col3 = st.columns(3)
        with b_col1:
            st.plotly_chart(px.box(df, x=col_cluster, y=col_recency, color=col_cluster, title="Recency (Days)"), use_container_width=True)
        with b_col2:
            st.plotly_chart(px.box(df, x=col_cluster, y=col_frequency, color=col_cluster, title="Frequency (Times)"), use_container_width=True)
        with b_col3:
            st.plotly_chart(px.box(df, x=col_cluster, y=col_monetary, color=col_cluster, title="Monetary (Value)"), use_container_width=True)

    # -------------------------------------------------------------------
    # TAB 3: SNAKE PLOT
    # -------------------------------------------------------------------
    with tab3:
        st.header("🐍 Snake Plot Analysis")
        st.markdown("""
        Grafik ini menunjukkan **karakteristik relatif** setiap cluster setelah distandarisasi.
        - **Naik ke atas**: Nilai atribut lebih tinggi dari rata-rata populasi.
        - **Turun ke bawah**: Nilai atribut lebih rendah dari rata-rata populasi.
        """)

        # Data Preprocessing untuk Snake Plot
        scaler = StandardScaler()
        df_normalized = df[[col_recency, col_frequency, col_monetary]].copy()
        
        # Standarisasi Data
        df_normalized = pd.DataFrame(scaler.fit_transform(df_normalized), columns=['Recency', 'Frequency', 'Monetary'])
        df_normalized['Cluster'] = df[col_cluster]
        
        # Melting Dataframe untuk visualisasi line chart
        df_melt = pd.melt(df_normalized.reset_index(), 
                          id_vars=['Cluster'], 
                          value_vars=['Recency', 'Frequency', 'Monetary'], 
                          var_name='Attribute', 
                          value_name='Standardized Value')
        
        # Visualisasi
        snake_plot = px.line(df_melt.groupby(['Cluster', 'Attribute'])['Standardized Value'].mean().reset_index(), 
                             x="Attribute", y="Standardized Value", color='Cluster', line_group='Cluster',
                             markers=True, height=500)
        
        st.plotly_chart(snake_plot, use_container_width=True)

    # -------------------------------------------------------------------
    # TAB 4: ADVANCED VISUALIZATION (3D & PCA)
    # -------------------------------------------------------------------
    with tab4:
        st.header("Advanced Visualization")
        
        viz_choice = st.radio("Pilih Tipe Visualisasi:", ["3D RFM Space", "2D PCA Scatter"], horizontal=True)

        if viz_choice == "3D RFM Space":
            st.info("💡 Interaktif: Klik dan geser grafik untuk memutar sudut pandang.")
            
            # 3D Scatter Plot
            fig_3d = px.scatter_3d(df, x=col_recency, y=col_frequency, z=col_monetary,
                                   color=col_cluster, opacity=0.7,
                                   title="3D Customer Segments (Recency, Frequency, Monetary)",
                                   height=600)
            st.plotly_chart(fig_3d, use_container_width=True)

        elif viz_choice == "2D PCA Scatter":
            # Mencari kolom PCA secara otomatis
            pca_cols = [c for c in df.columns if "PCA" in c]
            
            if len(pca_cols) >= 2:
                fig_pca = px.scatter(df, x=pca_cols[0], y=pca_cols[1], color=col_cluster,
                                     title=f"PCA Visualization ({pca_cols[0]} vs {pca_cols[1]})",
                                     height=500)
                st.plotly_chart(fig_pca, use_container_width=True)
            else:
                st.warning("⚠️ Kolom PCA tidak ditemukan dalam dataset. Pastikan Anda menyertakan hasil PCA1 dan PCA2 dalam file CSV.")

    # -------------------------------------------------------------------
    # TAB 5: DATA EXPORT
    # -------------------------------------------------------------------
    with tab5:
        st.header("Filter & Export Data")
        
        selected_cluster_filter = st.multiselect("Pilih Cluster untuk di-download:", options=clusters, default=clusters)
        
        if selected_cluster_filter:
            filtered_df = df[df[col_cluster].isin(selected_cluster_filter)]
            
            st.write(f"Menampilkan **{len(filtered_df)}** data pelanggan.")
            st.dataframe(filtered_df)

            # Convert to CSV
            csv_data = filtered_df.to_csv(index=False).encode('utf-8')
            
            st.download_button(
                label="📥 Download Data Terfilter (CSV)",
                data=csv_data,
                file_name='rfm_customer_segments.csv',
                mime='text/csv',
            )
        else:
            st.warning("Silakan pilih minimal satu cluster.")

else:
    # Tampilan jika belum upload file
    st.info("👋 Halo! Silakan upload file CSV hasil analisis RFM Anda di sidebar sebelah kiri.")
    st.markdown("""
    **Format CSV yang dibutuhkan:**
    1.  Kolom **Recency, Frequency, Monetary**
    2.  Kolom **Cluster** (Hasil K-Means)
    3.  (Opsional) Kolom **PCA1, PCA2**
    """)