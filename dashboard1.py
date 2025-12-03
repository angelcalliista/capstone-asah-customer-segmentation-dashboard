import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px

# ===================================================================
# PAGE CONFIG
# ===================================================================
st.set_page_config(
    page_title="RFM Customer Segmentation Dashboard",
    layout="wide"
)

st.title("📊 RFM Customer Segmentation Dashboard (KMeans + PCA)")

# ===================================================================
# FILE UPLOADER
# ===================================================================
st.sidebar.header("📂 Upload RFM File (CSV)")

uploaded_file = st.sidebar.file_uploader("Choose your RFM CSV file", type=["csv"])

# ===================================================================
# LOAD DATA WITH ENCODING FIX
# ===================================================================
def load_csv_with_fallback(uploaded_file):
    """Load CSV using multiple encoding attempts."""
    try:
        return pd.read_csv(uploaded_file, encoding="utf-8")
    except UnicodeDecodeError:
        try:
            return pd.read_csv(uploaded_file, encoding="latin1")
        except:
            return pd.read_csv(uploaded_file, encoding="ISO-8859-1")

# ===================================================================
# IF FILE UPLOADED → PROCESS DATA
# ===================================================================
if uploaded_file is not None:
    rfm = load_csv_with_fallback(uploaded_file)
    st.success("File loaded successfully!")

    # Check cluster column exists
    cluster_column = None
    for col in rfm.columns:
        if "Cluster" in col:
            cluster_column = col
            break

    if cluster_column is None:
        st.error("❌ No cluster column found in dataset! Please include KMeans cluster results.")
        st.stop()

    st.sidebar.success(f"Cluster column detected: {cluster_column}")

    # #########################################################
    # SECTION 1 — SUMMARY
    # #########################################################
    st.header("📋 RFM Summary Statistics")
    st.dataframe(rfm.describe())

    # #########################################################
    # SECTION 2 — PCA SCATTER PLOT
    # #########################################################
    if "PCA1" in rfm.columns and "PCA2" in rfm.columns:
        st.header("🧩 PCA Clustering Visualization")

        fig_pca = px.scatter(
            rfm,
            x="PCA1",
            y="PCA2",
            color=cluster_column,
            title="PCA 2D Scatter Plot",
            width=900,
            height=500,
            color_continuous_scale="viridis"
        )

        st.plotly_chart(fig_pca)
    else:
        st.warning("PCA1 and PCA2 columns not found. Please include PCA results.")

    # #########################################################
    # SECTION 3 — BOXPLOT RFM
    # #########################################################
    st.header("📦 RFM Boxplots")

    box_cols = ["Recency", "Frequency", "Monetary_log"]
    existing_cols = [col for col in box_cols if col in rfm.columns]

    if existing_cols:
        fig_box = px.box(
            rfm,
            y=existing_cols,
            title="RFM Boxplot Overview",
            height=500
        )
        st.plotly_chart(fig_box)
    else:
        st.warning("Missing columns for boxplot (Recency, Frequency, Monetary_log).")

    # #########################################################
    # SECTION 4 — MONETARY BEFORE/AFTER
    # #########################################################
    st.header("💰 Monetary Distribution Before vs After")

    col1, col2 = st.columns(2)

    with col1:
        if "Monetary_raw" in rfm.columns:
            fig_raw = px.histogram(rfm, x="Monetary_raw", nbins=50,
                                   title="Before: Monetary Raw Distribution")
            st.plotly_chart(fig_raw)
        else:
            st.warning("Column 'Monetary_raw' not found.")

    with col2:
        if "Monetary_log" in rfm.columns:
            fig_log = px.histogram(rfm, x="Monetary_log", nbins=50,
                                   title="After: Monetary Log Distribution")
            st.plotly_chart(fig_log)
        else:
            st.warning("Column 'Monetary_log' not found.")

    # #########################################################
    # SECTION 5 — CLUSTER PROFILING
    # #########################################################
    st.header("📊 Cluster Profiling")

    profile_cols = ["Recency", "Frequency", "Monetary", "Monetary_log"]
    profile_cols = [c for c in profile_cols if c in rfm.columns]

    if profile_cols:
        cluster_profile = rfm.groupby(cluster_column)[profile_cols].agg(["mean", "median"])
        st.dataframe(cluster_profile)
    else:
        st.warning("RFM columns not found for profiling.")

    # #########################################################
    # SECTION 6 — CLUSTER DISTRIBUTION
    # #########################################################
    st.header("🍩 Cluster Distribution")

    cluster_dist = rfm[cluster_column].value_counts().reset_index()
    cluster_dist.columns = ["Cluster", "Count"]

    fig_pie = px.pie(cluster_dist, names="Cluster", values="Count",
                     title="Cluster Distribution Pie Chart")
    st.plotly_chart(fig_pie)

    fig_bar = px.bar(cluster_dist, x="Cluster", y="Count", text="Count",
                     title="Cluster Distribution Bar Chart")
    st.plotly_chart(fig_bar)

    # #########################################################
    # SECTION 7 — FILTER DATA PER CLUSTER
    # #########################################################
    st.header("🔎 Filter Customers by Cluster")

    selected_cluster = st.selectbox("Choose cluster:", sorted(rfm[cluster_column].unique()))
    st.dataframe(rfm[rfm[cluster_column] == selected_cluster])

    # #########################################################
    # SECTION 8 — DOWNLOAD CLEAN CSV
    # #########################################################
    st.header("📥 Download Clustered Dataset")

    output_csv = rfm.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Download CSV",
        data=output_csv,
        file_name="RFM_cluster_result.csv",
        mime="text/csv"
    )

else:
    st.info("📌 Upload your RFM CSV file to begin.")
