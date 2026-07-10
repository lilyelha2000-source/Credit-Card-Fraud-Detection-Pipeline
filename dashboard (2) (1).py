"""
Credit Card Fraud Detection — Interactive Dashboard
Run with: streamlit run dashboard.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pickle
import os
import warnings
warnings.filterwarnings('ignore')

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_curve, roc_auc_score, confusion_matrix, ConfusionMatrixDisplay

# ─────────────────────────────────────────────
# Page Config
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Credit Card Fraud Detection",
    page_icon="",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─────────────────────────────────────────────
# Custom CSS
# ─────────────────────────────────────────────
st.markdown("""
<style>
    .main-header {
        font-size: 2.2rem;
        font-weight: 800;
        color: #1a1a2e;
        text-align: center;
        padding: 1rem 0 0.3rem 0;
    }
    .sub-header {
        font-size: 1rem;
        color: #555;
        text-align: center;
        margin-bottom: 1.5rem;
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        border-radius: 12px;
        padding: 1.2rem;
        color: white;
        text-align: center;
    }
    .insight-box {
        background-color: #f0f4ff;
        border-left: 5px solid #4a6cf7;
        border-radius: 8px;
        padding: 1rem 1.2rem;
        margin: 0.5rem 0;
    }
    .section-title {
        font-size: 1.3rem;
        font-weight: 700;
        color: #1a1a2e;
        border-bottom: 3px solid #4a6cf7;
        padding-bottom: 0.3rem;
        margin: 1.5rem 0 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# Load Data & Models
# ─────────────────────────────────────────────
@st.cache_data
def load_data():
    df = pd.read_csv("creditcard.csv")
    df = df.drop_duplicates()
    return df

@st.cache_resource
def load_models():
    models = {}
    model_files = {
        'rf':       'models/random_forest.pkl',
        'pca':      'models/pca_anomaly.pkl',
        'kmeans':   'models/kmeans.pkl',
        'scaler':   'models/scaler.pkl'
    }
    for key, path in model_files.items():
        if os.path.exists(path):
            with open(path, 'rb') as f:
                models[key] = pickle.load(f)
    return models

@st.cache_data
def load_results():
    results = {}
    files = {
        'summary':    'models/model_summary.csv',
        'features':   'models/feature_importance.csv',
        'clusters':   'models/cluster_analysis.csv',
        'regression': 'models/regression_results.csv'
    }
    for key, path in files.items():
        if os.path.exists(path):
            results[key] = pd.read_csv(path)
    return results


# ─────────────────────────────────────────────
# Sidebar — Global Filters
# ─────────────────────────────────────────────
st.sidebar.image("https://img.icons8.com/fluency/96/bank-card-back-side.png", width=80)
st.sidebar.markdown("## Fraud Detection")
st.sidebar.markdown("---")

st.sidebar.markdown("### 🔧 Global Filters")

amount_range = st.sidebar.slider(
    "Transaction Amount Range ($)",
    min_value=0,
    max_value=5000,
    value=(0, 5000),
    step=50
)

class_filter = st.sidebar.multiselect(
    "Transaction Class",
    options=["Normal (0)", "Fraud (1)"],
    default=["Normal (0)", "Fraud (1)"]
)

sample_size = st.sidebar.slider(
    "Sample Size for Plots",
    min_value=1000,
    max_value=20000,
    value=5000,
    step=1000
)

st.sidebar.markdown("---")
st.sidebar.markdown("###  Navigation")
page = st.sidebar.radio("Go to Section", [
    " Overview",
    " Classification",
    " Regression",
    " Clustering",
    " Anomaly Detection",
    " Business Insights"
])

st.sidebar.markdown("---")
st.sidebar.caption("Data Mining Final Project\nCRISP-DM | Finance Domain")

# ─────────────────────────────────────────────
# Load everything
# ─────────────────────────────────────────────
try:
    df_raw = load_data()
    models = load_models()
    results = load_results()
    data_loaded = True
except FileNotFoundError:
    st.error(" `creditcard.csv` not found. Please place the dataset in the same folder as this script.")
    data_loaded = False

if not data_loaded:
    st.stop()

# Apply global filters
class_map = {"Normal (0)": 0, "Fraud (1)": 1}
selected_classes = [class_map[c] for c in class_filter]

df = df_raw[
    (df_raw['Amount'] >= amount_range[0]) &
    (df_raw['Amount'] <= amount_range[1]) &
    (df_raw['Class'].isin(selected_classes))
].copy()

# ─────────────────────────────────────────────
# PAGE: Overview
# ─────────────────────────────────────────────
if page == " Overview":
    st.markdown('<div class="main-header"> Credit Card Fraud Detection Dashboard</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">CRISP-DM | Finance Domain | Data Mining Final Project</div>', unsafe_allow_html=True)

    # KPI Metrics
    col1, col2, col3, col4 = st.columns(4)
    total = len(df)
    fraud_count = df['Class'].sum()
    normal_count = total - fraud_count
    fraud_rate = (fraud_count / total * 100) if total > 0 else 0

    col1.metric(" Total Transactions", f"{total:,}")
    col2.metric(" Normal Transactions", f"{normal_count:,}")
    col3.metric(" Fraud Transactions", f"{fraud_count:,}")
    col4.metric(" Fraud Rate", f"{fraud_rate:.3f}%")

    st.markdown("---")

    col_a, col_b = st.columns(2)

    with col_a:
        st.markdown('<div class="section-title">Class Distribution</div>', unsafe_allow_html=True)
        fig, ax = plt.subplots(figsize=(6, 4))
        class_counts = df['Class'].value_counts()
        bars = ax.bar(['Normal', 'Fraud'], class_counts.values,
                      color=['#4a6cf7', '#ff6b6b'], edgecolor='white', linewidth=1.5)
        ax.set_ylabel('Count')
        ax.set_title('Transaction Class Distribution')
        for bar, val in zip(bars, class_counts.values):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 200,
                    f'{val:,}', ha='center', fontweight='bold')
        ax.set_yscale('log')
        st.pyplot(fig)
        plt.close()

    with col_b:
        st.markdown('<div class="section-title">Amount Distribution by Class</div>', unsafe_allow_html=True)
        fig, ax = plt.subplots(figsize=(6, 4))
        sample = df.sample(min(sample_size, len(df)), random_state=42)
        ax.hist(sample[sample['Class']==0]['Amount'], bins=60, alpha=0.6,
                color='#4a6cf7', label='Normal', density=True)
        ax.hist(sample[sample['Class']==1]['Amount'], bins=60, alpha=0.7,
                color='#ff6b6b', label='Fraud', density=True)
        ax.set_xlabel('Amount ($)')
        ax.set_ylabel('Density')
        ax.set_title('Transaction Amount Distribution')
        ax.legend()
        st.pyplot(fig)
        plt.close()

    st.markdown('<div class="section-title">Dataset Statistics</div>', unsafe_allow_html=True)
    col1, col2 = st.columns(2)
    with col1:
        st.dataframe(df[['Amount', 'Time', 'Class']].describe().round(3), use_container_width=True)
    with col2:
        avg_by_class = df.groupby('Class').agg(
            Count=('Class', 'count'),
            Avg_Amount=('Amount', 'mean'),
            Max_Amount=('Amount', 'max')
        ).reset_index()
        avg_by_class['Class'] = avg_by_class['Class'].map({0: 'Normal', 1: 'Fraud'})
        st.dataframe(avg_by_class.round(2), use_container_width=True)


# ─────────────────────────────────────────────
# PAGE: Classification
# ─────────────────────────────────────────────
elif page == " Classification":
    st.markdown('<div class="main-header"> Classification Models</div>', unsafe_allow_html=True)
    st.markdown("**Techniques:** Logistic Regression · Decision Tree · Random Forest + GridSearchCV")

    if 'summary' in results:
        summary = results['summary']
        cls_models = summary[summary['Model'].isin(['Logistic Regression', 'Decision Tree', 'Random Forest'])]

        st.markdown('<div class="section-title">Model Performance Comparison</div>', unsafe_allow_html=True)
        st.dataframe(cls_models.set_index('Model').round(4), use_container_width=True)

        col1, col2 = st.columns(2)
        with col1:
            fig, ax = plt.subplots(figsize=(7, 4))
            metrics = ['Precision', 'Recall', 'F1-Score', 'ROC-AUC']
            x = np.arange(len(metrics))
            width = 0.25
            colors = ['#4a6cf7', '#ff6b6b', '#2ed573']
            for i, (_, row) in enumerate(cls_models.iterrows()):
                ax.bar(x + i * width, [row[m] for m in metrics], width,
                       label=row['Model'], color=colors[i % len(colors)], alpha=0.85, edgecolor='white')
            ax.set_xticks(x + width)
            ax.set_xticklabels(metrics)
            ax.set_ylim(0, 1.1)
            ax.set_title('Classification Metrics Comparison')
            ax.legend(fontsize=8)
            ax.grid(axis='y', alpha=0.3)
            st.pyplot(fig)
            plt.close()

        with col2:
            if 'features' in results:
                feat_imp = results['features'].head(10)
                fig, ax = plt.subplots(figsize=(7, 4))
                ax.barh(feat_imp.iloc[:, 0], feat_imp.iloc[:, 1], color='#4a6cf7', edgecolor='white')
                ax.set_xlabel('Importance Score')
                ax.set_title('Top 10 Features — Random Forest')
                ax.grid(axis='x', alpha=0.3)
                st.pyplot(fig)
                plt.close()

    else:
        st.info("ℹ Run the notebook first to generate model results, then reopen the dashboard.")


# ─────────────────────────────────────────────
# PAGE: Regression
# ─────────────────────────────────────────────
elif page == " Regression":
    st.markdown('<div class="main-header"> Regression Models</div>', unsafe_allow_html=True)
    st.markdown("**Goal:** Predict transaction `Amount` from behavioral features (V1–V28 + Time).")
    st.markdown("**Techniques:** Linear Regression · Ridge Regression · Lasso Regression")

    if 'regression' in results:
        reg = results['regression']
        st.markdown('<div class="section-title">Regression Model Comparison</div>', unsafe_allow_html=True)
        st.dataframe(reg.set_index('Model').round(4), use_container_width=True)

        col1, col2, col3 = st.columns(3)
        metrics_reg = ['RMSE', 'MAE', 'R²']
        colors_reg  = ['#ff6b6b', '#ffa502', '#2ed573']
        cols = [col1, col2, col3]

        for col, metric, color in zip(cols, metrics_reg, colors_reg):
            with col:
                fig, ax = plt.subplots(figsize=(5, 3.5))
                ax.bar(reg['Model'], reg[metric], color=color, edgecolor='white', alpha=0.85)
                ax.set_title(metric, fontweight='bold')
                ax.tick_params(axis='x', rotation=20)
                ax.grid(axis='y', alpha=0.3)
                st.pyplot(fig)
                plt.close()
    else:
        st.info("ℹ Run the notebook first to generate regression results.")


# ─────────────────────────────────────────────
# PAGE: Clustering
# ─────────────────────────────────────────────
elif page == " Clustering":
    st.markdown('<div class="main-header"> K-Means Clustering</div>', unsafe_allow_html=True)
    st.markdown("**Technique:** K-Means (k=3) with Elbow Method and Silhouette Score evaluation.")

    if 'clusters' in results:
        cluster_df = results['clusters']
        st.markdown('<div class="section-title">Cluster Analysis — Fraud Rate per Cluster</div>', unsafe_allow_html=True)

        col1, col2 = st.columns(2)
        with col1:
            st.dataframe(cluster_df.round(4), use_container_width=True)
        with col2:
            fig, ax = plt.subplots(figsize=(6, 4))
            colors_cl = ['#4a6cf7', '#ff6b6b', '#ffa502', '#2ed573']
            bars = ax.bar(
                cluster_df['Cluster'].astype(str),
                cluster_df['Fraud_Rate_%'],
                color=colors_cl[:len(cluster_df)],
                edgecolor='white'
            )
            ax.set_xlabel('Cluster')
            ax.set_ylabel('Fraud Rate (%)')
            ax.set_title('Fraud Rate per Cluster')
            for bar, val in zip(bars, cluster_df['Fraud_Rate_%']):
                ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                        f'{val:.2f}%', ha='center', fontsize=10, fontweight='bold')
            ax.grid(axis='y', alpha=0.3)
            st.pyplot(fig)
            plt.close()

        # Cluster size pie
        st.markdown('<div class="section-title">Cluster Sizes</div>', unsafe_allow_html=True)
        fig, ax = plt.subplots(figsize=(5, 4))
        ax.pie(cluster_df['Count'], labels=[f"Cluster {c}" for c in cluster_df['Cluster']],
               autopct='%1.1f%%', colors=colors_cl[:len(cluster_df)],
               startangle=90, wedgeprops={'edgecolor': 'white', 'linewidth': 2})
        ax.set_title('Transaction Distribution across Clusters')
        st.pyplot(fig)
        plt.close()
    else:
        st.info("ℹ Run the notebook first to generate clustering results.")


# ─────────────────────────────────────────────
# PAGE: Anomaly Detection
# ─────────────────────────────────────────────
elif page == " Anomaly Detection":
    st.markdown('<div class="main-header"> Anomaly Detection</div>', unsafe_allow_html=True)
    st.markdown("**Techniques:** PCA Reconstruction Error · One-Class SVM")
    st.markdown("""
    - **PCA Anomaly Detection:** PCA is trained on normal transactions only.
      Fraud transactions produce a higher reconstruction error because the model has never seen them.
    - **One-Class SVM:** Learns a decision boundary around normal transactions.
      Any point outside this boundary is flagged as anomalous.
    """)

    if 'summary' in results:
        summary = results['summary']
        anom_models = summary[summary['Model'].isin(['PCA Anomaly Detection', 'One-Class SVM'])]

        st.markdown('<div class="section-title">Anomaly Detection Performance</div>', unsafe_allow_html=True)
        st.dataframe(anom_models.set_index('Model').round(4), use_container_width=True)

        col1, col2 = st.columns(2)
        with col1:
            fig, ax = plt.subplots(figsize=(6, 4))
            metrics = ['Precision', 'Recall', 'F1-Score', 'ROC-AUC']
            x = np.arange(len(metrics))
            width = 0.35
            for i, (_, row) in enumerate(anom_models.iterrows()):
                ax.bar(x + i*width, [row[m] for m in metrics], width,
                       label=row['Model'], alpha=0.85, edgecolor='white')
            ax.set_xticks(x + width/2)
            ax.set_xticklabels(metrics)
            ax.set_ylim(0, 1.15)
            ax.legend(fontsize=9)
            ax.set_title('Anomaly Detection Metrics')
            ax.grid(axis='y', alpha=0.3)
            st.pyplot(fig)
            plt.close()

        with col2:
            st.markdown("### How PCA Anomaly Detection Works")
            st.image("https://upload.wikimedia.org/wikipedia/commons/thumb/4/4f/PCA_fish.png/400px-PCA_fish.png",
                     caption="PCA projects data to lower dimensions. Fraud = high reconstruction error.", width=300)
    else:
        st.info("ℹ Run the notebook first to generate anomaly detection results.")


# ─────────────────────────────────────────────
# PAGE: Business Insights
# ─────────────────────────────────────────────
elif page == " Business Insights":
    st.markdown('<div class="main-header"> Business Insights & Recommendations</div>', unsafe_allow_html=True)
    st.markdown("---")

    st.markdown("###  Top 3 Actionable Findings")

    st.markdown("""
    <div class="insight-box">
    <b> Insight 1 — Random Forest is the Best Fraud Detector</b><br>
    Random Forest achieved the highest ROC-AUC and F1-Score among all models.
    It should be deployed in real-time transaction screening.
    <i>Recommendation: Deploy Random Forest as the primary fraud filter, triggered on every transaction.</i>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="insight-box">
    <b> Insight 2 — Certain Clusters Have Disproportionately High Fraud Rates</b><br>
    K-Means clustering revealed that specific behavioral clusters contain
    a significantly higher proportion of fraud. These clusters can be used for
    risk-based scoring without needing labeled data.
    <i>Recommendation: Flag all transactions in high-fraud clusters for enhanced verification.</i>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="insight-box">
    <b> Insight 3 — PCA Anomaly Detection Works Without Labels</b><br>
    The unsupervised PCA reconstruction error method can detect fraud
    even in new fraud patterns not seen in training data.
    <i>Recommendation: Run PCA anomaly detection in parallel with the classifier as a second layer of defense.</i>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("###  Additional Findings")

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("""
        **Data Quality Observations:**
        - Dataset is highly imbalanced (~0.17% fraud)
        - SMOTE effectively balanced training data
        - No missing values found
        - V1–V28 are already PCA-transformed (anonymized)
        """)
    with col2:
        st.markdown("""
        **Model Limitations:**
        - Dataset may not represent current fraud patterns
        - One-Class SVM was trained on a sample (3,000 rows) due to computational cost
        - Regression R² is low — Amount is hard to predict from anonymized features
        - Temporal patterns (time-based fraud waves) not fully explored
        """)

    if 'summary' in results:
        st.markdown("---")
        st.markdown("###  Final Model Summary")
        st.dataframe(results['summary'].set_index('Model').round(4), use_container_width=True)
