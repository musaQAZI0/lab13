"""
Interactive Clustering Dashboard using Streamlit
Lab 13: Customer Segmentation
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from sklearn.cluster import KMeans, DBSCAN
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score, davies_bouldin_score
import pickle
import warnings
warnings.filterwarnings('ignore')

# Page configuration
st.set_page_config(
    page_title="Clustering Analysis Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
    <style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        padding: 1rem;
    }
    .sub-header {
        font-size: 1.5rem;
        color: #ff7f0e;
        margin-top: 1rem;
    }
    .metric-box {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }
    </style>
""", unsafe_allow_html=True)


@st.cache_data
def load_data():
    """Load the dataset"""
    try:
        data = pd.read_csv('Mall_Customers.csv')
    except FileNotFoundError:
        # Create sample data if file doesn't exist
        np.random.seed(42)
        n_samples = 200
        data = pd.DataFrame({
            'CustomerID': range(1, n_samples + 1),
            'Gender': np.random.choice(['Male', 'Female'], n_samples),
            'Age': np.random.randint(18, 70, n_samples),
            'Annual Income (k$)': np.random.randint(15, 140, n_samples),
            'Spending Score (1-100)': np.random.randint(1, 100, n_samples)
        })
        data.to_csv('Mall_Customers.csv', index=False)
    return data


def apply_kmeans(X_scaled, n_clusters):
    """Apply K-Means clustering"""
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    labels = kmeans.fit_predict(X_scaled)
    return kmeans, labels


def apply_dbscan(X_scaled, eps, min_samples):
    """Apply DBSCAN clustering"""
    dbscan = DBSCAN(eps=eps, min_samples=min_samples)
    labels = dbscan.fit_predict(X_scaled)
    return dbscan, labels


def plot_clusters_plotly(data, feature_x, feature_y, labels, title, algorithm='kmeans'):
    """Create interactive cluster visualization using Plotly"""

    df_plot = data.copy()
    df_plot['Cluster'] = labels

    if algorithm == 'dbscan':
        # Color noise points differently
        df_plot['Cluster_Label'] = df_plot['Cluster'].apply(
            lambda x: f'Noise' if x == -1 else f'Cluster {x}'
        )
    else:
        df_plot['Cluster_Label'] = df_plot['Cluster'].apply(lambda x: f'Cluster {x}')

    fig = px.scatter(
        df_plot,
        x=feature_x,
        y=feature_y,
        color='Cluster_Label',
        title=title,
        hover_data=['Age', 'Annual Income (k$)', 'Spending Score (1-100)'],
        color_discrete_sequence=px.colors.qualitative.Set1
    )

    fig.update_traces(marker=dict(size=10, opacity=0.7, line=dict(width=1, color='DarkSlateGrey')))
    fig.update_layout(
        height=600,
        font=dict(size=12),
        title_font_size=18,
        showlegend=True,
        hovermode='closest'
    )

    return fig


def plot_elbow_curve(X_scaled, max_k=10):
    """Plot elbow curve for optimal K selection"""

    inertias = []
    silhouette_scores = []
    K_range = range(2, max_k + 1)

    for k in K_range:
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        kmeans.fit(X_scaled)
        inertias.append(kmeans.inertia_)
        silhouette_scores.append(silhouette_score(X_scaled, kmeans.labels_))

    # Create plotly figure with subplots
    from plotly.subplots import make_subplots

    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=('Elbow Method', 'Silhouette Score')
    )

    # Elbow curve
    fig.add_trace(
        go.Scatter(x=list(K_range), y=inertias, mode='lines+markers',
                  name='Inertia', line=dict(color='blue', width=3),
                  marker=dict(size=10)),
        row=1, col=1
    )

    # Silhouette scores
    fig.add_trace(
        go.Scatter(x=list(K_range), y=silhouette_scores, mode='lines+markers',
                  name='Silhouette Score', line=dict(color='green', width=3),
                  marker=dict(size=10)),
        row=1, col=2
    )

    fig.update_xaxes(title_text="Number of Clusters (K)", row=1, col=1)
    fig.update_xaxes(title_text="Number of Clusters (K)", row=1, col=2)
    fig.update_yaxes(title_text="Inertia", row=1, col=1)
    fig.update_yaxes(title_text="Silhouette Score", row=1, col=2)

    fig.update_layout(height=400, showlegend=False)

    return fig, K_range[np.argmax(silhouette_scores)]


def main():
    """Main Streamlit application"""

    # Header
    st.markdown('<h1 class="main-header">📊 Customer Segmentation Dashboard</h1>', unsafe_allow_html=True)
    st.markdown('<p style="text-align: center; font-size: 1.2rem;">Lab 13: K-Means & DBSCAN Clustering Analysis</p>', unsafe_allow_html=True)

    # Sidebar
    st.sidebar.title("⚙️ Configuration")
    st.sidebar.markdown("---")

    # Load data
    data = load_data()

    # Dataset overview
    with st.sidebar.expander("📁 Dataset Info", expanded=False):
        st.write(f"**Rows:** {data.shape[0]}")
        st.write(f"**Columns:** {data.shape[1]}")
        st.write(f"**Features:** {list(data.columns)}")

    # Feature selection
    st.sidebar.markdown("### 🎯 Feature Selection")
    numerical_cols = data.select_dtypes(include=[np.number]).columns.tolist()
    if 'CustomerID' in numerical_cols:
        numerical_cols.remove('CustomerID')

    feature_x = st.sidebar.selectbox("X-axis Feature", numerical_cols, index=1 if len(numerical_cols) > 1 else 0)
    feature_y = st.sidebar.selectbox("Y-axis Feature", numerical_cols, index=2 if len(numerical_cols) > 2 else 0)

    # Select features for clustering
    selected_features = st.sidebar.multiselect(
        "Features for Clustering",
        numerical_cols,
        default=numerical_cols[:3] if len(numerical_cols) >= 3 else numerical_cols
    )

    if len(selected_features) < 2:
        st.warning("⚠️ Please select at least 2 features for clustering.")
        return

    # Prepare data
    X = data[selected_features].values
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Algorithm selection
    st.sidebar.markdown("---")
    st.sidebar.markdown("### 🔧 Algorithm Selection")
    algorithm = st.sidebar.radio("Choose Algorithm", ["K-Means", "DBSCAN", "Compare Both"])

    # Main content tabs
    tab1, tab2, tab3, tab4 = st.tabs(["📈 Analysis", "📊 Visualizations", "📉 Metrics", "💾 Export"])

    # TAB 1: Analysis
    with tab1:
        st.markdown('<h2 class="sub-header">Dataset Overview</h2>', unsafe_allow_html=True)

        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Total Customers", data.shape[0])
        with col2:
            st.metric("Features", len(selected_features))
        with col3:
            if 'Gender' in data.columns:
                st.metric("Male Customers", (data['Gender'] == 'Male').sum())
        with col4:
            if 'Gender' in data.columns:
                st.metric("Female Customers", (data['Gender'] == 'Female').sum())

        st.markdown("---")
        st.markdown("### 📋 Data Sample")
        st.dataframe(data.head(10), use_container_width=True)

        st.markdown("---")
        st.markdown("### 📊 Statistical Summary")
        st.dataframe(data[selected_features].describe(), use_container_width=True)

    # TAB 2: Visualizations
    with tab2:
        if algorithm == "K-Means" or algorithm == "Compare Both":
            st.markdown('<h2 class="sub-header">K-Means Clustering</h2>', unsafe_allow_html=True)

            # K-Means parameters
            col1, col2 = st.columns([1, 2])

            with col1:
                st.markdown("#### Parameters")

                # Elbow method
                if st.button("🔍 Find Optimal K"):
                    with st.spinner("Calculating optimal K..."):
                        fig_elbow, optimal_k = plot_elbow_curve(X_scaled)
                        st.plotly_chart(fig_elbow, use_container_width=True)
                        st.success(f"✅ Recommended K: {optimal_k}")
                        st.session_state['optimal_k'] = optimal_k

                # K selection
                default_k = st.session_state.get('optimal_k', 5)
                n_clusters = st.slider("Number of Clusters (K)", 2, 10, default_k)

            # Apply K-Means
            kmeans_model, kmeans_labels = apply_kmeans(X_scaled, n_clusters)

            with col2:
                st.markdown("#### Cluster Visualization")
                fig_kmeans = plot_clusters_plotly(
                    data, feature_x, feature_y, kmeans_labels,
                    f"K-Means Clustering (K={n_clusters})",
                    algorithm='kmeans'
                )
                st.plotly_chart(fig_kmeans, use_container_width=True)

            # Cluster statistics
            st.markdown("#### Cluster Statistics")
            data_with_clusters = data.copy()
            data_with_clusters['Cluster'] = kmeans_labels

            cluster_stats = data_with_clusters.groupby('Cluster')[selected_features].mean()
            st.dataframe(cluster_stats.style.background_gradient(cmap='YlOrRd'), use_container_width=True)

        if algorithm == "DBSCAN" or algorithm == "Compare Both":
            st.markdown('<h2 class="sub-header">DBSCAN Clustering</h2>', unsafe_allow_html=True)

            # DBSCAN parameters
            col1, col2 = st.columns([1, 2])

            with col1:
                st.markdown("#### Parameters")
                eps = st.slider("Epsilon (ε)", 0.1, 2.0, 0.5, 0.1)
                min_samples = st.slider("Min Samples", 2, 20, 5)

            # Apply DBSCAN
            dbscan_model, dbscan_labels = apply_dbscan(X_scaled, eps, min_samples)

            with col2:
                st.markdown("#### Cluster Visualization")
                fig_dbscan = plot_clusters_plotly(
                    data, feature_x, feature_y, dbscan_labels,
                    f"DBSCAN Clustering (ε={eps}, min_samples={min_samples})",
                    algorithm='dbscan'
                )
                st.plotly_chart(fig_dbscan, use_container_width=True)

            # DBSCAN statistics
            n_clusters_dbscan = len(set(dbscan_labels)) - (1 if -1 in dbscan_labels else 0)
            n_noise = list(dbscan_labels).count(-1)

            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Clusters Found", n_clusters_dbscan)
            with col2:
                st.metric("Noise Points", n_noise)
            with col3:
                st.metric("Noise %", f"{n_noise/len(dbscan_labels)*100:.1f}%")

    # TAB 3: Metrics
    with tab3:
        st.markdown('<h2 class="sub-header">Performance Metrics</h2>', unsafe_allow_html=True)

        metrics_data = []

        if algorithm == "K-Means" or algorithm == "Compare Both":
            if 'kmeans_labels' in locals():
                silhouette_kmeans = silhouette_score(X_scaled, kmeans_labels)
                davies_bouldin_kmeans = davies_bouldin_score(X_scaled, kmeans_labels)

                metrics_data.append({
                    'Algorithm': 'K-Means',
                    'Clusters': len(set(kmeans_labels)),
                    'Silhouette Score': f"{silhouette_kmeans:.4f}",
                    'Davies-Bouldin Index': f"{davies_bouldin_kmeans:.4f}",
                    'Noise Points': 0
                })

        if algorithm == "DBSCAN" or algorithm == "Compare Both":
            if 'dbscan_labels' in locals():
                n_clusters_db = len(set(dbscan_labels)) - (1 if -1 in dbscan_labels else 0)
                n_noise_db = list(dbscan_labels).count(-1)

                mask = dbscan_labels != -1
                if mask.sum() > 1 and n_clusters_db > 1:
                    silhouette_dbscan = silhouette_score(X_scaled[mask], dbscan_labels[mask])
                    davies_bouldin_dbscan = davies_bouldin_score(X_scaled[mask], dbscan_labels[mask])
                    metrics_data.append({
                        'Algorithm': 'DBSCAN',
                        'Clusters': n_clusters_db,
                        'Silhouette Score': f"{silhouette_dbscan:.4f}",
                        'Davies-Bouldin Index': f"{davies_bouldin_dbscan:.4f}",
                        'Noise Points': n_noise_db
                    })
                else:
                    metrics_data.append({
                        'Algorithm': 'DBSCAN',
                        'Clusters': n_clusters_db,
                        'Silhouette Score': 'N/A',
                        'Davies-Bouldin Index': 'N/A',
                        'Noise Points': n_noise_db
                    })

        if metrics_data:
            metrics_df = pd.DataFrame(metrics_data)
            st.dataframe(metrics_df, use_container_width=True)

            st.markdown("---")
            st.markdown("### 📖 Metrics Explanation")
            st.info("""
            **Silhouette Score** (range: -1 to 1)
            - Measures how similar an object is to its own cluster compared to other clusters
            - Higher values indicate better-defined clusters

            **Davies-Bouldin Index** (range: 0 to ∞)
            - Measures the average similarity between each cluster and its most similar cluster
            - Lower values indicate better clustering

            **Noise Points**
            - Data points that don't fit well into any cluster (DBSCAN only)
            """)

    # TAB 4: Export
    with tab4:
        st.markdown('<h2 class="sub-header">Export Results</h2>', unsafe_allow_html=True)

        col1, col2 = st.columns(2)

        with col1:
            st.markdown("### 💾 Save Models")

            if st.button("💾 Save K-Means Model"):
                if 'kmeans_model' in locals():
                    with open('kmeans_model.pkl', 'wb') as f:
                        pickle.dump(kmeans_model, f)
                    with open('scaler.pkl', 'wb') as f:
                        pickle.dump(scaler, f)
                    st.success("✅ K-Means model and scaler saved!")
                else:
                    st.error("❌ Please run K-Means clustering first")

            if st.button("💾 Save DBSCAN Model"):
                if 'dbscan_model' in locals():
                    with open('dbscan_model.pkl', 'wb') as f:
                        pickle.dump(dbscan_model, f)
                    with open('scaler.pkl', 'wb') as f:
                        pickle.dump(scaler, f)
                    st.success("✅ DBSCAN model and scaler saved!")
                else:
                    st.error("❌ Please run DBSCAN clustering first")

        with col2:
            st.markdown("### 📥 Download Data")

            if 'kmeans_labels' in locals():
                data_kmeans = data.copy()
                data_kmeans['KMeans_Cluster'] = kmeans_labels
                csv_kmeans = data_kmeans.to_csv(index=False)
                st.download_button(
                    label="📥 Download K-Means Results",
                    data=csv_kmeans,
                    file_name="kmeans_results.csv",
                    mime="text/csv"
                )

            if 'dbscan_labels' in locals():
                data_dbscan = data.copy()
                data_dbscan['DBSCAN_Cluster'] = dbscan_labels
                csv_dbscan = data_dbscan.to_csv(index=False)
                st.download_button(
                    label="📥 Download DBSCAN Results",
                    data=csv_dbscan,
                    file_name="dbscan_results.csv",
                    mime="text/csv"
                )

    # Footer
    st.markdown("---")
    st.markdown(
        '<p style="text-align: center; color: gray;">Lab 13: Clustering Analysis | K-Means & DBSCAN</p>',
        unsafe_allow_html=True
    )


if __name__ == "__main__":
    main()
