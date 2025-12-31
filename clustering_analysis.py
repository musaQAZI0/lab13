"""
Clustering Analysis using K-Means and DBSCAN
Lab 13: Customer Segmentation using Clustering Algorithms
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans, DBSCAN
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score
import pickle
import warnings
warnings.filterwarnings('ignore')

# Set style
sns.set_style('whitegrid')
plt.rcParams['figure.figsize'] = (12, 8)


class ClusteringAnalysis:
    """Class to perform clustering analysis using K-Means and DBSCAN"""

    def __init__(self, data):
        """
        Initialize the clustering analysis

        Parameters:
        -----------
        data : pandas.DataFrame
            The dataset to cluster
        """
        self.data = data
        self.scaler = StandardScaler()
        self.scaled_data = None
        self.kmeans_model = None
        self.dbscan_model = None
        self.kmeans_labels = None
        self.dbscan_labels = None

    def preprocess_data(self, features):
        """
        Preprocess and scale the data

        Parameters:
        -----------
        features : list
            List of feature column names to use for clustering
        """
        self.features = features
        self.X = self.data[features].values
        self.scaled_data = self.scaler.fit_transform(self.X)
        print(f"Data preprocessed. Shape: {self.scaled_data.shape}")

    def find_optimal_k(self, max_k=10):
        """
        Find optimal K using Elbow method and Silhouette score

        Parameters:
        -----------
        max_k : int
            Maximum number of clusters to test
        """
        inertias = []
        silhouette_scores = []
        K_range = range(2, max_k + 1)

        for k in K_range:
            kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
            kmeans.fit(self.scaled_data)
            inertias.append(kmeans.inertia_)
            silhouette_scores.append(silhouette_score(self.scaled_data, kmeans.labels_))

        # Plot Elbow curve
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

        ax1.plot(K_range, inertias, 'bo-', linewidth=2, markersize=8)
        ax1.set_xlabel('Number of Clusters (K)', fontsize=12)
        ax1.set_ylabel('Inertia (Within-Cluster Sum of Squares)', fontsize=12)
        ax1.set_title('Elbow Method for Optimal K', fontsize=14, fontweight='bold')
        ax1.grid(True, alpha=0.3)

        # Plot Silhouette scores
        ax2.plot(K_range, silhouette_scores, 'go-', linewidth=2, markersize=8)
        ax2.set_xlabel('Number of Clusters (K)', fontsize=12)
        ax2.set_ylabel('Silhouette Score', fontsize=12)
        ax2.set_title('Silhouette Score for Different K Values', fontsize=14, fontweight='bold')
        ax2.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig('optimal_k_analysis.png', dpi=300, bbox_inches='tight')
        plt.show()

        optimal_k = K_range[np.argmax(silhouette_scores)]
        print(f"\nOptimal K based on Silhouette Score: {optimal_k}")
        print(f"Best Silhouette Score: {max(silhouette_scores):.4f}")

        return optimal_k

    def apply_kmeans(self, n_clusters=5):
        """
        Apply K-Means clustering

        Parameters:
        -----------
        n_clusters : int
            Number of clusters
        """
        print(f"\n{'='*60}")
        print(f"Applying K-Means Clustering with K={n_clusters}")
        print(f"{'='*60}")

        self.kmeans_model = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        self.kmeans_labels = self.kmeans_model.fit_predict(self.scaled_data)

        # Add labels to dataframe
        self.data['KMeans_Cluster'] = self.kmeans_labels

        # Calculate metrics
        silhouette = silhouette_score(self.scaled_data, self.kmeans_labels)
        davies_bouldin = davies_bouldin_score(self.scaled_data, self.kmeans_labels)
        calinski_harabasz = calinski_harabasz_score(self.scaled_data, self.kmeans_labels)

        print(f"\nK-Means Performance Metrics:")
        print(f"  Silhouette Score: {silhouette:.4f}")
        print(f"  Davies-Bouldin Index: {davies_bouldin:.4f} (lower is better)")
        print(f"  Calinski-Harabasz Score: {calinski_harabasz:.4f} (higher is better)")
        print(f"  Inertia: {self.kmeans_model.inertia_:.4f}")

        # Cluster distribution
        print(f"\nCluster Distribution:")
        cluster_counts = pd.Series(self.kmeans_labels).value_counts().sort_index()
        for cluster, count in cluster_counts.items():
            print(f"  Cluster {cluster}: {count} samples ({count/len(self.kmeans_labels)*100:.2f}%)")

        return self.kmeans_labels

    def apply_dbscan(self, eps=0.5, min_samples=5):
        """
        Apply DBSCAN clustering

        Parameters:
        -----------
        eps : float
            Maximum distance between two samples
        min_samples : int
            Minimum number of samples in a neighborhood
        """
        print(f"\n{'='*60}")
        print(f"Applying DBSCAN Clustering (eps={eps}, min_samples={min_samples})")
        print(f"{'='*60}")

        self.dbscan_model = DBSCAN(eps=eps, min_samples=min_samples)
        self.dbscan_labels = self.dbscan_model.fit_predict(self.scaled_data)

        # Add labels to dataframe
        self.data['DBSCAN_Cluster'] = self.dbscan_labels

        # Calculate metrics (excluding noise points for some metrics)
        n_clusters = len(set(self.dbscan_labels)) - (1 if -1 in self.dbscan_labels else 0)
        n_noise = list(self.dbscan_labels).count(-1)

        print(f"\nDBSCAN Results:")
        print(f"  Number of Clusters: {n_clusters}")
        print(f"  Number of Noise Points: {n_noise} ({n_noise/len(self.dbscan_labels)*100:.2f}%)")

        # Calculate metrics only if we have valid clusters
        if n_clusters > 1 and n_noise < len(self.dbscan_labels):
            # Filter out noise points for metric calculation
            mask = self.dbscan_labels != -1
            if mask.sum() > 0:
                silhouette = silhouette_score(self.scaled_data[mask], self.dbscan_labels[mask])
                davies_bouldin = davies_bouldin_score(self.scaled_data[mask], self.dbscan_labels[mask])
                calinski_harabasz = calinski_harabasz_score(self.scaled_data[mask], self.dbscan_labels[mask])

                print(f"\nDBSCAN Performance Metrics (excluding noise):")
                print(f"  Silhouette Score: {silhouette:.4f}")
                print(f"  Davies-Bouldin Index: {davies_bouldin:.4f} (lower is better)")
                print(f"  Calinski-Harabasz Score: {calinski_harabasz:.4f} (higher is better)")

        # Cluster distribution
        print(f"\nCluster Distribution:")
        cluster_counts = pd.Series(self.dbscan_labels).value_counts().sort_index()
        for cluster, count in cluster_counts.items():
            cluster_name = "Noise" if cluster == -1 else f"Cluster {cluster}"
            print(f"  {cluster_name}: {count} samples ({count/len(self.dbscan_labels)*100:.2f}%)")

        return self.dbscan_labels

    def visualize_clusters(self):
        """Visualize clustering results"""

        if len(self.features) >= 2:
            fig, axes = plt.subplots(1, 2, figsize=(16, 6))

            # K-Means visualization
            if self.kmeans_labels is not None:
                scatter1 = axes[0].scatter(self.X[:, 0], self.X[:, 1],
                                          c=self.kmeans_labels, cmap='viridis',
                                          s=100, alpha=0.6, edgecolors='black', linewidth=0.5)

                # Plot centroids
                centroids = self.scaler.inverse_transform(self.kmeans_model.cluster_centers_)
                axes[0].scatter(centroids[:, 0], centroids[:, 1],
                              marker='X', s=300, c='red',
                              edgecolors='black', linewidth=2, label='Centroids')

                axes[0].set_xlabel(self.features[0], fontsize=12)
                axes[0].set_ylabel(self.features[1], fontsize=12)
                axes[0].set_title('K-Means Clustering Results', fontsize=14, fontweight='bold')
                axes[0].legend()
                plt.colorbar(scatter1, ax=axes[0], label='Cluster')

            # DBSCAN visualization
            if self.dbscan_labels is not None:
                scatter2 = axes[1].scatter(self.X[:, 0], self.X[:, 1],
                                          c=self.dbscan_labels, cmap='plasma',
                                          s=100, alpha=0.6, edgecolors='black', linewidth=0.5)
                axes[1].set_xlabel(self.features[0], fontsize=12)
                axes[1].set_ylabel(self.features[1], fontsize=12)
                axes[1].set_title('DBSCAN Clustering Results', fontsize=14, fontweight='bold')
                plt.colorbar(scatter2, ax=axes[1], label='Cluster (-1 = Noise)')

            plt.tight_layout()
            plt.savefig('clustering_comparison.png', dpi=300, bbox_inches='tight')
            plt.show()

    def compare_algorithms(self):
        """Compare K-Means and DBSCAN results"""

        print(f"\n{'='*60}")
        print(f"CLUSTERING ALGORITHMS COMPARISON")
        print(f"{'='*60}")

        # Create comparison dataframe
        comparison_data = []

        # K-Means comparison
        if self.kmeans_labels is not None:
            n_clusters_kmeans = len(set(self.kmeans_labels))
            silhouette_kmeans = silhouette_score(self.scaled_data, self.kmeans_labels)

            comparison_data.append({
                'Algorithm': 'K-Means',
                'Number of Clusters': n_clusters_kmeans,
                'Noise Points': 0,
                'Silhouette Score': f"{silhouette_kmeans:.4f}"
            })

        # DBSCAN comparison
        if self.dbscan_labels is not None:
            n_clusters_dbscan = len(set(self.dbscan_labels)) - (1 if -1 in self.dbscan_labels else 0)
            n_noise_dbscan = list(self.dbscan_labels).count(-1)

            mask = self.dbscan_labels != -1
            if mask.sum() > 1 and n_clusters_dbscan > 1:
                silhouette_dbscan = silhouette_score(self.scaled_data[mask], self.dbscan_labels[mask])
                silhouette_str = f"{silhouette_dbscan:.4f}"
            else:
                silhouette_str = "N/A"

            comparison_data.append({
                'Algorithm': 'DBSCAN',
                'Number of Clusters': n_clusters_dbscan,
                'Noise Points': n_noise_dbscan,
                'Silhouette Score': silhouette_str
            })

        comparison_df = pd.DataFrame(comparison_data)
        print("\n", comparison_df.to_string(index=False))

        # Visualize cluster sizes
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        if self.kmeans_labels is not None:
            kmeans_counts = pd.Series(self.kmeans_labels).value_counts().sort_index()
            axes[0].bar(kmeans_counts.index, kmeans_counts.values, color='skyblue', edgecolor='black')
            axes[0].set_xlabel('Cluster', fontsize=12)
            axes[0].set_ylabel('Number of Samples', fontsize=12)
            axes[0].set_title('K-Means Cluster Distribution', fontsize=14, fontweight='bold')
            axes[0].grid(axis='y', alpha=0.3)

        if self.dbscan_labels is not None:
            dbscan_counts = pd.Series(self.dbscan_labels).value_counts().sort_index()
            colors = ['red' if x == -1 else 'lightcoral' for x in dbscan_counts.index]
            axes[1].bar(dbscan_counts.index, dbscan_counts.values, color=colors, edgecolor='black')
            axes[1].set_xlabel('Cluster (-1 = Noise)', fontsize=12)
            axes[1].set_ylabel('Number of Samples', fontsize=12)
            axes[1].set_title('DBSCAN Cluster Distribution', fontsize=14, fontweight='bold')
            axes[1].grid(axis='y', alpha=0.3)

        plt.tight_layout()
        plt.savefig('cluster_distribution.png', dpi=300, bbox_inches='tight')
        plt.show()

    def save_models(self):
        """Save trained models and scaler as pickle files"""

        # Save scaler
        with open('scaler.pkl', 'wb') as f:
            pickle.dump(self.scaler, f)
        print("[OK] Scaler saved to 'scaler.pkl'")

        # Save K-Means model
        if self.kmeans_model is not None:
            with open('kmeans_model.pkl', 'wb') as f:
                pickle.dump(self.kmeans_model, f)
            print("[OK] K-Means model saved to 'kmeans_model.pkl'")

        # Save DBSCAN model
        if self.dbscan_model is not None:
            with open('dbscan_model.pkl', 'wb') as f:
                pickle.dump(self.dbscan_model, f)
            print("[OK] DBSCAN model saved to 'dbscan_model.pkl'")

        # Save processed data
        self.data.to_csv('clustered_data.csv', index=False)
        print("[OK] Clustered data saved to 'clustered_data.csv'")

        print("\n[OK] All models and data saved successfully!")


def create_sample_dataset():
    """
    Create a sample customer dataset for clustering
    Similar to Mall Customer Segmentation Data
    """
    np.random.seed(42)
    n_samples = 200

    # Generate synthetic customer data
    data = {
        'CustomerID': range(1, n_samples + 1),
        'Gender': np.random.choice(['Male', 'Female'], n_samples),
        'Age': np.random.randint(18, 70, n_samples),
        'Annual Income (k$)': np.random.randint(15, 140, n_samples),
        'Spending Score (1-100)': np.random.randint(1, 100, n_samples)
    }

    return pd.DataFrame(data)


def main():
    """Main function to run clustering analysis"""

    print("="*60)
    print("LAB 13: CLUSTERING ANALYSIS")
    print("K-Means and DBSCAN Comparison")
    print("="*60)

    # Load or create dataset
    print("\n1. Loading Dataset...")

    try:
        # Try to load Mall_Customers.csv if available
        data = pd.read_csv('Mall_Customers.csv')
        print("[OK] Loaded Mall_Customers.csv")
    except FileNotFoundError:
        # Create sample dataset
        print("Mall_Customers.csv not found. Creating sample dataset...")
        data = create_sample_dataset()
        data.to_csv('Mall_Customers.csv', index=False)
        print("[OK] Sample dataset created and saved as 'Mall_Customers.csv'")

    print(f"\nDataset Info:")
    print(f"  Shape: {data.shape}")
    print(f"  Columns: {list(data.columns)}")
    print("\nFirst few rows:")
    print(data.head())

    # Initialize clustering analysis
    clustering = ClusteringAnalysis(data)

    # Preprocess data - using Age, Annual Income, and Spending Score
    print("\n2. Preprocessing Data...")
    features = ['Age', 'Annual Income (k$)', 'Spending Score (1-100)']
    clustering.preprocess_data(features)

    # Find optimal K
    print("\n3. Finding Optimal Number of Clusters...")
    optimal_k = clustering.find_optimal_k(max_k=10)

    # Apply K-Means
    print("\n4. Applying K-Means Clustering...")
    clustering.apply_kmeans(n_clusters=optimal_k)

    # Apply DBSCAN
    print("\n5. Applying DBSCAN Clustering...")
    clustering.apply_dbscan(eps=0.7, min_samples=5)

    # Visualize results
    print("\n6. Visualizing Results...")
    clustering.visualize_clusters()

    # Compare algorithms
    print("\n7. Comparing Algorithms...")
    clustering.compare_algorithms()

    # Save models
    print("\n8. Saving Models and Results...")
    clustering.save_models()

    print("\n" + "="*60)
    print("CLUSTERING ANALYSIS COMPLETED SUCCESSFULLY!")
    print("="*60)
    print("\nGenerated Files:")
    print("  - optimal_k_analysis.png")
    print("  - clustering_comparison.png")
    print("  - cluster_distribution.png")
    print("  - kmeans_model.pkl")
    print("  - dbscan_model.pkl")
    print("  - scaler.pkl")
    print("  - clustered_data.csv")
    print("\nNext: Run 'streamlit run streamlit_app.py' to launch the interactive dashboard")


if __name__ == "__main__":
    main()
