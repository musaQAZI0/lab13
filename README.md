# Lab 13: Clustering Analysis - Customer Segmentation

A comprehensive implementation of K-Means and DBSCAN clustering algorithms for customer segmentation, with an interactive Streamlit dashboard for visualization and analysis.

## Overview

This project implements two popular clustering algorithms:
- **K-Means Clustering**: Partitioning-based clustering algorithm
- **DBSCAN**: Density-based clustering algorithm with noise detection

## Features

- **Automated Cluster Analysis**: Find optimal number of clusters using Elbow Method and Silhouette Score
- **Interactive Dashboard**: Streamlit web application for real-time clustering visualization
- **Multiple Algorithms**: Compare K-Means and DBSCAN side-by-side
- **Performance Metrics**: Evaluate clustering quality with multiple metrics
- **Model Persistence**: Save and load trained models using pickle files
- **Data Export**: Download clustered results as CSV files

## Project Structure

```
.
├── clustering_analysis.py    # Main clustering implementation
├── streamlit_app.py          # Interactive Streamlit dashboard
├── requirements.txt          # Python dependencies
├── README.md                # Project documentation
├── Mall_Customers.csv       # Sample dataset (auto-generated)
├── *.pkl                    # Saved models (generated after running)
└── *.png                    # Visualization outputs (generated)
```

## Installation

### Prerequisites
- Python 3.8 or higher
- pip package manager

### Setup

1. **Clone or download this repository**

2. **Install required packages**:
```bash
pip install -r requirements.txt
```

## Usage

### 1. Run Clustering Analysis

Execute the main clustering analysis script:

```bash
python clustering_analysis.py
```

This will:
- Load or create the Mall Customers dataset
- Preprocess the data (scaling)
- Find optimal number of clusters
- Apply K-Means clustering
- Apply DBSCAN clustering
- Generate visualizations
- Save models as .pkl files
- Export results to CSV

**Generated Files**:
- `optimal_k_analysis.png` - Elbow curve and Silhouette score plots
- `clustering_comparison.png` - Side-by-side cluster visualizations
- `cluster_distribution.png` - Cluster size comparison
- `kmeans_model.pkl` - Trained K-Means model
- `dbscan_model.pkl` - Trained DBSCAN model
- `scaler.pkl` - StandardScaler for data preprocessing
- `clustered_data.csv` - Dataset with cluster labels

### 2. Launch Interactive Dashboard

Run the Streamlit application:

```bash
streamlit run streamlit_app.py
```

The dashboard will open in your browser (default: http://localhost:8501)

**Dashboard Features**:
- **Analysis Tab**: Dataset overview and statistics
- **Visualizations Tab**: Interactive cluster plots with parameter tuning
- **Metrics Tab**: Performance comparison between algorithms
- **Export Tab**: Save models and download results

## Algorithms

### K-Means Clustering

**Algorithm Steps**:
1. Initialize K centroids randomly
2. Assign each point to nearest centroid
3. Recalculate centroids as mean of assigned points
4. Repeat steps 2-3 until convergence

**Parameters**:
- `n_clusters`: Number of clusters (K)
- Optimal K determined using Elbow Method and Silhouette Score

**Advantages**:
- Fast and efficient
- Works well with spherical clusters
- Easy to interpret

**Limitations**:
- Requires pre-specifying K
- Sensitive to initial centroids
- Assumes spherical clusters

### DBSCAN (Density-Based Spatial Clustering)

**Algorithm Concept**:
- Groups points that are closely packed together
- Marks points in low-density regions as outliers

**Parameters**:
- `eps` (ε): Maximum distance between two samples
- `min_samples`: Minimum number of points to form a dense region

**Advantages**:
- Automatically determines number of clusters
- Can find arbitrarily shaped clusters
- Identifies outliers/noise

**Limitations**:
- Sensitive to parameter selection
- Struggles with varying density clusters
- Higher computational complexity

## Performance Metrics

### Silhouette Score
- **Range**: -1 to 1
- **Higher is better**: Indicates well-separated clusters
- **Interpretation**:
  - > 0.7: Strong structure
  - 0.5 - 0.7: Reasonable structure
  - < 0.5: Weak structure

### Davies-Bouldin Index
- **Range**: 0 to ∞
- **Lower is better**: Indicates compact, well-separated clusters
- **Interpretation**: Values closer to 0 indicate better clustering

### Calinski-Harabasz Score
- **Range**: 0 to ∞
- **Higher is better**: Ratio of between-cluster to within-cluster dispersion

## Dataset

The project uses the **Mall Customer Segmentation** dataset with features:
- `CustomerID`: Unique identifier
- `Gender`: Male/Female
- `Age`: Customer age
- `Annual Income (k$)`: Annual income in thousands
- `Spending Score (1-100)`: Score assigned based on behavior and spending

If the dataset is not found, a synthetic dataset is automatically generated.

## Customization

### Using Your Own Dataset

1. Replace `Mall_Customers.csv` with your dataset
2. Update feature names in `clustering_analysis.py`:
   ```python
   features = ['feature1', 'feature2', 'feature3']
   ```
3. Run the analysis script

### Adjusting Clustering Parameters

**K-Means**:
```python
clustering.apply_kmeans(n_clusters=5)
```

**DBSCAN**:
```python
clustering.apply_dbscan(eps=0.7, min_samples=5)
```

## Results Interpretation

### Customer Segments (Example)

Based on K-Means clustering (K=5):
- **Cluster 0**: Low income, low spending
- **Cluster 1**: High income, high spending (VIP customers)
- **Cluster 2**: Medium income, medium spending
- **Cluster 3**: Low income, high spending (credit users)
- **Cluster 4**: High income, low spending (potential targets)

### Business Applications

1. **Targeted Marketing**: Customize campaigns for each segment
2. **Product Recommendations**: Suggest products based on cluster behavior
3. **Resource Allocation**: Focus on high-value customer segments
4. **Churn Prevention**: Identify at-risk customer groups

## Deployment on Streamlit Cloud

### Steps to Deploy:

1. **Create GitHub Repository**:
   ```bash
   git init
   git add .
   git commit -m "Initial commit - Lab 13 Clustering"
   git branch -M main
   git remote add origin <your-repo-url>
   git push -u origin main
   ```

2. **Deploy on Streamlit Cloud**:
   - Go to [share.streamlit.io](https://share.streamlit.io)
   - Sign in with GitHub
   - Click "New app"
   - Select your repository
   - Set main file: `streamlit_app.py`
   - Click "Deploy"

3. **Your app will be live at**: `https://share.streamlit.io/[username]/[repo]/[branch]/streamlit_app.py`

## Lab Requirements Checklist

- [x] Implement K-Means clustering
- [x] Implement DBSCAN clustering
- [x] Compare both algorithms
- [x] Generate visualizations
- [x] Save models as .pkl files
- [x] Create interactive dashboard
- [x] Documentation and README
- [ ] Upload to GitHub repository
- [ ] Host on Streamlit Cloud

## Evaluation Rubric (10 Points)

### ER1 - Task Completion (3 points)
- ✅ All clustering algorithms implemented
- ✅ Program runs without errors
- ✅ All required functionality working

### ER6 - Program Output (3 points)
- ✅ Clear and accurate visualizations
- ✅ Proper labels and formatting
- ✅ Well-presented metrics

### ER8 - Q&A Understanding (4 points)
- Understanding of clustering concepts
- Knowledge of algorithm differences
- Ability to explain results

## Technologies Used

- **Python 3.x**: Programming language
- **NumPy**: Numerical computations
- **Pandas**: Data manipulation
- **Matplotlib/Seaborn**: Static visualizations
- **Plotly**: Interactive visualizations
- **Scikit-learn**: Machine learning algorithms
- **Streamlit**: Web dashboard framework

## Author

Lab 13 Implementation - Customer Segmentation using Clustering

## License

This project is for educational purposes as part of Lab 13 coursework.

## Acknowledgments

- Dataset inspired by Mall Customer Segmentation Data
- Reference: [Kaggle - Customer Clustering](https://www.kaggle.com/code/datark1/customers-clustering-k-means-dbscan-and-ap)

## Support

For issues or questions:
1. Check the documentation above
2. Review the code comments
3. Consult scikit-learn documentation
4. Ask your lab instructor

---

**Note**: Remember to upload your .pkl files to GitHub and host the Streamlit app to complete the lab requirements!
