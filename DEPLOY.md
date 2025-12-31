# Lab 13 Clustering - Deployment Guide

## 🚀 Quick Deploy to GitHub & Streamlit

### Step 1: Initialize Git Repository

```bash
cd lab13-clustering-deployment
git init
git add .
git commit -m "Lab 13: Customer Segmentation using K-Means and DBSCAN"
git branch -M main
```

### Step 2: Push to GitHub

**Option A: Create new repo on GitHub first**
1. Go to https://github.com/new
2. Repository name: `lab13-clustering`
3. Keep it public
4. Don't initialize with README
5. Click "Create repository"

**Then run:**
```bash
git remote add origin https://github.com/YOUR_USERNAME/lab13-clustering.git
git push -u origin main
```

**Option B: Using GitHub CLI**
```bash
gh repo create lab13-clustering --public --source=. --push
```

### Step 3: Deploy to Streamlit Cloud

1. Go to https://share.streamlit.io
2. Click "New app"
3. Select your GitHub repository: `lab13-clustering`
4. Branch: `main`
5. Main file path: `streamlit_app.py`
6. Click "Deploy"

Your app will be live at:
`https://YOUR_USERNAME-lab13-clustering.streamlit.app`

### Step 4: Test Locally First (Optional)

```bash
# Install dependencies
pip install -r requirements.txt

# Run Streamlit app
streamlit run streamlit_app.py
```

Open http://localhost:8501 in your browser

## 📁 What's Included

- ✅ `streamlit_app.py` - Interactive dashboard
- ✅ `clustering_analysis.py` - Clustering implementation
- ✅ `requirements.txt` - All dependencies
- ✅ `README.md` - Full documentation
- ✅ `.gitignore` - Git ignore rules
- ✅ `*.pkl` - Pre-trained models
- ✅ `*.csv` - Dataset and results
- ✅ `*.png` - Visualizations

## 🎯 Lab Submission

After deployment, submit:
1. ✅ GitHub repository URL
2. ✅ Streamlit app URL
3. ✅ Screenshots of working app
4. ✅ This confirms .pkl files are in repo

## ✨ Done!

Everything is ready for deployment. Just run the git commands above!
