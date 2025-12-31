@echo off
echo ============================================
echo Lab 13: GitHub Repository Initialization
echo ============================================
echo.

REM Initialize git
echo Initializing git repository...
git init
git branch -M main
echo.

REM Add all files
echo Adding files to git...
git add .
echo.

REM Show status
echo Current status:
git status --short
echo.

REM Commit
echo Creating commit...
git commit -m "Lab 13: Customer Segmentation using K-Means and DBSCAN"
echo.

echo ============================================
echo SUCCESS! Repository initialized
echo ============================================
echo.
echo Next steps:
echo 1. Create a new repository on GitHub:
echo    https://github.com/new
echo.
echo 2. Copy your repo URL, then run:
echo    git remote add origin YOUR_REPO_URL
echo    git push -u origin main
echo.
echo 3. Deploy to Streamlit:
echo    https://share.streamlit.io
echo.
pause
