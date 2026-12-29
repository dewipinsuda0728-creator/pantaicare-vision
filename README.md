# PantaiCare Kuantan (Streamlit Cloud deploy)

This folder is a **deploy-ready slim copy** of the PantaiCare Kuantan project. It contains only what the Streamlit prototype needs:

- `03_Implementation/web_app/app.py` — Streamlit app (main file)
- `03_Implementation/Supporting_Scripts/enhancement.py`, `metrics.py` — algorithms
- `02_Dataset/` — sample coastal images (20 benchmark + 14 litter) + manifests
- `04_Results/Evaluation_Tables/` and selected `Performance_Charts/` — pre-computed results shown in the app
- `03_Implementation/models/yolo_taco_v2_s640.pt` — bundled YOLO11s TACO weights (optional detection demo)
- `requirements.txt` — dependencies for Streamlit Community Cloud

## Deploy to a permanent public URL (Streamlit Community Cloud)

This gives a URL like `https://pantaicare-vision.streamlit.app` that works even when your laptop is off.

### 1. Create a free GitHub account (if needed)
- Go to https://github.com and sign up (free).

### 2. Create a new GitHub repository
- Click **New repository**.
- Name it something like `pantaicare-vision` (public is fine).
- Do **not** add a README/license from GitHub (this folder already has files).
- Click **Create repository**.

### 3. Upload this folder to the repo
Easiest (web): on the new repo page click **uploading an existing file**, then drag the *contents* of this folder (or the whole folder) into GitHub and commit.

Or with Git (if installed):
```bash
git init
git add .
git commit -m "PantaiCare Kuantan Streamlit app"
git branch -M main
git remote add origin https://github.com/<YOUR-USERNAME>/pantaicare-vision.git
git push -u origin main
```

### 4. Deploy on Streamlit Community Cloud
- Go to https://share.streamlit.io and sign in with GitHub.
- Click **Create app** (or “New app”).
- Select your repo (`<YOUR-USERNAME>/pantaicare-vision`), branch `main`.
- Set **Main file path** to:
  ```
  03_Implementation/web_app/app.py
  ```
- Click **Deploy**.

Streamlit will install `requirements.txt` and start the app. When it finishes, you’ll get a permanent public URL like:
`https://pantaicare-vision.streamlit.app` (the exact name depends on what you choose).

## Run locally (optional)
```bash
pip install -r requirements.txt
streamlit run 03_Implementation/web_app/app.py
```
Then open http://localhost:8501.

## Notes
- The app runs fully from files in this repo (no external data download at runtime).
- YOLO detection is optional in the UI; the bundled weights are included.
- This is a slim deploy copy. The full submission (report, notebook, pitch video, all enhanced/detection outputs) is in the main `PantaiCare_Vision` submission folder/zip.

