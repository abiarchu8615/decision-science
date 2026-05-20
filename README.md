# Hybrid AI MLOps + Decision Science Streamlit App

This repository contains a Streamlit starter conversion of the original Jupyter notebook.

## Files

- `app.py` - Streamlit dashboard starter
- `notebook_export.py` - Python export of the notebook code
- `requirements.txt` - Python packages
- `.gitignore` - Files/folders to exclude from GitHub

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Push to GitHub

```bash
git init
git add .
git commit -m "Initial Streamlit conversion"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/YOUR_REPOSITORY.git
git push -u origin main
```

## Recommended next step

Move reusable code from `notebook_export.py` into smaller Python files such as:

```text
src/
  data_processing.py
  model_training.py
  decision_science.py
  optimization.py
```

Then import those functions inside `app.py`.
