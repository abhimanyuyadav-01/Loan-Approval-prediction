# Loan Eligibility Assistant (Streamlit App)

An interactive front-end for the Loan Approval Prediction model. Fill in an application, get a
prediction, and see exactly which factors drove it — the whole point of the "explainable" business
objective in the main project.

The model is **trained fresh each time the app starts** (cached after that) directly from
`data/loan_train_raw.csv`, using the same cleaning and feature engineering as
`../Notebook/Loan_Approval_Prediction.ipynb`. There's no pickled model file, so there's nothing that
can go stale or break from a library version mismatch between this environment and wherever you
deploy it.

## Files

```
App/
├── app.py               # Streamlit UI
├── model_pipeline.py     # cleaning, feature engineering, training, prediction (shared logic)
├── data/loan_train_raw.csv
├── requirements.txt
└── .streamlit/config.toml   # theme
```

## Run locally

```bash
cd App
pip install -r requirements.txt
streamlit run app.py
```
Opens at `http://localhost:8501`.

## Deploy for free — Streamlit Community Cloud

1. Push this whole repository to GitHub (public, or a private repo you can connect).
2. Go to **[share.streamlit.io](https://share.streamlit.io)** and sign in with GitHub.
3. Click **New app** → pick this repository and branch.
4. Set **Main file path** to `App/app.py`.
   (If it asks for a requirements file, it will auto-detect `App/requirements.txt`.)
5. Click **Deploy**. First build takes a minute or two; you'll get a URL like
   `https://<your-app-name>.streamlit.app`.

That's it — no server to manage, and it redeploys automatically on every push to the branch.

## Other hosting options

- **Hugging Face Spaces** (free): create a new Space → SDK: Streamlit → upload the `App/` contents
  (rename `app.py` stays the same; Spaces looks for `app.py` at the repo root, so if you go this
  route, put the Space's root at `App/`, not the whole project repo).
- **Render / Railway / a VM**: install `requirements.txt` and run
  `streamlit run app.py --server.port $PORT --server.address 0.0.0.0`.

## Notes

- This is an educational project trained on a small (614-row) public practice dataset — it's not
  wired up to any real credit bureau or underwriting system, and shouldn't be treated as one.
- If you rename or move the `Dataset/` folder relative to `App/`, update `DATA_PATH` in
  `model_pipeline.py` (or keep using the bundled `App/data/loan_train_raw.csv` copy, which is what
  the app actually reads from).
