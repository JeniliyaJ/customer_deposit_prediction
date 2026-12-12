# Term Deposit Predictor

A machine learning web application and REST API that ranks bank customers by their likelihood of subscribing to a term deposit before a phone campaign call is made, built with a tuned **HistGradientBoosting** classifier, **FastAPI**, and **Streamlit**.

**Live Streamlit App:** https://customerdepositprediction-oh88htqd4tyspstsu3enyr.streamlit.app/  
**Live FastAPI Backend:** https://customer-deposit-prediction.onrender.com

## Overview

Outbound telemarketing campaigns face high call volume and low conversion rates. This project helps prioritize outreach by scoring customer profiles and campaign context without data leakage (excluding post-call `duration` and converting `pdays` into a prior-contact indicator).

### Key Highlights
* **Dataset:** UCI Bank Marketing (`bank-additional-full.csv`, **41,176** customer records analysed after cleaning/deduplication; **~11%** overall subscription rate).
* **Model Performance:** **ROC-AUC 0.812**, **PR-AUC 0.487**, with **51%** subscription rate in the top 10% score group (**4.5x** lift over baseline).
* **Single & Batch Scoring:** Predict individual leads with preset profiles (`Strong lead`, `Student`, `Cold lead`) and what-if month/contact comparisons, or upload a CSV for bulk ranking and download.
* **Model Insights:** Inspect ROC-AUC, PR-AUC, precision, recall, permutation feature importance, decile lift, and threshold trade-offs.

## Project Structure

```text
customer_deposit_prediction/
├── api.py                      # FastAPI backend (/meta, /predict, /predict_batch)
├── app.py                      # Streamlit frontend application
├── ui_helpers.py               # UI components, presets, formatting, and CSV helpers
├── predictor.py                # Model loading and inference logic
├── train_model.py              # Model training, evaluation, and artifact generation
├── best_bank_model.pkl         # Serialized trained model artifact
├── bank-additional-full.csv    # Bank marketing dataset
├── customer_deposit_pred.ipynb # Exploratory analysis and experimentation notebook
├── requirements.txt            # Python dependencies
└── .streamlit/config.toml      # Streamlit theme and configuration
