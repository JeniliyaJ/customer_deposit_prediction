# Bank Term Deposit Predictor (FastAPI + Streamlit)

Predicts which bank customers are most likely to subscribe to a term deposit, using the
Portuguese bank marketing dataset (UCI). The call `duration` is deliberately **not** used
because it is only known after the call (data leakage).

## Project structure

```
bank_app/
  train_model.py   # trains the model, saves model/bank_model.pkl
  predictor.py     # model loading, input validation, prediction
  api.py           # FastAPI backend
  ui_helpers.py    # gauge / bars / CSV helpers for the UI
  app.py           # Streamlit frontend
  requirements.txt
  bank-additional-full.csv   # <- put the dataset here
```

## Run it

1. Install the packages (once):
   ```
   pip install -r requirements.txt
   ```
2. Copy `bank-additional-full.csv` into this folder, then train (about 10 seconds):
   ```
   python train_model.py
   ```
3. Start the API (terminal 1):
   ```
   python -m uvicorn api:app --reload --port 8000
   ```
   Interactive API docs: http://127.0.0.1:8000/docs
4. Start the app (terminal 2, same folder):
   ```
   python -m streamlit run app.py
   ```
   Opens at http://localhost:8501

## API endpoints

| Method | Path | What it does |
|---|---|---|
| GET | `/health` | API and model status |
| GET | `/meta` | dropdown options, test metrics, feature importance |
| POST | `/predict` | score one customer |
| POST | `/predict_batch` | score up to 5000 customers |

Example:

```
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d '{
  "age": 58, "job": "retired", "marital": "married", "education": "basic.4y",
  "default": "no", "housing": "no", "loan": "no", "contact": "cellular", "month": "oct",
  "day_of_week": "thu", "campaign": 1, "previously_contacted": 1, "previous": 1,
  "poutcome": "success", "euribor3m": 0.72, "cons_price_idx": 93.08, "cons_conf_idx": -26.9}'
```

## Notes

- Always run `train_model.py` on the same machine / environment where you run the API
  (the saved model depends on your scikit-learn version).
- The model score is a ranking score, not a literal probability (class weights are used for the
  imbalanced data). "Similar customers subscribed" shows the real historical rate for that score.
- Test results (held-out 20%): ROC-AUC ~0.81, PR-AUC ~0.49.
