"""Model loading, input validation and prediction. FastAPI illaama thaniyaa-vum test panna mudiyum."""
from __future__ import annotations

from pathlib import Path
from typing import List

import joblib
import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

MODEL_PATH = Path(__file__).resolve().parent / "model" / "bank_model.pkl"

# Model train aana column names (dots oda). API la dots use panna mudiyaadhu, so mapping.
COLUMN_MAP = {"cons_price_idx": "cons.price.idx", "cons_conf_idx": "cons.conf.idx"}
FEATURE_ORDER = ["age", "job", "marital", "education", "default", "housing", "loan", "contact",
                 "month", "day_of_week", "campaign", "previous", "poutcome", "cons.price.idx",
                 "cons.conf.idx", "euribor3m", "previously_contacted"]


class Customer(BaseModel):
    age: int = Field(ge=17, le=100, description="Customer age")
    job: str
    marital: str
    education: str
    default: str = Field(description="Has credit in default? yes / no / unknown")
    housing: str = Field(description="Has housing loan?")
    loan: str = Field(description="Has personal loan?")
    contact: str = Field(description="cellular / telephone")
    month: str = Field(description="Month of contact, e.g. may")
    day_of_week: str = Field(description="mon ... fri")
    campaign: int = Field(ge=1, le=100, description="Contacts in this campaign (incl. this call)")
    previously_contacted: int = Field(ge=0, le=1, description="1 if contacted in a previous campaign")
    previous: int = Field(ge=0, le=50, description="Contacts before this campaign")
    poutcome: str = Field(description="Outcome of previous campaign: success / failure / nonexistent")
    euribor3m: float = Field(ge=0, le=10, description="Euribor 3-month rate")
    cons_price_idx: float = Field(ge=80, le=110, description="Consumer price index")
    cons_conf_idx: float = Field(ge=-100, le=0, description="Consumer confidence index")

    model_config = {"json_schema_extra": {"example": {
        "age": 40, "job": "admin.", "marital": "married", "education": "university.degree",
        "default": "no", "housing": "yes", "loan": "no", "contact": "cellular", "month": "may",
        "day_of_week": "mon", "campaign": 2, "previously_contacted": 0, "previous": 0,
        "poutcome": "nonexistent", "euribor3m": 4.86, "cons_price_idx": 93.99, "cons_conf_idx": -40.4}}}


class Predictor:
    def __init__(self, path: Path = MODEL_PATH):
        bundle = joblib.load(path)
        self.pipeline = bundle["pipeline"]
        self.threshold = float(bundle["threshold"])
        self.meta = bundle["meta"]
        self.options = self.meta["options"]
        self.base_rate = float(self.meta["base_rate"])
        self._edges = np.asarray(self.meta["calibration"]["edges"], dtype=float)
        self._rates = np.asarray(self.meta["calibration"]["rates"], dtype=float)

    # ---------- helpers ----------
    def _validate(self, customers: List[Customer]) -> None:
        problems = []
        for i, c in enumerate(customers, start=1):
            for field, allowed in self.options.items():
                value = getattr(c, field)
                if value not in allowed:
                    problems.append(f"row {i}: '{value}' is not a valid {field} (allowed: {', '.join(allowed)})")
        if problems:
            more = f" (+{len(problems) - 5} more)" if len(problems) > 5 else ""
            raise ValueError("; ".join(problems[:5]) + more)

    @staticmethod
    def to_frame(customers: List[Customer]) -> pd.DataFrame:
        frame = pd.DataFrame([c.model_dump() for c in customers]).rename(columns=COLUMN_MAP)
        return frame[FEATURE_ORDER]

    def band(self, score: float, hist_rate: float) -> str:
        """High = threshold ku mela. Medium = threshold ku keezha, aana average vida adhigam subscribe. Low = average ku keezha."""
        if score >= self.threshold:
            return "High"
        if hist_rate >= self.base_rate:
            return "Medium"
        return "Low"

    def historical_rate(self, score: float) -> float:
        """Idhe score range la training data la nijama evlo % subscribe pannaanga."""
        idx = int(np.clip(np.searchsorted(self._edges, score, side="right") - 1, 0, len(self._rates) - 1))
        return float(self._rates[idx])

    # ---------- main ----------
    def predict(self, customers: List[Customer]) -> List[dict]:
        self._validate(customers)
        scores = self.pipeline.predict_proba(self.to_frame(customers))[:, 1]
        results = []
        for s in scores:
            s = float(s)
            hist = self.historical_rate(s)
            results.append({
                "score": round(s, 4),
                "will_subscribe": bool(s >= self.threshold),
                "threshold": round(self.threshold, 4),
                "priority": self.band(s, hist),
                "similar_customers_subscribed": round(hist, 4),
                "base_rate": round(self.base_rate, 4),
                "lift": round(hist / self.base_rate, 2) if self.base_rate else None,
            })
        return results
