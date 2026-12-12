"""UI helper functions (Streamlit import illa, so thaniyaa test panna mudiyum)."""
from __future__ import annotations

import io
import math
import re

import pandas as pd

DEFAULT_API_URL = "http://127.0.0.1:8000"
MAX_BATCH_ROWS = 5000

PRESETS = {
    "strong": {
        "w_age": 65,
        "w_job": "retired",
        "w_marital": "married",
        "w_education": "university.degree",
        "w_default": "no",
        "w_housing": "yes",
        "w_loan": "no",
        "w_contact": "cellular",
        "w_month": "oct",
        "w_day": "tue",
        "w_campaign": 1,
        "w_prevcontact": True,
        "w_previous": 2,
        "w_poutcome": "success",
        "w_euribor": 0.985,
        "w_cpi": 94.601,
        "w_cci": -49.5,
    },
    "student": {
        "w_age": 22,
        "w_job": "student",
        "w_marital": "single",
        "w_education": "university.degree",
        "w_default": "no",
        "w_housing": "no",
        "w_loan": "no",
        "w_contact": "cellular",
        "w_month": "may",
        "w_day": "thu",
        "w_campaign": 1,
        "w_prevcontact": False,
        "w_previous": 0,
        "w_poutcome": "nonexistent",
        "w_euribor": 1.299,
        "w_cpi": 92.893,
        "w_cci": -46.2,
    },
    "cold": {
        "w_age": 38,
        "w_job": "blue-collar",
        "w_marital": "married",
        "w_education": "basic.9y",
        "w_default": "no",
        "w_housing": "yes",
        "w_loan": "yes",
        "w_contact": "telephone",
        "w_month": "may",
        "w_day": "mon",
        "w_campaign": 6,
        "w_prevcontact": False,
        "w_previous": 0,
        "w_poutcome": "nonexistent",
        "w_euribor": 4.857,
        "w_cpi": 93.994,
        "w_cci": -36.4,
    },
}

BAND_STYLE = {
    "High": ("#0a8f3c", "High priority"),
    "Medium": ("#d98e00", "Medium priority"),
    "Low": ("#7a869a", "Low priority"),
}

REQUIRED_COLUMNS = ["age", "job", "marital", "education", "default", "housing", "loan", "contact",
                    "month", "day_of_week", "campaign", "previous", "poutcome", "euribor3m",
                    "cons_price_idx", "cons_conf_idx", "previously_contacted"]
INT_COLUMNS = ["age", "campaign", "previous", "previously_contacted"]
FLOAT_COLUMNS = ["euribor3m", "cons_price_idx", "cons_conf_idx"]


def pct(x: float, digits: int = 1) -> str:
    return f"{x * 100:.{digits}f}%"


def gauge_svg(score: float, threshold: float, color: str) -> str:
    """Semicircle gauge. Marker = decision threshold."""
    r, cx, cy = 90, 110, 110
    length = math.pi * r
    filled = max(0.0, min(1.0, score)) * length
    ang = math.pi * (1 - max(0.0, min(1.0, threshold)))
    x1, y1 = cx + (r - 13) * math.cos(ang), cy - (r - 13) * math.sin(ang)
    x2, y2 = cx + (r + 11) * math.cos(ang), cy - (r + 11) * math.sin(ang)
    arc = f"M {cx - r} {cy} A {r} {r} 0 0 1 {cx + r} {cy}"
    return (
        '<svg viewBox="0 0 220 140" width="100%" style="max-width:300px;display:block;margin:0 auto">'
        f'<path d="{arc}" fill="none" stroke="rgba(128,128,128,0.25)" stroke-width="16" stroke-linecap="round"/>'
        f'<path class="gauge-fill" style="--len:{length:.2f};--filled:{filled:.2f}" d="{arc}" fill="none" '
        f'stroke="{color}" stroke-width="16" stroke-linecap="round" '
        f'stroke-dasharray="{filled:.2f} {length:.2f}"/>'
        f'<line x1="{x1:.2f}" y1="{y1:.2f}" x2="{x2:.2f}" y2="{y2:.2f}" stroke="currentColor" stroke-width="2.5"/>'
        f'<text x="{cx}" y="{cy - 16}" text-anchor="middle" font-size="38" font-weight="700" fill="currentColor">'
        f'{score * 100:.0f}</text>'
        f'<text x="{cx}" y="{cy + 4}" text-anchor="middle" font-size="11" fill="currentColor" opacity="0.65">'
        'MODEL SCORE (0-100)</text>'
        f'<text x="{cx}" y="{cy + 20}" text-anchor="middle" font-size="10" fill="currentColor" opacity="0.55">'
        f'| marker = decision threshold ({threshold * 100:.0f})</text>'
        '</svg>'
    )


def html_bars(items, fmt="{:.3f}", color="#257de0", highlight=None, highlight_color="#f47230") -> str:
    """Horizontal bar list. items = [(label, value), ...]. No JS / no extra libs."""
    items = list(items)
    if not items:
        return ""
    top = max(v for _, v in items) or 1.0
    rows = []
    for label, value in items:
        width = max(0.0, value) / top * 100
        c = highlight_color if highlight and label in highlight else color
        rows.append(
            '<div style="display:flex;align-items:center;gap:10px;margin:6px 0">'
            f'<div style="width:150px;font-size:0.85rem;opacity:0.85;text-align:right">{label}</div>'
            '<div style="flex:1;background:rgba(128,128,128,0.15);border-radius:6px;height:16px">'
            f'<div style="width:{width:.1f}%;background:{c};height:16px;border-radius:6px"></div></div>'
            f'<div style="width:64px;font-size:0.85rem;font-variant-numeric:tabular-nums">{fmt.format(value)}</div>'
            '</div>'
        )
    return "".join(rows)


def recommendation(result: dict) -> str:
    band = result["priority"]
    hist, base, lift = result["similar_customers_subscribed"], result["base_rate"], result["lift"]
    facts = (f"In the training data, customers with a similar score subscribed **{pct(hist)}** of the time "
             f"(average customer: {pct(base)}), about **{lift:.1f}x** the average.")
    if band == "High":
        return "Strong lead. " + facts + " Worth prioritising for a call."
    if band == "Medium":
        return "Moderate potential. " + facts + " Call if capacity allows."
    return "Low priority. " + facts + " Better to focus calls on higher-scoring customers first."


def sample_template() -> pd.DataFrame:
    return pd.DataFrame([
        {"age": 35, "job": "admin.", "marital": "single", "education": "university.degree", "default": "no",
         "housing": "yes", "loan": "no", "contact": "cellular", "month": "may", "day_of_week": "mon",
         "campaign": 1, "previous": 0, "poutcome": "nonexistent", "euribor3m": 4.86,
         "cons_price_idx": 93.99, "cons_conf_idx": -36.4, "previously_contacted": 0},
        {"age": 58, "job": "retired", "marital": "married", "education": "basic.4y", "default": "no",
         "housing": "no", "loan": "no", "contact": "cellular", "month": "oct", "day_of_week": "thu",
         "campaign": 1, "previous": 1, "poutcome": "success", "euribor3m": 0.72,
         "cons_price_idx": 93.08, "cons_conf_idx": -26.9, "previously_contacted": 1},
        {"age": 29, "job": "student", "marital": "single", "education": "high.school", "default": "no",
         "housing": "no", "loan": "no", "contact": "telephone", "month": "jul", "day_of_week": "wed",
         "campaign": 3, "previous": 0, "poutcome": "nonexistent", "euribor3m": 4.96,
         "cons_price_idx": 93.92, "cons_conf_idx": -42.7, "previously_contacted": 0},
    ])


def read_uploaded_csv(file) -> pd.DataFrame:
    """Comma / semicolon rendum handle pannum (UCI file la ';' irukku)."""
    raw = file.read() if hasattr(file, "read") else file
    if isinstance(raw, str):
        raw = raw.encode("utf-8")
    df = pd.read_csv(io.BytesIO(raw), sep=None, engine="python")
    if df.shape[1] == 1:
        df = pd.read_csv(io.BytesIO(raw), sep=";")
    return df


def csv_to_records(df: pd.DataFrame):
    """Returns (records, clean_df, error_message, note). UCI format (pdays, cons.price.idx...) um work aagum."""
    d = df.copy()
    d.columns = [str(c).strip().strip('"').replace(".", "_") for c in d.columns]
    if "previously_contacted" not in d.columns and "pdays" in d.columns:
        d["previously_contacted"] = (pd.to_numeric(d["pdays"], errors="coerce") != 999).astype(int)

    missing = [c for c in REQUIRED_COLUMNS if c not in d.columns]
    if missing:
        return [], None, "Missing columns: " + ", ".join(missing), None

    d = d[REQUIRED_COLUMNS].copy()
    before = len(d)
    for c in REQUIRED_COLUMNS:
        if c in INT_COLUMNS + FLOAT_COLUMNS:
            d[c] = pd.to_numeric(d[c], errors="coerce")
        else:
            d[c] = d[c].astype(str).str.strip().str.strip('"')
    d = d.dropna().reset_index(drop=True)
    if d.empty:
        return [], None, "No valid rows found after cleaning.", None

    d[INT_COLUMNS] = d[INT_COLUMNS].astype(int)
    d[FLOAT_COLUMNS] = d[FLOAT_COLUMNS].astype(float)

    notes = []
    if len(d) < before:
        notes.append(f"{before - len(d)} rows with missing/invalid values were skipped.")
    if len(d) > MAX_BATCH_ROWS:
        notes.append(f"Only the first {MAX_BATCH_ROWS:,} rows are scored.")
        d = d.head(MAX_BATCH_ROWS).copy()
    return d.to_dict("records"), d, None, " ".join(notes) or None


# ====================================================================== UI v2 additions


def chips(items, soft=False) -> str:
    cls = "chip chip-soft" if soft else "chip"
    return '<div class="chips">' + "".join(f'<span class="{cls}">{i}</span>' for i in items) + "</div>"


def hero_html(meta=None) -> str:
    row = ""
    if meta:
        m = meta["metrics"]
        row = chips([f"ROC-AUC {m['roc_auc']}", f"{meta['rows']:,} customers",
                     f"{pct(meta['base_rate'], 0)} subscribe rate", "FastAPI + Streamlit"])
    return ('<div class="hero fade"><h1>🏦 Term Deposit Predictor</h1>'
            '<p>Find out which bank customers are most likely to subscribe to a term deposit, '
            'before the phone call is made.</p>' + row + '</div>')


def side_model_card(meta) -> str:
    m = meta["metrics"]
    return ('<div class="card"><div style="font-weight:700;font-size:1.02rem">' + meta["model_name"] + '</div>'
            f'<div class="small" style="margin:2px 0 8px 0">Trained on {meta["rows"]:,} customers</div>'
            + chips([f"ROC-AUC {m['roc_auc']}", f"PR-AUC {m['pr_auc']}", f"Threshold {meta['threshold'] * 100:.0f}"], soft=True)
            + '</div>')


def profile_chips(payload: dict) -> str:
    items = [f"{payload['age']} yrs", payload["job"], payload["marital"], payload["education"],
             payload["contact"], payload["month"].title(),
             "previously contacted" if payload["previously_contacted"] else "new contact"]
    return chips(items, soft=True)


def callout(text_md: str, color: str) -> str:
    body = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text_md)
    return f'<div class="callout fade" style="border-left-color:{color}">{body}</div>'


def whatif_variants(payload: dict, months, contacts, month_economy=None):
    """Same customer, only month (and contact type) changed.
    month_economy irundha, ovvoru month ku adhoda typical economic indicators use aagum (month and economy connected)."""
    rows = []
    for m in months:
        row = {**payload, "month": m}
        if month_economy and m in month_economy:
            row.update(month_economy[m])
        rows.append(row)
    rows += [{**payload, "contact": c} for c in contacts]
    return rows


# ====================================================================== One-click example customers
# Keys = Streamlit widget keys used in app.py
PRESETS = {
    "strong": {"w_age": 58, "w_job": "retired", "w_marital": "married", "w_education": "basic.4y",
               "w_default": "no", "w_housing": "no", "w_loan": "no", "w_contact": "cellular", "w_month": "oct",
               "w_day": "thu", "w_campaign": 1, "w_prevcontact": True, "w_previous": 1, "w_poutcome": "success",
               "w_euribor": 0.72, "w_cpi": 93.08, "w_cci": -26.9},
    "student": {"w_age": 24, "w_job": "student", "w_marital": "single", "w_education": "high.school",
                "w_default": "no", "w_housing": "no", "w_loan": "no", "w_contact": "cellular", "w_month": "mar",
                "w_day": "tue", "w_campaign": 1, "w_prevcontact": False, "w_previous": 0, "w_poutcome": "nonexistent",
                "w_euribor": 1.4, "w_cpi": 92.84, "w_cci": -50.0},
    "cold": {"w_age": 45, "w_job": "blue-collar", "w_marital": "married", "w_education": "basic.9y",
             "w_default": "unknown", "w_housing": "yes", "w_loan": "yes", "w_contact": "telephone", "w_month": "may",
             "w_day": "mon", "w_campaign": 6, "w_prevcontact": False, "w_previous": 0, "w_poutcome": "nonexistent",
             "w_euribor": 4.86, "w_cpi": 93.99, "w_cci": -36.4},
}