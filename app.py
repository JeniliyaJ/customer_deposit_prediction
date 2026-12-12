"""
Streamlit frontend (FastAPI backend ku pesum).

Terminal 1:  python -m uvicorn api:app --reload --port 8000
Terminal 2:  python -m streamlit run app.py
"""
import requests
import pandas as pd
import streamlit as st

from ui_helpers import (BAND_STYLE, DEFAULT_API_URL, PRESETS, callout, chips, csv_to_records, gauge_svg,
                        hero_html, html_bars, pct, profile_chips, read_uploaded_csv, recommendation,
                        sample_template, side_model_card, whatif_variants)

try:
    _default_url = st.secrets.get("API_URL", DEFAULT_API_URL)
except Exception:
    _default_url = DEFAULT_API_URL

st.set_page_config(page_title="Term Deposit Predictor", page_icon="🏦", layout="wide")

st.markdown("""
<style>
/* ---------- page ---------- */
.stApp {background-image: radial-gradient(circle at 6% 0%, rgba(37,125,224,0.16), transparent 40%),
                          radial-gradient(circle at 96% 8%, rgba(244,114,48,0.13), transparent 36%);}
.block-container {padding-top: 1.2rem; max-width: 1200px;}
section[data-testid="stSidebar"] {border-right: 1px solid rgba(128,128,128,0.22);}
@keyframes fadeUp {from {opacity: 0; transform: translateY(12px);} to {opacity: 1; transform: none;}}
@keyframes fillGauge {from {stroke-dasharray: 0 var(--len);} to {stroke-dasharray: var(--filled) var(--len);}}
.fade {animation: fadeUp .6s ease both;}
.gauge-fill {animation: fillGauge 1.2s ease-out both;}

/* ---------- hero ---------- */
.hero {position: relative; overflow: hidden; background: linear-gradient(120deg, #0b3d91 0%, #257de0 55%, #f47230 140%);
       border-radius: 24px; padding: 34px 40px 28px 40px; color: #fff; margin-bottom: 18px;
       box-shadow: 0 14px 40px rgba(37,125,224,0.30);}
.hero::before {content: ""; position: absolute; right: -70px; top: -90px; width: 320px; height: 320px;
               border-radius: 50%; background: rgba(255,255,255,0.10);}
.hero::after {content: ""; position: absolute; right: 150px; bottom: -120px; width: 240px; height: 240px;
              border-radius: 50%; background: rgba(255,255,255,0.07);}
.hero > * {position: relative; z-index: 1;}
.hero h1 {color: #fff; margin: 0 0 8px 0; font-size: 2.5rem; font-weight: 800; letter-spacing: -0.02em;}
.hero p {color: rgba(255,255,255,0.93); margin: 0 0 16px 0; font-size: 1.08rem; max-width: 700px;}
.chips {display: flex; flex-wrap: wrap; gap: 8px;}
.chip {display: inline-block; padding: 5px 14px; border-radius: 999px; font-size: 0.82rem; font-weight: 600;
       background: rgba(255,255,255,0.18); border: 1px solid rgba(255,255,255,0.38); color: #fff;}
.chip-soft {background: rgba(37,125,224,0.14); border: 1px solid rgba(37,125,224,0.35); color: inherit;}

/* ---------- cards ---------- */
.card {background: rgba(128,128,128,0.09); border: 1px solid rgba(128,128,128,0.24);
       border-radius: 20px; padding: 20px 22px; margin-bottom: 12px;}
.kpi {background: rgba(128,128,128,0.09); border: 1px solid rgba(128,128,128,0.24);
      border-radius: 18px; padding: 18px 14px; text-align: center; transition: transform .18s ease, box-shadow .18s ease;}
.kpi:hover {transform: translateY(-4px); box-shadow: 0 10px 24px rgba(37,125,224,0.22);}
.kpi .v {display: inline-block; font-size: 2rem; font-weight: 800; line-height: 1.15;
         background: linear-gradient(120deg, #4da3ff, #ff8a4c); -webkit-background-clip: text;
         -webkit-text-fill-color: transparent; background-clip: text;}
.kpi .l {font-size: 0.74rem; opacity: 0.75; text-transform: uppercase; letter-spacing: .06em; margin-top: 5px;}
.badge {display: inline-block; padding: 6px 18px; border-radius: 999px; color: #fff; font-weight: 700; font-size: 0.95rem;}
.callout {border-left: 6px solid #257de0; background: rgba(128,128,128,0.09); padding: 16px 22px;
          border-radius: 16px; margin: 12px 0; font-size: 1.0rem; line-height: 1.55;}
.small {font-size: 0.82rem; opacity: 0.7;}
.section {font-size: 1.3rem; font-weight: 800; margin: 24px 0 10px 0; letter-spacing: -0.01em;}
.footer {text-align: center; opacity: 0.6; font-size: 0.82rem; margin: 40px 0 10px 0;}

/* ---------- tabs (pill style) ---------- */
div[data-baseweb="tab-list"] {gap: 10px; border-bottom: none;}
div[data-baseweb="tab-highlight"], div[data-baseweb="tab-border"] {display: none;}
button[role="tab"] {background: rgba(128,128,128,0.12); border-radius: 14px; padding: 10px 22px; height: auto;}
button[role="tab"] p {font-size: 1.05rem; font-weight: 700;}
button[role="tab"][aria-selected="true"] {background: linear-gradient(120deg, #257de0, #f47230);}
button[role="tab"][aria-selected="true"] p {color: #fff !important;}

/* ---------- buttons ---------- */
div[data-testid="stFormSubmitButton"] button, div[data-testid="stButton"] button {
    background: linear-gradient(120deg, #257de0, #f47230); border: none; border-radius: 14px;
    padding: 0.7rem 1.5rem; font-weight: 800; transition: all .15s ease;
    box-shadow: 0 8px 20px rgba(37,125,224,0.32);}
div[data-testid="stFormSubmitButton"] button {width: 100%; font-size: 1.12rem; padding: 0.85rem 1.5rem;}
div[data-testid="stFormSubmitButton"] button p, div[data-testid="stButton"] button p {color: #fff !important;}
div[data-testid="stFormSubmitButton"] button:hover, div[data-testid="stButton"] button:hover {
    filter: brightness(1.08); transform: translateY(-2px);}
/* example buttons = subtle */
[class*="st-key-pre_"] button {background: rgba(128,128,128,0.14); box-shadow: none; border: 1px solid rgba(128,128,128,0.30);
                               width: 100%;}
[class*="st-key-pre_"] button p {color: inherit !important; font-weight: 700;}

/* ---------- inputs / containers ---------- */
div[data-testid="stForm"] {border-radius: 22px; border: 1px solid rgba(128,128,128,0.28); padding: 1.2rem;}
div[data-testid="stVerticalBlockBorderWrapper"] {border-radius: 18px;}
[data-testid="stFileUploaderDropzone"] {border: 2px dashed rgba(37,125,224,0.6); border-radius: 20px;
                                        background: rgba(37,125,224,0.06);}
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------- API helpers
@st.cache_data(ttl=120, show_spinner=False)
def fetch_meta(base_url: str) -> dict:
    r = requests.get(f"{base_url}/meta", timeout=5)
    r.raise_for_status()
    return r.json()


def api_post(base_url: str, path: str, payload: dict):
    try:
        r = requests.post(f"{base_url}{path}", json=payload, timeout=90)
    except requests.RequestException as exc:
        return None, f"Could not reach the API: {exc}"
    if r.status_code != 200:
        try:
            detail = r.json().get("detail", r.text)
        except ValueError:
            detail = r.text
        return None, f"API error {r.status_code}: {detail}"
    return r.json(), None


def pick(options, *preferred):
    for p in preferred:
        if p in options:
            return p
    return options[0]


def kpi(value, label):
    return f'<div class="kpi"><div class="v">{value}</div><div class="l">{label}</div></div>'


def apply_preset(name):
    st.session_state.update(PRESETS[name])


# ---------------------------------------------------------------- Sidebar + connection
with st.sidebar:
    st.markdown("### ⚙️ Connection")
    api_url = st.text_input("FastAPI URL", value=_default_url).strip().rstrip("/")
meta, api_error = None, None
try:
    meta = fetch_meta(api_url)
except Exception as exc:  # noqa: BLE001
    api_error = str(exc)

st.markdown(hero_html(meta), unsafe_allow_html=True)

if meta is None:
    with st.sidebar:
        st.error("API offline")
    st.error("The prediction API is not reachable.")
    st.markdown(
        "Start it in a **separate terminal** (inside the project folder), then refresh this page:\n\n"
        "```\npython train_model.py\npython -m uvicorn api:app --reload --port 8000\n```\n"
        f"<span class='small'>Details: {api_error}</span>",
        unsafe_allow_html=True,
    )
    st.stop()

opts, rngs, metrics = meta["options"], meta["ranges"], meta["metrics"]
threshold, base_rate = meta["threshold"], meta["base_rate"]
rates = meta["calibration"]["rates"]

with st.sidebar:
    st.success("API connected")
    st.markdown("### 🤖 Model")
    st.markdown(side_model_card(meta), unsafe_allow_html=True)
    st.markdown("### ℹ️ Good to know")
    st.caption(
        "The call duration is **not** used: it is only known after the call ends, "
        "so using it would be data leakage. The model score is a ranking score, not a literal probability. "
        "Use the 'similar customers subscribed' figure to see real historical rates."
    )

# KPI strip
k1, k2, k3, k4 = st.columns(4)
k1.markdown(kpi(f"{meta['rows']:,}", "Customers analysed"), unsafe_allow_html=True)
k2.markdown(kpi(pct(base_rate, 0), "Overall subscribe rate"), unsafe_allow_html=True)
k3.markdown(kpi(f"{rates[-1] * 100:.0f}%", "Subscribe rate in top 10% of scores"), unsafe_allow_html=True)
k4.markdown(kpi(f"{rates[-1] / base_rate:.1f}x", "Lift in the top 10%"), unsafe_allow_html=True)
st.markdown("")

# widget defaults (session_state), so presets can overwrite them
DEFAULTS = {
    "w_age": 40, "w_job": pick(opts["job"], "admin."), "w_marital": pick(opts["marital"], "married"),
    "w_education": pick(opts["education"], "university.degree"), "w_default": pick(opts["default"], "no"),
    "w_housing": pick(opts["housing"], "yes"), "w_loan": pick(opts["loan"], "no"),
    "w_contact": pick(opts["contact"], "cellular"), "w_month": pick(opts["month"], "may"),
    "w_day": opts["day_of_week"][0], "w_campaign": 2, "w_prevcontact": False, "w_previous": 0,
    "w_poutcome": pick(opts["poutcome"], "nonexistent"),
    "w_euribor": float(rngs["euribor3m"]["median"]), "w_cpi": float(rngs["cons_price_idx"]["median"]),
    "w_cci": float(rngs["cons_conf_idx"]["median"]),
}
for _k, _v in DEFAULTS.items():
    st.session_state.setdefault(_k, _v)

tab_predict, tab_batch, tab_insights = st.tabs(["🔮 Predict a customer", "📂 Score a CSV", "📊 Model insights"])

# ---------------------------------------------------------------- Tab 1: single prediction
with tab_predict:
    st.markdown('<div class="section">⚡ Try an example customer</div>', unsafe_allow_html=True)
    p1, p2, p3 = st.columns(3)
    p1.button("🌟 Strong lead (retired, repeat client)", key="pre_strong", on_click=apply_preset, args=("strong",))
    p2.button("🎓 Student", key="pre_student", on_click=apply_preset, args=("student",))
    p3.button("🧊 Cold lead (many calls, loans)", key="pre_cold", on_click=apply_preset, args=("cold",))

    st.markdown('<div class="section">📝 Customer details</div>', unsafe_allow_html=True)
    with st.form("customer_form"):
        left, right = st.columns([1, 1])
        with left:
            with st.container(border=True):
                st.markdown("##### 👤 Customer")
                st.slider("Age", 17, 100, key="w_age")
                a, b = st.columns(2)
                a.selectbox("Job", opts["job"], key="w_job")
                b.selectbox("Marital status", opts["marital"], key="w_marital")
                st.selectbox("Education", opts["education"], key="w_education")
            with st.container(border=True):
                st.markdown("##### 💳 Finances")
                st.radio("Credit in default?", opts["default"], key="w_default", horizontal=True)
                st.radio("Housing loan?", opts["housing"], key="w_housing", horizontal=True)
                st.radio("Personal loan?", opts["loan"], key="w_loan", horizontal=True)
        with right:
            with st.container(border=True):
                st.markdown("##### 📞 This campaign")
                st.radio("Contact type", opts["contact"], key="w_contact", horizontal=True)
                st.select_slider("Month of contact", options=opts["month"], key="w_month")
                st.radio("Day of week", opts["day_of_week"], key="w_day", horizontal=True)
                st.slider("Contacts in this campaign", 1, 30, key="w_campaign")
            with st.container(border=True):
                st.markdown("##### 🕘 Previous campaigns")
                st.checkbox("Contacted in a previous campaign", key="w_prevcontact")
                st.slider("Contacts before this campaign", 0, 10, key="w_previous")
                st.radio("Previous campaign outcome", opts["poutcome"], key="w_poutcome", horizontal=True)

        with st.expander("📈 Economic indicators (defaults = typical values)"):
            e1, e2, e3 = st.columns(3)
            e1.slider("Euribor 3-month rate (%)", float(rngs["euribor3m"]["min"]), float(rngs["euribor3m"]["max"]),
                      step=0.01, key="w_euribor")
            e2.slider("Consumer price index", float(rngs["cons_price_idx"]["min"]), float(rngs["cons_price_idx"]["max"]),
                      step=0.01, key="w_cpi")
            e3.slider("Consumer confidence index", float(rngs["cons_conf_idx"]["min"]),
                      float(rngs["cons_conf_idx"]["max"]), step=0.1, key="w_cci")

        submitted = st.form_submit_button("🔮 Predict subscription likelihood")

    if submitted:
        s = st.session_state
        payload = {
            "age": int(s["w_age"]), "job": s["w_job"], "marital": s["w_marital"], "education": s["w_education"],
            "default": s["w_default"], "housing": s["w_housing"], "loan": s["w_loan"], "contact": s["w_contact"],
            "month": s["w_month"], "day_of_week": s["w_day"], "campaign": int(s["w_campaign"]),
            "previously_contacted": int(bool(s["w_prevcontact"])), "previous": int(s["w_previous"]),
            "poutcome": s["w_poutcome"], "euribor3m": float(s["w_euribor"]),
            "cons_price_idx": float(s["w_cpi"]), "cons_conf_idx": float(s["w_cci"]),
        }
        with st.spinner("Scoring..."):
            result, error = api_post(api_url, "/predict", payload)
            whatif = None
            if not error:
                # Same customer, only the contact month / contact type changed (one batch call)
                variants = whatif_variants(payload, opts["month"], opts["contact"], meta.get("month_economy"))
                data, werr = api_post(api_url, "/predict_batch", {"customers": variants})
                if not werr:
                    scores = [r["score"] for r in data["results"]]
                    n_m = len(opts["month"])
                    whatif = {"months": list(zip(opts["month"], scores[:n_m])),
                              "contacts": list(zip(opts["contact"], scores[n_m:]))}
        if error:
            st.session_state.pop("single_result", None)
            st.error(error)
        else:
            st.session_state["single_result"] = (result, payload, whatif)

    if "single_result" in st.session_state:
        result, payload, whatif = st.session_state["single_result"]
        color, label = BAND_STYLE[result["priority"]]
        verdict = "Likely to subscribe" if result["will_subscribe"] else "Unlikely to subscribe"

        st.markdown('<div class="section">🎯 Result</div>', unsafe_allow_html=True)
        st.markdown(profile_chips(payload), unsafe_allow_html=True)
        st.markdown("")
        left, right = st.columns([1, 1.3])
        with left:
            st.markdown(
                '<div class="card fade">'
                + gauge_svg(result["score"], result["threshold"], color)
                + f'<div style="text-align:center;margin-top:8px"><span class="badge" style="background:{color}">'
                  f'{label}</span></div>'
                + f'<div style="text-align:center;margin-top:10px;font-size:1.2rem;font-weight:800">{verdict}</div>'
                + '</div>',
                unsafe_allow_html=True,
            )
        with right:
            r1, r2, r3 = st.columns(3)
            r1.markdown(kpi(pct(result["similar_customers_subscribed"], 0), "Similar customers subscribed"),
                        unsafe_allow_html=True)
            r2.markdown(kpi(f"{result['lift']:.1f}x", "Vs average customer"), unsafe_allow_html=True)
            r3.markdown(kpi(pct(result["base_rate"], 0), "Overall subscribe rate"), unsafe_allow_html=True)
            st.markdown(callout(recommendation(result), color), unsafe_allow_html=True)
            st.caption("Estimates are based on historical data and are not guarantees.")

        if whatif:
            st.markdown('<div class="section">🗓️ How does the contact month change the score?</div>',
                        unsafe_allow_html=True)
            w1, w2 = st.columns([1.5, 1])
            with w1:
                items = [(m.title(), s_ * 100) for m, s_ in whatif["months"]]
                st.markdown('<div class="card fade">' + html_bars(items, fmt="{:.0f}", color="#7a869a",
                            highlight=[payload["month"].title()]) + "</div>", unsafe_allow_html=True)
                best_m, best_s = max(whatif["months"], key=lambda t: t[1])
                if meta.get("month_economy"):
                    how = ("Each month uses its typical economic conditions from the training data "
                           "(the economic sliders are replaced for this chart), because in this dataset the month "
                           "and the economy go together: low interest-rate months had far higher subscription rates.")
                else:
                    how = ("Economic indicators are held constant. Re-run train_model.py and restart the API for a "
                           "more realistic month comparison.")
                st.caption(f"Model score (0-100) if the customer were contacted in each month. Orange = the month "
                           f"you selected. Highest score: **{best_m.title()}**. {how} Treat it as a guide, not a rule.")
            with w2:
                st.markdown("**Contact type**")
                for ctype, s_ in whatif["contacts"]:
                    st.markdown(kpi(f"{s_ * 100:.0f}", f"{ctype}" + (" (selected)" if ctype == payload["contact"] else "")),
                                unsafe_allow_html=True)
                    st.markdown("")

        with st.expander("Customer details sent to the model"):
            st.dataframe(pd.DataFrame([payload]).T.rename(columns={0: "value"}).astype(str))

# ---------------------------------------------------------------- Tab 2: batch scoring
with tab_batch:
    st.markdown('<div class="section">📂 Rank many customers at once</div>', unsafe_allow_html=True)
    st.markdown("Upload a CSV of customers to rank them by subscription likelihood. "
                "The original UCI file (`bank-additional-full.csv`) works as it is, and so does the template below.")
    st.download_button("⬇️ Download CSV template", sample_template().to_csv(index=False).encode("utf-8"),
                       file_name="customer_template.csv", mime="text/csv")
    uploaded = st.file_uploader("Customer CSV", type=["csv"])

    if uploaded is not None:
        try:
            raw_df = read_uploaded_csv(uploaded)
            records, clean_df, err, note = csv_to_records(raw_df)
        except Exception as exc:  # noqa: BLE001
            records, clean_df, err, note = [], None, f"Could not read the file: {exc}", None

        if err:
            st.error(err)
        else:
            st.success(f"{len(records):,} customers ready to score.")
            if note:
                st.warning(note)
            if st.button("🚀 Score customers"):
                scored, error = [], None
                progress = st.progress(0.0)
                for start in range(0, len(records), 1000):
                    chunk = records[start:start + 1000]
                    data, error = api_post(api_url, "/predict_batch", {"customers": chunk})
                    if error:
                        break
                    scored.extend(data["results"])
                    progress.progress(min(1.0, (start + len(chunk)) / len(records)))
                progress.empty()
                if error:
                    st.error(error)
                else:
                    out = clean_df.copy()
                    out.insert(0, "score", [r["score"] for r in scored])
                    out.insert(1, "priority", [r["priority"] for r in scored])
                    out.insert(2, "will_subscribe", [r["will_subscribe"] for r in scored])
                    out.insert(3, "similar_customers_subscribed_%",
                               [round(r["similar_customers_subscribed"] * 100, 1) for r in scored])
                    st.session_state["batch_result"] = out.sort_values("score", ascending=False).reset_index(drop=True)

    if "batch_result" in st.session_state:
        out = st.session_state["batch_result"]
        flagged = int(out["will_subscribe"].sum())
        high = int((out["priority"] == "High").sum())
        b1, b2, b3, b4 = st.columns(4)
        b1.markdown(kpi(f"{len(out):,}", "Customers scored"), unsafe_allow_html=True)
        b2.markdown(kpi(f"{flagged:,}", "Recommended to call"), unsafe_allow_html=True)
        b3.markdown(kpi(pct(flagged / len(out), 1), "Share of customers"), unsafe_allow_html=True)
        b4.markdown(kpi(f"{high:,}", "High priority leads"), unsafe_allow_html=True)
        st.markdown("")
        st.dataframe(out.head(500))
        st.caption("Showing the top 500 rows by score. The download contains all rows.")
        st.download_button("⬇️ Download scored CSV", out.to_csv(index=False).encode("utf-8"),
                           file_name="scored_customers.csv", mime="text/csv")

# ---------------------------------------------------------------- Tab 3: insights
with tab_insights:
    st.markdown('<div class="section">📊 How good is the model?</div>', unsafe_allow_html=True)
    st.caption("Measured on a held-out test set the model never saw during training.")
    m1, m2, m3, m4 = st.columns(4)
    m1.markdown(kpi(metrics["roc_auc"], "ROC-AUC"), unsafe_allow_html=True)
    m2.markdown(kpi(metrics["pr_auc"], "PR-AUC"), unsafe_allow_html=True)
    m3.markdown(kpi(pct(metrics["precision"], 0), "Precision"), unsafe_allow_html=True)
    m4.markdown(kpi(pct(metrics["recall"], 0), "Recall"), unsafe_allow_html=True)
    st.markdown(callout(
        f"At the decision threshold ({threshold * 100:.0f}), **{pct(metrics['precision'], 0)}** of the customers the "
        f"model flags actually subscribe (vs {pct(base_rate, 0)} for a random customer), and it finds "
        f"**{pct(metrics['recall'], 0)}** of all subscribers.", "#257de0"), unsafe_allow_html=True)

    left, right = st.columns(2)
    with left:
        st.markdown('<div class="section">🔑 What drives the prediction?</div>', unsafe_allow_html=True)
        st.caption("Permutation importance: how much the AUC drops when a feature is shuffled.")
        top = list(meta["importance"].items())[:10]
        st.markdown('<div class="card">' + html_bars(top, fmt="{:.3f}") + "</div>", unsafe_allow_html=True)
    with right:
        st.markdown('<div class="section">📈 Does a higher score mean more subscribers?</div>', unsafe_allow_html=True)
        st.caption("Training customers split into 10 equal groups by score. Bars = % who really subscribed.")
        items = [(f"Score group {i + 1}" + (" (lowest)" if i == 0 else " (highest)" if i == 9 else ""), r * 100)
                 for i, r in enumerate(rates)]
        st.markdown('<div class="card">' + html_bars(items, fmt="{:.0f}%", color="#7a869a", highlight=[items[-1][0]])
                    + "</div>", unsafe_allow_html=True)

    st.markdown('<div class="section">🎚️ Choosing the call threshold</div>', unsafe_allow_html=True)
    st.caption("A higher threshold means fewer, better-targeted calls (higher precision) but more missed subscribers.")
    table = pd.DataFrame(meta["threshold_table"]).rename(columns={
        "threshold": "Threshold", "precision": "Precision", "recall": "Recall", "f1": "F1",
        "pct_called": "% of customers called"})
    st.dataframe(table)

    with st.expander("About the data and method"):
        st.markdown(chips(["UCI Bank Marketing", "Gradient boosting", "Class weights", "5-fold CV", "No leakage"], soft=True),
                    unsafe_allow_html=True)
        st.markdown(
            f"- **Data:** Portuguese bank phone marketing campaign (UCI), {meta['rows']:,} customers after removing duplicates.\n"
            "- **Target:** did the customer subscribe to a term deposit? About 11% did, so the data is imbalanced.\n"
            "- **Leakage control:** call `duration` removed; `pdays` converted to a 'previously contacted' flag; "
            "highly correlated economic columns reduced.\n"
            "- **Model:** gradient boosting with class weights, tuned with cross-validation. "
            "The threshold is chosen on cross-validated training predictions, never on the test set."
        )

st.markdown('<div class="footer">Built with FastAPI + Streamlit · Data: UCI Bank Marketing · '
            'Estimates are for decision support, not guarantees</div>', unsafe_allow_html=True)