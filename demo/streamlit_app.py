"""Hosted demo: score an application, see what drove it, and read the experiment and drift reports."""
import json
import sys
from pathlib import Path

import altair as alt
import lightgbm as lgb
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.credit import decide, prepare  # noqa: E402

REPO = "https://github.com/gabriellaclairine/credit-default-prediction"
GROUPS = {
    "External credit scores": ["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3", "EXT_SOURCE_MEAN", "EXT_SOURCE_PROD"],
    "Loan size and term": ["AMT_CREDIT", "AMT_ANNUITY", "AMT_GOODS_PRICE", "CREDIT_TERM"],
    "Income": ["AMT_INCOME_TOTAL", "CREDIT_INCOME_RATIO", "ANNUITY_INCOME_RATIO"],
    "Job": ["DAYS_EMPLOYED", "NAME_INCOME_TYPE"],
    "Age": ["DAYS_BIRTH"],
    "Education": ["NAME_EDUCATION_TYPE"],
}
DECISION = {"approve": ("Approve", "green"), "review": ("Manual review", "orange"), "reject": ("Reject", "red")}


@st.cache_resource
def load():
    meta = json.loads((ROOT / "artifacts/model_meta.json").read_text())
    return lgb.Booster(model_file=str(ROOT / "artifacts/model.txt")), meta


booster, meta = load()
st.set_page_config(page_title="Credit default demo", page_icon=":material/account_balance:")
st.title("Credit default demo")
st.write("A LightGBM model estimates the chance that a loan applicant defaults, then two thresholds turn it into a decision.")
score_tab, experiments_tab, drift_tab = st.tabs(["Score an applicant", "Experiments", "Data drift"])

with score_tab:
    left, right = st.columns(2)
    income = left.number_input("Income", 20_000, 2_000_000, 150_000, 10_000)
    credit = left.number_input("Loan amount", 20_000, 4_000_000, 500_000, 10_000)
    payments = left.slider("Number of payments", 8, 45, 24)
    age = left.slider("Age", 21, 69, 35)
    employed = right.slider("Years in current job", 0, 40, 4)
    job = right.selectbox("Income type", ["Working", "Commercial associate", "State servant", "Pensioner"])
    education = right.selectbox("Education", ["Secondary / secondary special", "Higher education", "Incomplete higher", "Lower secondary"])
    ext2 = right.slider("External credit score A (higher is better)", 0.0, 0.85, 0.55, 0.01)
    ext3 = right.slider("External credit score B (higher is better)", 0.0, 0.85, 0.50, 0.01)

    fields = {
        "AMT_INCOME_TOTAL": income, "AMT_CREDIT": credit, "AMT_ANNUITY": credit / payments, "DAYS_BIRTH": -age * 365.25,
        "DAYS_EMPLOYED": 365243 if job == "Pensioner" else -min(employed, age - 16) * 365.25, "NAME_INCOME_TYPE": job,
        "NAME_EDUCATION_TYPE": education, "EXT_SOURCE_2": ext2, "EXT_SOURCE_3": ext3,
    }
    x = prepare(pd.DataFrame([fields]).reindex(columns=meta["raw_cols"]), meta["cats"])[meta["features"]]
    p = float(booster.predict(x)[0])
    label, color = DECISION[decide(p, meta["t1"], meta["t2"])]
    st.subheader(f":{color}[{label}]: {p:.1%} chance of default")
    st.caption(f"Approve below {meta['t1']:.1%}, reject from {meta['t2']:.1%}, manual review in between. The average default rate is 8.1%.")

    effect = pd.Series(booster.predict(x, pred_contrib=True)[0][:-1], index=meta["features"])
    known = {name: effect[cols].sum() for name, cols in GROUPS.items()}
    known["Everything left blank"] = effect.sum() - sum(known.values())
    st.markdown("**What moved this score** (right raises the risk, left lowers it)")
    bars = pd.DataFrame({"group": known.keys(), "effect": known.values()})
    axis = alt.Axis(title=None, labelLimit=200)
    st.altair_chart(alt.Chart(bars).mark_bar().encode(
        x=alt.X("effect", title="Effect on log-odds"), y=alt.Y("group", sort="-x", axis=axis),
        color=alt.condition("datum.effect > 0", alt.value("#c2410c"), alt.value("#0f766e")),
    ))
    st.caption("The form covers 9 of 119 fields. The model treats the rest as unknown, so this is a demo, not a credit decision.")

with experiments_tab:
    st.write("Every run uses the same 3-fold cross-validation on the 80% development data and is logged to MLflow.")
    runs = pd.read_csv(ROOT / "reports/experiments.csv").sort_values("auc", ascending=False)
    st.dataframe(runs[["run", "group", "auc", "auc_std", "pr_auc", "brier"]].round(4), hide_index=True, width="stretch")

with drift_tab:
    st.write(
        "New applicants are compared with the training data, field by field, using the Population Stability Index (PSI). "
        "Above 0.25 raises an alert. These scenarios are made up, to check that the alarm works. Each one changes a single field "
        "and leaves the rest as it was, so the approval rates do not predict what a real change would do."
    )
    st.dataframe(pd.read_csv(ROOT / "reports/drift.csv"), hide_index=True, width="stretch")
    st.write(
        "When an external score stops arriving, the model's own score barely moves. "
        "Watching only the score would miss it, which is why every field is checked."
    )

st.caption(f"[Code on GitHub]({REPO}). Data: Home Credit Default Risk (Kaggle). Not for real lending decisions.")
