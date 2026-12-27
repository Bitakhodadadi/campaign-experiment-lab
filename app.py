"""Experiment Lab: plan and read out A/B tests.

    streamlit run app.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from explab import stats  # noqa: E402
from explab.report import analyze, to_markdown  # noqa: E402
from explab.simulate import simulate_campaign  # noqa: E402

st.set_page_config(page_title="Experiment Lab", page_icon="🧪", layout="wide")
st.title("🧪 Campaign Experiment Lab")

plan, read = st.tabs(["1 · Plan a test", "2 · Read out a test"])

with plan:
    c1, c2, c3, c4 = st.columns(4)
    base = c1.number_input("Baseline conversion", 0.001, 0.99, 0.15, step=0.01, format="%.3f")
    mde = c2.number_input("Minimum detectable lift (relative)", 0.005, 2.0, 0.10, step=0.01, format="%.3f")
    alpha = c3.selectbox("Significance level α", [0.01, 0.05, 0.10], index=1)
    power = c4.selectbox("Power", [0.8, 0.9], index=0)
    n = stats.sample_size_proportions(base, mde, alpha, power)
    daily = st.number_input("Eligible users per day (both arms)", 1, 10_000_000, 4000)
    m1, m2 = st.columns(2)
    m1.metric("Users needed per arm", f"{n:,}")
    m2.metric("Test duration", f"{2 * n / daily:.1f} days")
    st.caption("Decide the sample size up front and don't stop early on a good-looking p-value: "
               "with 20 peeks the false-positive rate is ~25%, not 5%.")

with read:
    st.write("Upload a CSV with one row per user, or use the demo campaign.")
    src = st.radio("Data", ["Demo: clean test", "Demo: broken logging", "Upload CSV"], horizontal=True)
    if src == "Upload CSV":
        file = st.file_uploader("CSV", type="csv")
        if file is None:
            st.info("Required columns: variant (control/treatment), returned_7d, exercises_7d, "
                    "exercises_pre28d, unsubscribed, tenure, device")
            st.stop()
        df = pd.read_csv(file)
    else:
        df = simulate_campaign(break_logging=src.endswith("logging"))

    r = analyze(df)
    (st.error if r.decision.startswith(("STOP", "HOLD", "DON'T")) else
     st.success if r.decision.startswith("SHIP") else st.warning)(r.decision)
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Control conversion", f"{r.primary.control:.2%}")
    k2.metric("Treatment conversion", f"{r.primary.treatment:.2%}", f"{r.primary.rel_lift:+.1%}")
    k3.metric("P(treatment better)", f"{r.bayes.prob_b_better:.1%}")
    k4.metric("SRM p-value", f"{r.srm.p_value:.2g}")
    st.markdown(to_markdown(r))
    st.subheader("Segments (Holm-corrected)")
    st.dataframe(r.segments.round(4), hide_index=True, width="stretch")
