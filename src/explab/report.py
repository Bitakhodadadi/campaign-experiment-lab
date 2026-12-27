"""Turn a per-user experiment table into a decision-ready readout."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import stats as st


@dataclass
class Readout:
    srm: st.SRMResult
    primary: st.TestResult
    bayes: st.BayesResult
    secondary_raw: st.TestResult
    secondary_cuped: st.TestResult
    variance_reduction: float
    guardrail: st.TestResult
    segments: pd.DataFrame
    decision: str


def analyze(df: pd.DataFrame,
            variant_col: str = "variant",
            control: str = "control",
            treatment: str = "treatment",
            primary: str = "returned_7d",
            secondary: str = "exercises_7d",
            covariate: str = "exercises_pre28d",
            guardrail: str = "unsubscribed",
            segment_cols: tuple[str, ...] = ("tenure", "device")) -> Readout:
    c = df[df[variant_col] == control]
    t = df[df[variant_col] == treatment]

    srm = st.srm_check([len(c), len(t)])
    prim = st.two_proportion_ztest(c[primary].sum(), len(c), t[primary].sum(), len(t))
    bayes = st.bayes_binomial(c[primary].sum(), len(c), t[primary].sum(), len(t))

    sec_raw = st.welch_ttest(c[secondary], t[secondary])
    adj, _ = st.cuped(df[secondary], df[covariate])
    adj = pd.Series(adj, index=df.index)
    sec_cuped = st.welch_ttest(adj[c.index], adj[t.index])
    var_red = 1 - adj.var() / df[secondary].var()

    guard = st.two_proportion_ztest(c[guardrail].sum(), len(c), t[guardrail].sum(), len(t))

    rows = []
    for col in segment_cols:
        for level, seg in df.groupby(col):
            sc, stt = seg[seg[variant_col] == control], seg[seg[variant_col] == treatment]
            r = st.two_proportion_ztest(sc[primary].sum(), len(sc), stt[primary].sum(), len(stt))
            rows.append({"segment": f"{col} = {level}", "n": len(seg), "control": r.control,
                         "treatment": r.treatment, "abs_diff": r.abs_diff, "ci_low": r.ci_low,
                         "ci_high": r.ci_high, "p_value": r.p_value})
    segments = pd.DataFrame(rows)
    segments["p_holm"] = st.holm_adjust(segments["p_value"])

    decision = _decide(srm, prim, guard)
    return Readout(srm, prim, bayes, sec_raw, sec_cuped, float(var_red), guard, segments, decision)


def _decide(srm: st.SRMResult, prim: st.TestResult, guard: st.TestResult) -> str:
    if srm.mismatch:
        return "STOP: sample ratio mismatch. Fix assignment/logging before reading any metric."
    if guard.significant and guard.abs_diff > 0:
        return "HOLD: the primary metric may improve, but the guardrail metric got significantly worse."
    if prim.significant and prim.abs_diff > 0:
        return "SHIP: significant improvement on the primary metric with guardrails intact."
    if prim.significant:
        return "DON'T SHIP: the treatment is significantly worse."
    return "INCONCLUSIVE: no significant effect. Consider a larger sample or a bolder change."


def to_markdown(r: Readout) -> str:
    def pct(x):
        return f"{x:.2%}"

    lines = [
        f"**Decision:** {r.decision}",
        "",
        f"- SRM check: counts {r.srm.observed}, p = {r.srm.p_value:.2g} → {'❌ mismatch' if r.srm.mismatch else '✅ ok'}",
        f"- Primary (conversion): {pct(r.primary.control)} → {pct(r.primary.treatment)} "
        f"({r.primary.rel_lift:+.1%} relative), 95% CI of difference [{r.primary.ci_low:+.2%}, {r.primary.ci_high:+.2%}], p = {r.primary.p_value:.3g}",
        f"- Bayesian: P(treatment better) = {r.bayes.prob_b_better:.1%}, expected loss if wrong = {r.bayes.expected_loss_b:.4%}",
        f"- Secondary (mean): {r.secondary_raw.rel_lift:+.1%}, p = {r.secondary_raw.p_value:.3g} raw → "
        f"p = {r.secondary_cuped.p_value:.3g} with CUPED (variance −{r.variance_reduction:.0%})",
        f"- Guardrail: {pct(r.guardrail.control)} → {pct(r.guardrail.treatment)}, p = {r.guardrail.p_value:.3g}",
    ]
    return "\n".join(lines)
