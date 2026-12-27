"""Analyse the demo campaign and regenerate everything in reports/.

    python run_analysis.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from explab import charts, stats  # noqa: E402
from explab.report import analyze, to_markdown  # noqa: E402
from explab.simulate import simulate_campaign  # noqa: E402

REPORTS = ROOT / "reports"
FIGS = REPORTS / "figures"


def main(n_sims: int = 2000) -> dict:
    clean = analyze(simulate_campaign())
    broken = analyze(simulate_campaign(break_logging=True))

    charts.readout(clean, FIGS / "readout.png")
    charts.cuped(clean, FIGS / "cuped.png")
    charts.segments(clean.segments, FIGS / "segments.png")
    charts.power_curves(FIGS / "power_curves.png")

    rows = []
    for looks in [1, 2, 5, 10, 20, 50]:
        res = stats.peeking_simulation(n_sims=n_sims, n_per_arm=5000, looks=looks, seed=looks)
        rows.append({"looks": looks, **res})
    peek = pd.DataFrame(rows)
    charts.peeking(peek, 0.05, FIGS / "peeking.png")

    REPORTS.mkdir(exist_ok=True)
    md = ["# Campaign experiment readout", "",
          "## Scenario A: clean experiment", "", to_markdown(clean), "",
          "### Segments", "", clean.segments.round(4).to_markdown(index=False), "",
          "## Scenario B: same test, broken treatment logging", "", to_markdown(broken), "",
          "## Peeking simulation (A/A tests, 5,000 users per arm)", "", peek.round(4).to_markdown(index=False), ""]
    (REPORTS / "readout.md").write_text("\n".join(md), encoding="utf-8")

    summary = {
        "clean": {"decision": clean.decision, "lift": clean.primary.rel_lift, "p": clean.primary.p_value,
                  "srm_p": clean.srm.p_value, "prob_better": clean.bayes.prob_b_better,
                  "cuped_variance_reduction": clean.variance_reduction,
                  "secondary_p_raw": clean.secondary_raw.p_value, "secondary_p_cuped": clean.secondary_cuped.p_value},
        "broken": {"decision": broken.decision, "lift": broken.primary.rel_lift, "srm_p": broken.srm.p_value},
        "peeking": peek.to_dict(orient="records"),
        "sample_size_15pct_base_10pct_mde": stats.sample_size_proportions(0.15, 0.10),
    }
    (REPORTS / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    print(json.dumps(main(n_sims=300 if "--small" in sys.argv else 2000), indent=2))
