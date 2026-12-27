"""Report figures."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from . import stats as st  # noqa: E402
from .report import Readout  # noqa: E402

INK, MUTED, GRID = "#1f2933", "#7b8794", "#e4e7eb"
BLUE, ORANGE, RED, GREEN = "#2563eb", "#f59e0b", "#dc2626", "#16a34a"

plt.rcParams.update({
    "figure.dpi": 130, "font.size": 10, "axes.edgecolor": GRID, "axes.titleweight": "bold",
    "axes.titlesize": 12, "axes.titlecolor": INK, "axes.labelcolor": INK, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "xtick.color": MUTED, "ytick.color": MUTED,
})


def _save(fig, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def readout(r: Readout, path: Path) -> Path:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 3.8))
    p = r.primary
    rates = [p.control, p.treatment]
    n = [r.srm.observed[0], r.srm.observed[1]]
    err = [1.96 * np.sqrt(x * (1 - x) / k) for x, k in zip(rates, n)]
    ax1.bar(["Control\n(generic reminder)", "Treatment\n(personalised nudge)"], np.array(rates) * 100,
            yerr=np.array(err) * 100, color=[MUTED, BLUE], capsize=6, width=0.55)
    for i, v in enumerate(rates):
        ax1.text(i, v * 100 / 2, f"{v:.1%}", ha="center", color="white", fontweight="bold")
    ax1.set_ylabel("Returned within 7 days (%)")
    ax1.set_title(f"Primary metric: {p.rel_lift:+.1%} relative lift (p = {p.p_value:.3f})")

    lift = r.bayes.lift_samples * 100
    ax2.hist(lift, bins=80, color=BLUE, alpha=0.75)
    ax2.axvline(0, color=INK, lw=1)
    lo, hi = np.array(r.bayes.lift_ci) * 100
    ax2.axvspan(lo, hi, color=ORANGE, alpha=0.15, label=f"95% credible interval [{lo:.1f}%, {hi:.1f}%]")
    ax2.set_title(f"Bayesian: P(treatment better) = {r.bayes.prob_b_better:.1%}")
    ax2.set_xlabel("Relative lift (%)")
    ax2.set_yticks([])
    ax2.legend(frameon=False, loc="upper left", fontsize=8)
    return _save(fig, path)


def cuped(r: Readout, path: Path) -> Path:
    fig, ax = plt.subplots(figsize=(8, 2.6))
    rows = [("Raw", r.secondary_raw, MUTED), ("CUPED-adjusted", r.secondary_cuped, BLUE)]
    for i, (name, res, color) in enumerate(rows):
        ax.errorbar(res.abs_diff, i, xerr=[[res.abs_diff - res.ci_low], [res.ci_high - res.abs_diff]],
                    fmt="o", color=color, capsize=6, lw=2.5, ms=8)
        ax.text(res.ci_high + 0.01, i, f"  CI width {res.ci_high - res.ci_low:.3f} · p = {res.p_value:.4f}",
                va="center", color=INK, fontsize=9)
    ax.axvline(0, color=INK, lw=1)
    ax.set_yticks([0, 1], [r[0] for r in rows])
    ax.set_ylim(-0.6, 1.6)
    ax.set_xlim(left=min(0, r.secondary_raw.ci_low) - 0.05, right=r.secondary_raw.ci_high + 0.35)
    ax.set_xlabel("Difference in exercises completed per user (treatment − control)")
    ax.set_title(f"CUPED removes {r.variance_reduction:.0%} of the variance using pre-test behaviour")
    return _save(fig, path)


def segments(seg: pd.DataFrame, path: Path) -> Path:
    seg = seg.iloc[::-1].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(8, 0.6 * len(seg) + 1.2))
    for i, row in seg.iterrows():
        color = BLUE if row["p_holm"] < 0.05 else MUTED
        ax.errorbar(row["abs_diff"] * 100, i, xerr=[[(row["abs_diff"] - row["ci_low"]) * 100],
                                                     [(row["ci_high"] - row["abs_diff"]) * 100]],
                    fmt="o", color=color, capsize=5, lw=2)
        ax.text(row["ci_high"] * 100 + 0.3, i,
                f"Holm p = {row['p_holm']:.3f}", va="center", fontsize=8, color=color)
    ax.axvline(0, color=INK, lw=1)
    ax.set_yticks(range(len(seg)), seg["segment"])
    ax.set_xlabel("Difference in 7-day return rate (percentage points)")
    ax.set_title("Who responds? Segment effects (blue = significant after Holm correction)")
    ax.margins(x=0.25)
    return _save(fig, path)


def peeking(results: pd.DataFrame, alpha: float, path: Path) -> Path:
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.plot(results["looks"], results["peeking"] * 100, "o-", color=RED, lw=2, label="Peek & stop at first p < 0.05")
    ax.plot(results["looks"], results["msprt"] * 100, "o-", color=GREEN, lw=2, label="Always-valid mSPRT")
    ax.plot(results["looks"], results["fixed"] * 100, "o--", color=MUTED, lw=1.5, label="Single test at the end")
    ax.axhline(alpha * 100, color=INK, lw=1, ls=":")
    ax.text(results["looks"].max(), alpha * 100 + 0.4, "promised 5% ", ha="right", fontsize=8, color=INK)
    ax.set_xlabel("Number of times the dashboard was checked")
    ax.set_ylabel("False-positive rate in A/A tests (%)")
    ax.set_title("Peeking at a running test inflates false positives")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    return _save(fig, path)


def power_curves(path: Path, bases=(0.05, 0.15, 0.30), alpha=0.05, power=0.8) -> Path:
    mde = np.linspace(0.03, 0.30, 60)
    fig, ax = plt.subplots(figsize=(8, 3.6))
    for b, color in zip(bases, [ORANGE, BLUE, GREEN]):
        n = [st.sample_size_proportions(b, m, alpha, power) for m in mde]
        ax.plot(mde * 100, n, color=color, lw=2, label=f"baseline {b:.0%}")
    ax.set_yscale("log")
    ax.set_xlabel("Minimum detectable effect (relative %)")
    ax.set_ylabel("Users needed per arm (log)")
    ax.set_title("Plan before you launch: sample size vs. detectable lift")
    ax.legend(frameon=False)
    return _save(fig, path)
