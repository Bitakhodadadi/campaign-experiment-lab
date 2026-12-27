"""Statistics for online experiments (A/B tests).

Every function is small, documented and dependency-light (numpy + scipy) so
it is easy to audit, which matters when a test result drives a launch decision.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats

# --------------------------------------------------------------------------- #
# Guardrail: sample ratio mismatch
# --------------------------------------------------------------------------- #


@dataclass
class SRMResult:
    observed: list[int]
    expected: list[float]
    chi2: float
    p_value: float
    mismatch: bool


def srm_check(counts, expected_shares=None, threshold: float = 0.001) -> SRMResult:
    """Chi-square goodness-of-fit test on assignment counts.

    A tiny p-value (default < 0.001) means the split is broken: a logging bug,
    a redirect or a bot filter removed users from one arm. Results from such
    a test should not be trusted, however good they look.
    """
    counts = np.asarray(counts, dtype=float)
    shares = np.full(len(counts), 1 / len(counts)) if expected_shares is None else np.asarray(expected_shares, float)
    expected = counts.sum() * shares / shares.sum()
    chi2, p = stats.chisquare(counts, expected)
    return SRMResult(counts.astype(int).tolist(), expected.round(1).tolist(), float(chi2), float(p), bool(p < threshold))


# --------------------------------------------------------------------------- #
# Frequentist tests
# --------------------------------------------------------------------------- #


@dataclass
class TestResult:
    control: float
    treatment: float
    abs_diff: float
    rel_lift: float
    ci_low: float
    ci_high: float
    p_value: float

    @property
    def significant(self) -> bool:
        return self.ci_low > 0 or self.ci_high < 0


def two_proportion_ztest(x_a: int, n_a: int, x_b: int, n_b: int, alpha: float = 0.05) -> TestResult:
    """Difference in conversion rates (B - A): pooled z-test, unpooled Wald CI."""
    p_a, p_b = x_a / n_a, x_b / n_b
    p_pool = (x_a + x_b) / (n_a + n_b)
    se_pool = np.sqrt(p_pool * (1 - p_pool) * (1 / n_a + 1 / n_b))
    z = (p_b - p_a) / se_pool
    p_value = 2 * stats.norm.sf(abs(z))
    se = np.sqrt(p_a * (1 - p_a) / n_a + p_b * (1 - p_b) / n_b)
    q = stats.norm.ppf(1 - alpha / 2)
    diff = p_b - p_a
    return TestResult(p_a, p_b, diff, diff / p_a, diff - q * se, diff + q * se, float(p_value))


def welch_ttest(a, b, alpha: float = 0.05) -> TestResult:
    """Difference in means (B - A) with Welch's unequal-variance t-test."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    diff = b.mean() - a.mean()
    se = np.sqrt(va + vb)
    dof = (va + vb) ** 2 / (va**2 / (len(a) - 1) + vb**2 / (len(b) - 1))
    t = diff / se
    p_value = 2 * stats.t.sf(abs(t), dof)
    q = stats.t.ppf(1 - alpha / 2, dof)
    return TestResult(a.mean(), b.mean(), diff, diff / a.mean(), diff - q * se, diff + q * se, float(p_value))


# --------------------------------------------------------------------------- #
# Variance reduction
# --------------------------------------------------------------------------- #


def cuped(y, x, groups=None) -> tuple[np.ndarray, float]:
    """CUPED (Deng et al., 2013): y_adj = y - theta * (x - mean(x)).

    ``x`` is a pre-experiment covariate (e.g. the same metric in the 4 weeks
    before the test). Because ``x`` is unaffected by the treatment, the
    adjustment keeps the estimate unbiased while removing the variance that
    ``x`` explains, i.e. a factor of (1 - corr(x, y)^2).

    theta is estimated on the pooled data (both arms), as recommended.
    """
    y, x = np.asarray(y, float), np.asarray(x, float)
    cov = np.cov(x, y, ddof=1)
    theta = cov[0, 1] / cov[0, 0]
    return y - theta * (x - x.mean()), float(theta)


# --------------------------------------------------------------------------- #
# Bayesian view
# --------------------------------------------------------------------------- #


@dataclass
class BayesResult:
    prob_b_better: float
    expected_loss_b: float     # expected conversion lost if we ship B and B is worse
    lift_ci: tuple[float, float]
    lift_samples: np.ndarray


def bayes_binomial(x_a, n_a, x_b, n_b, prior=(1, 1), draws: int = 200_000, seed: int = 0,
                   cred: float = 0.95) -> BayesResult:
    """Beta-binomial model; answers 'how likely is B better, and what do we risk?'."""
    rng = np.random.default_rng(seed)
    a = rng.beta(prior[0] + x_a, prior[1] + n_a - x_a, draws)
    b = rng.beta(prior[0] + x_b, prior[1] + n_b - x_b, draws)
    lift = b / a - 1
    lo, hi = np.quantile(lift, [(1 - cred) / 2, 1 - (1 - cred) / 2])
    return BayesResult(float((b > a).mean()), float(np.maximum(a - b, 0).mean()), (float(lo), float(hi)), lift)


# --------------------------------------------------------------------------- #
# Planning
# --------------------------------------------------------------------------- #


def sample_size_proportions(p_base: float, mde_rel: float, alpha: float = 0.05, power: float = 0.8) -> int:
    """Users needed *per arm* to detect a relative lift ``mde_rel`` (two-sided)."""
    p1, p2 = p_base, p_base * (1 + mde_rel)
    z_a, z_b = stats.norm.ppf(1 - alpha / 2), stats.norm.ppf(power)
    p_bar = (p1 + p2) / 2
    num = (z_a * np.sqrt(2 * p_bar * (1 - p_bar)) + z_b * np.sqrt(p1 * (1 - p1) + p2 * (1 - p2))) ** 2
    return int(np.ceil(num / (p2 - p1) ** 2))


def holm_adjust(p_values) -> np.ndarray:
    """Holm-Bonferroni adjusted p-values (for segment / multi-metric reads)."""
    p = np.asarray(p_values, float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * p[idx])
        adj[idx] = min(1.0, running)
    return adj


# --------------------------------------------------------------------------- #
# Continuous monitoring: why peeking breaks p-values, and a fix
# --------------------------------------------------------------------------- #


def msprt_statistic(diff_mean, n, var_pair, tau2):
    """Mixture SPRT likelihood ratio for a mean difference (Johari et al., 2017).

    ``diff_mean`` is the running mean of paired differences after ``n`` pairs,
    ``var_pair`` the variance of one difference and ``tau2`` the variance of
    the normal mixing prior over effect sizes. Rejecting H0 the first time the
    statistic exceeds 1/alpha keeps the false-positive rate <= alpha, no matter
    how often you look.
    """
    v = var_pair
    return np.sqrt(v / (v + n * tau2)) * np.exp(n**2 * tau2 * diff_mean**2 / (2 * v * (v + n * tau2)))


def peeking_simulation(n_sims: int = 2000, n_per_arm: int = 5000, looks: int = 20,
                       p: float = 0.10, alpha: float = 0.05, seed: int = 0) -> dict[str, float]:
    """A/A tests (no true effect) checked ``looks`` times while data accrues.

    Returns false-positive rates for three policies:
      * ``fixed``  : one z-test at the planned sample size (the correct baseline)
      * ``peeking``: stop at the first look with p < alpha (the common mistake)
      * ``msprt``  : stop when the always-valid mSPRT crosses 1/alpha
    """
    rng = np.random.default_rng(seed)
    a = rng.random((n_sims, n_per_arm)) < p
    b = rng.random((n_sims, n_per_arm)) < p
    checkpoints = np.linspace(n_per_arm / looks, n_per_arm, looks).astype(int)

    ca, cb = np.cumsum(a, axis=1, dtype=np.int32), np.cumsum(b, axis=1, dtype=np.int32)
    z_crit = stats.norm.ppf(1 - alpha / 2)
    var_pair = 2 * p * (1 - p)
    tau2 = var_pair * 0.01  # prior: effects around a tenth of a standard deviation

    peek_reject = np.zeros(n_sims, bool)
    msprt_reject = np.zeros(n_sims, bool)
    for n in checkpoints:
        xa, xb = ca[:, n - 1], cb[:, n - 1]
        pool = (xa + xb) / (2 * n)
        se = np.sqrt(np.clip(pool * (1 - pool), 1e-12, None) * 2 / n)
        z = (xb - xa) / n / se
        peek_reject |= np.abs(z) > z_crit
        lam = msprt_statistic((xb - xa) / n, n, var_pair, tau2)
        msprt_reject |= lam >= 1 / alpha
    fixed_reject = np.abs(z) > z_crit  # z from the final checkpoint
    return {"fixed": float(fixed_reject.mean()), "peeking": float(peek_reject.mean()),
            "msprt": float(msprt_reject.mean())}
