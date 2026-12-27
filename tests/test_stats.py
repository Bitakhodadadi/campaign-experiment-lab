import sys
from pathlib import Path

import numpy as np
import pytest
from scipy import stats as sps

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from explab import stats  # noqa: E402
from explab.report import analyze  # noqa: E402
from explab.simulate import simulate_campaign  # noqa: E402


def test_srm_flags_broken_split():
    assert not stats.srm_check([50_000, 50_100]).mismatch
    assert stats.srm_check([50_000, 51_500]).mismatch


def test_ztest_matches_chi_square():
    x_a, n_a, x_b, n_b = 1200, 10_000, 1310, 10_000
    res = stats.two_proportion_ztest(x_a, n_a, x_b, n_b)
    table = [[x_a, n_a - x_a], [x_b, n_b - x_b]]
    _, p_chi, _, _ = sps.chi2_contingency(table, correction=False)
    assert res.p_value == pytest.approx(p_chi, rel=1e-6)


def test_welch_matches_scipy():
    rng = np.random.default_rng(0)
    a, b = rng.normal(0, 1, 500), rng.normal(0.2, 2, 700)
    res = stats.welch_ttest(a, b)
    assert res.p_value == pytest.approx(sps.ttest_ind(b, a, equal_var=False).pvalue, rel=1e-6)


def test_cuped_is_unbiased_and_reduces_variance():
    rng = np.random.default_rng(1)
    x = rng.normal(10, 3, 20_000)
    y = 0.8 * x + rng.normal(0, 2, 20_000)
    adj, theta = stats.cuped(y, x)
    assert theta == pytest.approx(0.8, abs=0.03)
    assert adj.mean() == pytest.approx(y.mean())
    assert adj.var() < 0.5 * y.var()


def test_sample_size_reference_value():
    # 10% baseline, 10% relative MDE, alpha 0.05, power 0.8 -> ~14.7k per arm
    assert 14_500 < stats.sample_size_proportions(0.10, 0.10) < 15_000


def test_bayes_is_symmetric_for_identical_arms():
    r = stats.bayes_binomial(500, 5000, 500, 5000)
    assert r.prob_b_better == pytest.approx(0.5, abs=0.01)


def test_holm_adjustment():
    adj = stats.holm_adjust([0.01, 0.04, 0.03, 0.005])
    assert np.allclose(adj, [0.03, 0.06, 0.06, 0.02])


def test_peeking_inflates_and_msprt_controls_error():
    res = stats.peeking_simulation(n_sims=600, n_per_arm=3000, looks=20, seed=3)
    assert res["peeking"] > 0.12
    assert res["msprt"] <= 0.06


def test_readout_catches_broken_logging():
    assert analyze(simulate_campaign()).decision.startswith("SHIP")
    assert analyze(simulate_campaign(break_logging=True)).decision.startswith("STOP")
