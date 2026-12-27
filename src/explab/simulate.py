"""Synthetic re-engagement campaign experiment.

Scenario: a learning platform sends a message to learners who have been
inactive for 14+ days.

* control   – generic reminder ("We miss you! Come back and keep learning.")
* treatment – personalised nudge ("Your next exercise: Decision Trees · 5 min")

Primary metric : returned_7d      (came back within 7 days, binary)
Secondary      : exercises_7d     (exercises completed in 7 days, heavy-tailed)
Guardrail      : unsubscribed     (opted out of messages)
Covariate      : exercises_pre28d (same behaviour in the 28 days before the test, for CUPED)
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _sigmoid(x):
    return 1 / (1 + np.exp(-x))


def simulate_campaign(n: int = 24_000, seed: int = 11, break_logging: bool = False) -> pd.DataFrame:
    """Return one row per user.

    ``break_logging=True`` reproduces a classic bug: treatment messages to
    low-engagement users failed to log, so those users silently disappear
    from the treatment arm. That creates a sample ratio mismatch and a
    flattering (biased) lift.
    """
    rng = np.random.default_rng(seed)
    variant = np.where(rng.random(n) < 0.5, "treatment", "control")
    t = (variant == "treatment").astype(float)
    tenure = np.where(rng.random(n) < 0.55, "established", "new (<60d)")
    established = (tenure == "established").astype(float)
    device = np.where(rng.random(n) < 0.7, "mobile", "desktop")

    habit = rng.gamma(shape=1.5, scale=1.0, size=n)                  # latent study habit
    pre = rng.poisson(habit * 6 * (1 + 0.5 * established))           # exercises in the 28 days pre-test

    # personalisation works better for learners with history to personalise from
    effect = t * (0.03 + 0.08 * established)
    logit = -2.6 + 0.78 * np.log1p(pre) + 0.1 * (device == "desktop") + effect
    returned = rng.random(n) < _sigmoid(logit)
    exercises = np.where(returned, rng.poisson(habit * 3.2 * (1 + 0.03 * t)) + 1, 0)
    unsub = rng.random(n) < (0.008 + 0.001 * t)

    df = pd.DataFrame({
        "user_id": np.arange(1, n + 1),
        "variant": variant,
        "device": device,
        "tenure": tenure,
        "exercises_pre28d": pre,
        "returned_7d": returned.astype(int),
        "exercises_7d": exercises,
        "unsubscribed": unsub.astype(int),
    })
    if break_logging:
        lost = (df["variant"] == "treatment") & (df["exercises_pre28d"] <= 2) & (rng.random(n) < 0.5)
        df = df[~lost].reset_index(drop=True)
    return df
