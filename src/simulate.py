"""Simulated retention campaigns where the TRUE effect on every customer is known.

Real data can never show what one customer would have done both with and without an
offer. A simulation can, so it is the only place where targeting rules can be marked
against the right answer. Every number here is simulated, by design.
"""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class World:
    """How customers behave. `alignment` is the key unknown in practice."""
    alignment: float           # +1: risky customers respond best. 0: unrelated. -1: they respond worst.
    base_churn: float = 0.10   # churn rate without an offer
    mean_effect: float = 0.02  # average drop in churn probability caused by the offer
    effect_spread: float = 0.03  # how much the effect differs between customers
    n_features: int = 12


def _expit(z):
    return 1 / (1 + np.exp(-z))


def _solve_intercept(z, target):
    lo, hi = -15.0, 15.0
    for _ in range(50):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if _expit(z + mid).mean() < target else (lo, mid)
    return (lo + hi) / 2


def draw(world: World, n: int, rng: np.random.Generator):
    """Return features, churn probability without offer (p0), and with offer (p1)."""
    x = rng.normal(size=(n, world.n_features))
    risk = (0.7 * x[:, 0] + 0.5 * x[:, 1] + 0.4 * x[:, 2]) / np.sqrt(0.9)
    other = (0.7 * x[:, 3] + 0.5 * x[:, 4] + 0.4 * x[:, 5]) / np.sqrt(0.9)
    respond = world.alignment * risk + np.sqrt(1 - world.alignment ** 2) * other
    p0 = _expit(_solve_intercept(risk, world.base_churn) + risk)
    # The offer cannot push a probability outside [0, 1]. A negative effect is a
    # "sleeping dog": the offer reminds the customer to leave.
    p1 = np.clip(p0 - (world.mean_effect + world.effect_spread * respond), 0.001, 0.999)
    return x, p0, p1


def run_trial(world: World, n: int, rng: np.random.Generator):
    """A randomised pilot: half the customers get the offer, and we see only one outcome each."""
    x, p0, p1 = draw(world, n, rng)
    treated = rng.random(n) < 0.5
    churned = rng.random(n) < np.where(treated, p1, p0)
    return x, treated, churned
