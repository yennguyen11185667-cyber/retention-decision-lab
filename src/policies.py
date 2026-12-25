"""Targeting rules. Each learns from the pilot and returns a score: higher = contact first."""
import numpy as np
from sklearn.linear_model import LogisticRegression


def _fit(x, y):
    return LogisticRegression(C=0.1, max_iter=500).fit(x, y)


def risk_score(x, treated, churned, x_new):
    """Classic churn model: contact those most likely to leave. Learns from the control group."""
    return _fit(x[~treated], churned[~treated]).predict_proba(x_new)[:, 1]


def uplift_score(x, treated, churned, x_new):
    """Two-model uplift: churn risk without the offer minus churn risk with it."""
    without = _fit(x[~treated], churned[~treated]).predict_proba(x_new)[:, 1]
    with_offer = _fit(x[treated], churned[treated]).predict_proba(x_new)[:, 1]
    return without - with_offer


def random_score(x, treated, churned, x_new):
    return np.random.default_rng(0).random(len(x_new))


POLICIES = {"random": random_score, "risk": risk_score, "uplift": uplift_score}


def saved_customers(score, true_effect, share):
    """True expected number of customers kept per 1,000 contacted."""
    k = int(len(score) * share)
    return true_effect[np.argsort(-score)[:k]].mean() * 1000
