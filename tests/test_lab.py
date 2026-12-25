from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import real_data
from policies import risk_score, saved_customers, uplift_score
from simulate import World, draw, run_trial


def test_world_matches_its_settings():
    _, p0, _ = draw(World(alignment=0.5), 200_000, np.random.default_rng(1))
    assert abs(p0.mean() - 0.10) < 0.002


def test_no_rule_beats_perfect_knowledge():
    w, rng = World(alignment=0.0), np.random.default_rng(2)
    trial, (x, p0, p1) = run_trial(w, 20_000, rng), draw(w, 20_000, rng)
    best = saved_customers(p0 - p1, p0 - p1, 0.2)
    for rule in (risk_score, uplift_score):
        assert saved_customers(rule(*trial, x), p0 - p1, 0.2) <= best


def test_uplift_wins_when_risk_and_response_are_unrelated():
    w, rng = World(alignment=0.0), np.random.default_rng(3)
    trial, (x, p0, p1) = run_trial(w, 50_000, rng), draw(w, 50_000, rng)
    a, b = (saved_customers(r(*trial, x), p0 - p1, 0.2) for r in (uplift_score, risk_score))
    assert a > b


def test_real_data_script_accepts_the_published_layout(tmp_path):
    x, t, y = run_trial(World(alignment=0.5), 3000, np.random.default_rng(4))
    df = pd.DataFrame(x, columns=[f"PC{i}" for i in range(x.shape[1])])
    df["cat"] = np.where(x[:, 0] > 0, "a", "b"); df["t"] = t.astype(int); df["y"] = y.astype(int)
    df.to_csv(tmp_path / "d.csv", index=False)
    assert set(real_data.main(tmp_path / "d.csv").index) == {"risk", "uplift", "random"}
