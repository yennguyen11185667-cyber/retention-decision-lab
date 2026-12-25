"""Compare targeting rules across pilot sizes and customer behaviours."""
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from policies import POLICIES, saved_customers
from simulate import World, draw, run_trial

OUT = Path(__file__).resolve().parents[1] / "reports"
SIZES = [2_000, 5_000, 10_000, 20_000, 50_000, 100_000]
ALIGNMENTS = [-0.5, 0.0, 0.25, 0.5, 0.75, 1.0]
SPREADS = [0.005, 0.01, 0.02, 0.03]   # how much the effect differs between customers
MID_ALIGNMENT = 0.5
REPEATS = 40
SHARE = 0.20            # contact the top 20%
N_EVAL = 40_000
INK, MUTED = "#191919", "#666666"


def simulate_all(key, worlds, repeats=REPEATS) -> pd.DataFrame:
    """`worlds` maps each value of `key` to a World."""
    rows = []
    for a, world in worlds.items():
        for size in SIZES:
            for rep in range(repeats):
                rng = np.random.default_rng([rep, size, int((a + 1) * 1000)])
                trial = run_trial(world, size, rng)
                x_new, p0, p1 = draw(world, N_EVAL, rng)
                row = {key: a, "pilot_size": size, "repeat": rep,
                       "oracle": saved_customers(p0 - p1, p0 - p1, SHARE)}
                for name, rule in POLICIES.items():
                    row[name] = saved_customers(rule(*trial, x_new), p0 - p1, SHARE)
                rows.append(row)
    return pd.DataFrame(rows)


def summarise(df: pd.DataFrame, key: str) -> pd.DataFrame:
    d = df.assign(gain=df.uplift - df.risk, uplift_wins=df.uplift > df.risk)
    g = d.groupby([key, "pilot_size"])
    out = g[["random", "risk", "uplift", "oracle", "gain", "uplift_wins"]].mean()
    out["gain_se"] = g.gain.std() / np.sqrt(g.size())
    return out.round(3).reset_index()


def heatmap(s, key, ylabel, fmt, title, file) -> None:
    t = s.pivot(index=key, columns="pilot_size", values="gain").sort_index(ascending=False)
    lim = np.abs(t.to_numpy()).max()
    cmap = LinearSegmentedColormap.from_list("d", ["#ec4647", "#efefef", "#257de0"])
    fig, ax = plt.subplots(figsize=(8.6, 1.6 + 0.57 * len(t)), dpi=150)
    ax.imshow(t, cmap=cmap, vmin=-lim, vmax=lim, aspect="auto")
    for i in range(t.shape[0]):
        for j in range(t.shape[1]):
            v = t.iloc[i, j]
            ax.text(j, i, f"{v:+.0f}", ha="center", va="center", fontsize=11,
                    color="white" if abs(v) > 0.62 * lim else INK)
    ax.set_xticks(range(t.shape[1]), [f"{c:,}" for c in t.columns])
    ax.set_yticks(range(t.shape[0]), [fmt(r) for r in t.index])
    ax.set_xlabel("Customers in the pilot test", color=MUTED)
    ax.set_ylabel(ylabel, color=MUTED)
    ax.tick_params(length=0, colors=MUTED)
    ax.spines[:].set_visible(False)
    ax.set_xticks(np.arange(-.5, t.shape[1]), minor=True); ax.set_yticks(np.arange(-.5, t.shape[0]), minor=True)
    ax.grid(which="minor", color="white", lw=2); ax.tick_params(which="minor", length=0)
    ax.set_title(title + "\n",
                 loc="left", fontsize=12, fontweight="bold", color=INK)
    ax.text(0, 1.03, "Extra customers kept per 1,000 contacted. Blue: uplift better. Red: churn-risk model better. Simulated.",
            transform=ax.transAxes, color=MUTED, fontsize=9)
    fig.tight_layout(); fig.savefig(OUT / file); plt.close(fig)


def learning_curve(s: pd.DataFrame, a: float) -> None:
    d = s[s.alignment == a]
    fig, ax = plt.subplots(figsize=(8.6, 4.4), dpi=150)
    for col, color, ls, label in (("oracle", "#a8a8a8", "--", "best possible"), ("uplift", "#257de0", "-", "uplift model"),
                                  ("risk", "#f47230", "-", "churn-risk model"), ("random", "#a8a8a8", "-", "random")):
        ax.plot(range(len(d)), d[col], color=color, ls=ls, lw=2)
        ax.text(len(d) - 0.92, d[col].iloc[-1], label, va="center", color=INK, fontsize=9)
    ax.set_xticks(range(len(d)), [f"{v:,}" for v in d.pilot_size]); ax.set_xlim(0, len(d) - 0.95)
    ax.set_ylim(0); ax.set_xlabel("Customers in the pilot test", color=MUTED)
    ax.set_ylabel("Customers kept per 1,000 contacted", color=MUTED)
    ax.spines[["top", "right"]].set_visible(False); ax.spines[["left", "bottom"]].set_color("#d0d0d0")
    ax.tick_params(length=0, colors=MUTED)
    ax.set_title(f"A bigger pilot helps uplift, not the churn-risk model (alignment {a:+.2f})", loc="left",
                 fontsize=12, fontweight="bold", color=INK, pad=12)
    fig.tight_layout(); fig.savefig(OUT / "learning_curve.png"); plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    s = summarise(simulate_all("alignment", {a: World(alignment=a) for a in ALIGNMENTS}), "alignment")
    s.to_csv(OUT / "by_alignment.csv", index=False)
    heatmap(s, "alignment", "Do risky customers respond better?\n(+1 = always, 0 = unrelated)",
            lambda v: f"{v:+.2f}", "Uplift wins, unless the riskiest customers are also the easiest to save",
            "by_alignment.png")
    learning_curve(s, 0.25)
    e = summarise(simulate_all("effect_spread", {v: World(alignment=MID_ALIGNMENT, effect_spread=v)
                                                 for v in SPREADS}), "effect_spread")
    e.to_csv(OUT / "by_effect_spread.csv", index=False)
    heatmap(e, "effect_spread", "Spread of the offer's effect\n(percentage points)",
            lambda v: f"{v * 100:.1f}", "When customers react alike, uplift needs a much bigger pilot",
            "by_effect_spread.png")
    print(s.to_string(index=False)); print(e.to_string(index=False))
