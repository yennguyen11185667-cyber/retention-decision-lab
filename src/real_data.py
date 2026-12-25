"""Try the same targeting rules on a REAL telecom campaign (Orange Belgium, 11,896 customers).

1. Download the CSV linked in https://github.com/TheoVerhelst/Churn-Uplift-Dataset-Paper
2. python src/real_data.py path/to/churn_uplift_anonymized.csv

Here the true effect per customer is unknown. We can only compare the churn rate of
treated and control customers inside each rule's top 20%, over many random splits.
"""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).parent))
from policies import POLICIES

SHARE, SPLITS = 0.20, 50


def main(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    y, t = (df["y"] == 1).to_numpy(), (df["t"] == 1).to_numpy()
    x = df.drop(columns=["y", "t"])
    for c in x.select_dtypes(exclude="number"):       # keep the 10 most common levels
        x[c] = x[c].where(x[c].isin(x[c].value_counts().index[:10]), "Other")
    x = pd.get_dummies(x, dtype=float)
    x = x.fillna(x.median()).to_numpy()
    rows = []
    for seed in range(SPLITS):
        tr, te = train_test_split(np.arange(len(y)), test_size=0.5, random_state=seed, stratify=2 * t + y)
        sc = StandardScaler().fit(x[tr])
        for name, rule in POLICIES.items():
            top = te[np.argsort(-rule(sc.transform(x[tr]), t[tr], y[tr], sc.transform(x[te])))[:int(len(te) * SHARE)]]
            rows.append({"rule": name, "split": seed,
                         "kept_per_1000": 1000 * (y[top][~t[top]].mean() - y[top][t[top]].mean())})
    out = pd.DataFrame(rows).groupby("rule").kept_per_1000.agg(["mean", "std"]).round(1)
    print(f"{len(y):,} customers. Churn: control {y[~t].mean():.2%}, contacted {y[t].mean():.2%}")
    print(f"Estimated customers kept per 1,000 contacted, top {SHARE:.0%}, {SPLITS} splits:")
    print(out.to_string())
    print("If the gap between rules is smaller than the std, the data cannot tell them apart.")
    return out


if __name__ == "__main__":
    main(sys.argv[1])
