"""Test of the whole vision part together: leaf check + classifier + confidence rule.

The other scripts test each part alone. This one counts what the app would really show
("Sure", "A or B", "retake", "not a cotton leaf") and how often it is right.
Also: 95% bootstrap intervals for the test scores of both CNN versions.

Outputs: results/system_test.csv, results/test_intervals.csv
Run from the project folder:  python src/system_test.py   (after src/unknown_check.py)
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from classifier import load_model
from unknown_check import CACHE, similarity

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
SEED, RESAMPLES = 42, 2000


def system_rows():
    """One row per photo group: before (classifier only) and now (with the leaf check)."""
    _, info = load_model()
    rule, classes = info["unknown_check"], np.array(info["classes"])
    high, low = info["thresholds"]["high"], info["thresholds"]["low"]
    rows = []
    with np.load(CACHE) as saved:      # features made by src/unknown_check.py
        train = saved["train_f"]
        for split, name in [("test", "SAR-CLD test"), ("ewu_external", "EWU")]:
            label = pd.read_csv(ROOT / f"data/splits/{split}.csv")["class"].to_numpy()
            f, p = saved[f"{split}_f"], saved[f"{split}_p"]
            top = p.max(axis=1)
            order = classes[np.argsort(-p, axis=1)]
            right1 = order[:, 0] == label
            right2 = right1 | (order[:, 1] == label)
            cotton = f @ rule["weights"] + rule["offset"] >= 0
            familiar = similarity(f, train) >= rule["threshold"]
            known = np.isin(label, classes)
            for part, group in [("known classes", known), ("unknown diseases", ~known)]:
                if not group.any():
                    continue
                before = group & (top >= high)
                sure = before & cotton & familiar
                retake = group & cotton & (top < low)
                medium = group & cotton & ~sure & ~retake
                rows.append({"photos": f"{name}, {part}", "n": group.sum(),
                             "sure_before": before.sum(),
                             "sure_wrong_before": (before & ~right1).sum(),
                             "sure": sure.sum(), "sure_wrong": (sure & ~right1).sum(),
                             "a_or_b": medium.sum(), "a_or_b_right": (medium & right2).sum(),
                             "retake": retake.sum(), "refused": (group & ~cotton).sum()})
    return pd.DataFrame(rows)


def intervals():
    """95% bootstrap interval of accuracy and macro-F1 on the SAR-CLD test split."""
    rows = []
    for run in ["small_noaug", "small_aug"]:
        table = pd.read_csv(RESULTS / f"probs_{run}_test.csv")
        true, pred = table["true"].to_numpy(), table["pred"].to_numpy()
        rng = np.random.RandomState(SEED)
        acc, f1 = [], []
        for _ in range(RESAMPLES):
            i = rng.randint(0, len(true), len(true))
            acc.append((true[i] == pred[i]).mean())
            f1.append(f1_score(true[i], pred[i], average="macro"))
        (a_low, a_high), (f_low, f_high) = (np.percentile(v, [2.5, 97.5]) for v in (acc, f1))
        rows.append({"model": run, "accuracy_low": a_low, "accuracy_high": a_high,
                     "macro_f1_low": f_low, "macro_f1_high": f_high})
    return pd.DataFrame(rows).round(3)


def main():
    for name, table in [("system_test", system_rows()), ("test_intervals", intervals())]:
        table.to_csv(RESULTS / f"{name}.csv", index=False)
        print(table.to_string(index=False), "\n")


if __name__ == "__main__":
    main()
