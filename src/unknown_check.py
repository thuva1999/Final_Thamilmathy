"""Step 10: the "not a cotton leaf" check (runs before the diagnosis).

Why: the classifier knows only 7 cotton classes and softmax always adds up to 100%, so an
apple leaf also gets a cotton disease, often with high confidence.

Idea: look at the 576 features the network makes from a photo (after pooling).
Three rules are compared:
  confidence : reject if the top-1 softmax probability is low (what the app had before)
  distance   : reject if the photo is far from its 5 nearest cotton training photos
  classifier : logistic regression "cotton / not cotton" on the features

Data (fair split):
  cotton     : SAR-CLD train (fit), val (threshold), test (report)
  other leaf : PlantDoc, IIT Gandhinagar, CC BY 4.0, https://arxiv.org/abs/1911.10317
               train photos (fit) and test photos (report). Apple, grape and corn are
               NEVER used to fit the rule, so they show how it works on unseen plants.
  EWU        : cotton from another dataset; only reported, never used to fit or choose.

To compare the rules, every threshold accepts 95% of the cotton VALIDATION photos.
The app uses the DISTANCE rule (it needs no photos of other plants to learn from) with a
more relaxed threshold: at most 10% of the PlantDoc train photos (seen plants only) may
pass. The strict threshold refused too many blurred or very close photos of real cotton.

Outputs:
  results/unknown_check.csv            accepted / rejected share per rule and photo group
  results/fig_unknown_check.png        the same as a figure
  results/unknown_check_diagnosis.csv  accuracy of the diagnosis: accepted vs refused photos
  models/unknown_check.npz             the chosen rule, used by the app

Run from the project folder:  python src/unknown_check.py
"""
from pathlib import Path

import matplotlib
import matplotlib.ticker
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from classifier import load_model, prepare

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
PLANTDOC = ROOT / "data/raw/plantdoc/repo"
CACHE = ROOT / "data/cache/unknown_features.npz"
RESULTS = ROOT / "results"
RULE_FILE = ROOT / "models/unknown_check.npz"
UNSEEN = ("apple", "grape", "corn")     # plants kept out of fitting
KEEP_COTTON = 0.95                      # share of cotton validation photos to accept
MAX_OTHER = 0.10                        # app rule: share of other leaves that may pass
APP_RULE = "distance (app)"
BOTH = "app: check + confidence"        # a confident diagnosis needs both
SEED = 42


def plantdoc_files(part):
    """PlantDoc photos of one part ('train' or 'test') with their plant name."""
    rows = []
    for path in sorted((PLANTDOC / part).rglob("*")):
        if path.suffix.lower() in (".jpg", ".jpeg", ".png"):
            rows.append({"path": str(path), "plant": path.parent.name.split()[0].lower()})
    return pd.DataFrame(rows)


@torch.no_grad()
def features(paths, model, info):
    """576 features and 7 class probabilities for every photo."""
    feats, probs = [], []
    for start in range(0, len(paths), 32):
        batch = []
        for path in paths[start:start + 32]:
            with Image.open(path) as image:
                batch.append(info["transform"](prepare(image)))
        f = model.avgpool(model.features(torch.stack(batch))).flatten(1)
        feats.append(f.numpy())
        probs.append(torch.softmax(model.classifier(f), dim=1).numpy())
    return np.concatenate(feats), np.concatenate(probs)


def load_groups():
    """Features of all photo groups (cached, because this takes a few minutes)."""
    groups = {}
    for name in ["train", "val", "test", "ewu_external"]:
        groups[name] = pd.read_csv(ROOT / f"data/splits/{name}.csv")
        groups[name]["path"] = [str(ROOT / p) for p in groups[name]["path"]]
    groups["other_train"] = plantdoc_files("train")
    groups["other_test"] = plantdoc_files("test")
    if CACHE.exists():
        saved = np.load(CACHE)
        if all(len(saved[f"{n}_f"]) == len(d) for n, d in groups.items()):
            return groups, {n: (saved[f"{n}_f"], saved[f"{n}_p"]) for n in groups}
    model, info = load_model()
    data = {}
    for name, table in groups.items():
        data[name] = features(list(table["path"]), model, info)
        print(f"features: {name} {len(table)}")
    CACHE.parent.mkdir(exist_ok=True)
    np.savez(CACHE, **{f"{n}_f": d[0] for n, d in data.items()},
             **{f"{n}_p": d[1] for n, d in data.items()})
    return groups, data


def unit(f):
    return f / np.linalg.norm(f, axis=1, keepdims=True)


def make_rules(groups, data):
    """The three rules: name -> function(features, probabilities) -> cotton score."""
    train = data["train"][0]
    neighbours = NearestNeighbors(n_neighbors=5, metric="cosine").fit(unit(train))
    seen = ~groups["other_train"]["plant"].isin(UNSEEN).to_numpy()
    other = data["other_train"][0][seen]
    scaler = StandardScaler().fit(np.concatenate([train, other]))
    logistic = LogisticRegression(C=0.01, class_weight="balanced", max_iter=5000,
                                  random_state=SEED)
    logistic.fit(scaler.transform(np.concatenate([train, other])),
                 np.r_[np.ones(len(train)), np.zeros(len(other))])
    rules = {
        "confidence": lambda f, p: p.max(axis=1),
        "distance": lambda f, p: 1 - neighbours.kneighbors(unit(f))[0].mean(axis=1),
        "classifier": lambda f, p: logistic.decision_function(scaler.transform(f)),
    }
    return rules


def diagnosis_table(groups, data, score, threshold):
    """Is the diagnosis right more often for accepted photos than for refused ones?"""
    classes = np.array(load_model()[1]["classes"])
    rows = []
    for name, label in [("test", "Cotton test (SAR-CLD)"), ("ewu_external", "EWU, shared classes")]:
        known = groups[name]["class"].isin(classes).to_numpy()
        f, p = data[name][0][known], data[name][1][known]
        correct = classes[p.argmax(axis=1)] == groups[name]["class"][known].to_numpy()
        accepted = score(f, p) >= threshold
        rows.append({"photos": label, "n": len(f), "accepted": accepted.mean(),
                     "accuracy_all": correct.mean(), "accuracy_accepted": correct[accepted].mean(),
                     "accuracy_refused": correct[~accepted].mean(), "n_refused": (~accepted).sum()})
    table = pd.DataFrame(rows).round(3)
    table.to_csv(RESULTS / "unknown_check_diagnosis.csv", index=False)
    print(table.to_string(index=False))


def plot(table):
    """Share of photos accepted as cotton: old rule vs the rule in the app."""
    old = table[table["rule"] == "confidence"]
    new = table[table["rule"] == BOTH]
    y = np.arange(len(old))
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for offset, part, colour, label in [(-0.19, old, "#f47230", "Before: confidence only"),
                                        (0.19, new, "#257de0", "Now: cotton leaf check + confidence")]:
        bars = ax.barh(y + offset, part["accepted"], height=0.34, color=colour, label=label)
        ax.bar_label(bars, [f"{v:.0%}" for v in part["accepted"]], padding=3, fontsize=9)
    ax.set_yticks(y, [f"{p.strip()} (n={n})" for p, n in zip(old["photos"], old["n"])])
    ax.invert_yaxis()
    ax.set_xlim(0, 1.1)
    ax.set_xlabel("Share of photos that get a confident diagnosis")
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.4, -0.16), ncol=2, frameon=False)
    fig.savefig(RESULTS / "fig_unknown_check.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    groups, data = load_groups()
    rules = make_rules(groups, data)
    plant = groups["other_test"]["plant"].to_numpy()
    f_other, p_other = data["other_test"]
    unseen = np.isin(plant, UNSEEN)
    sets = {
        "Cotton test (SAR-CLD)": data["test"],
        "Cotton, other dataset (EWU)": data["ewu_external"],
        "Other leaves, seen plants": (f_other[~unseen], p_other[~unseen]),
        "Other leaves, unseen plants": (f_other[unseen], p_other[unseen]),
        "  of these: apple": (f_other[plant == "apple"], p_other[plant == "apple"]),
    }
    thresholds = {r: float(np.quantile(s(*data["val"]), 1 - KEEP_COTTON))
                  for r, s in rules.items()}
    seen = ~groups["other_train"]["plant"].isin(UNSEEN).to_numpy()
    other_dev = tuple(x[seen] for x in data["other_train"])
    rules[APP_RULE] = rules["distance"]
    thresholds[APP_RULE] = float(np.quantile(rules["distance"](*other_dev), 1 - MAX_OTHER))
    high = load_model()[1]["thresholds"]["high"]
    rows = []
    for rule, score in rules.items():
        for name, (f, p) in sets.items():
            accepted = score(f, p) >= thresholds[rule]
            rows.append({"rule": rule, "photos": name, "n": len(f),
                         "accepted": round(float(accepted.mean()), 3),
                         "rejected": round(float(1 - accepted.mean()), 3)})
            if rule == APP_RULE:
                both = (accepted & (p.max(axis=1) >= high)).mean()
                rows.append({"rule": BOTH, "photos": name, "n": len(f),
                             "accepted": round(float(both), 3),
                             "rejected": round(float(1 - both), 3)})
    table = pd.DataFrame(rows)
    table.to_csv(RESULTS / "unknown_check.csv", index=False)
    plot(table)
    diagnosis_table(groups, data, rules[APP_RULE], thresholds[APP_RULE])
    # For the app: the cotton training features (length 1, small number format) + threshold
    np.savez_compressed(RULE_FILE, train=unit(data["train"][0]).astype(np.float16),
                        threshold=thresholds[APP_RULE], neighbours=5)
    print(table.pivot(index="photos", columns="rule", values="accepted")
          .loc[list(sets), list(rules) + [BOTH]].to_string())
    print("thresholds:", {r: round(t, 4) for r, t in thresholds.items()})


if __name__ == "__main__":
    main()
