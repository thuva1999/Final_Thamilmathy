"""Step 10: the "not a cotton leaf" check (runs before the diagnosis).

Why: the classifier knows only 7 cotton classes and softmax always adds up to 100%, so an
apple leaf also gets a cotton disease, often with high confidence.

Two checks use the 576 features the network makes from a photo (after pooling):
  1. cotton check   : logistic regression "cotton / other leaf". It also learns from altered
                      copies (zoomed, blurred, dark, bright, colour shift), because real
                      phone photos differ from the dataset. Not cotton -> no diagnosis.
  2. familiar check : average similarity to the 5 nearest cotton training photos. Cotton but
                      not familiar -> the app never says "Sure", only "possibly A or B".
(The first version used check 2 alone to refuse photos: it refused most cotton leaves that
were not close-ups like the training photos.)

Data (fair split):
  cotton     : SAR-CLD train (fit), val (development), test (report)
  other leaf : PlantDoc, IIT Gandhinagar, CC BY 4.0, https://arxiv.org/abs/1911.10317
               train photos: 75% fit, 25% threshold; test photos: report. Apple, grape and
               corn are NEVER used to fit or set thresholds (= unseen plants).
  EWU        : cotton from another dataset; only reported, never used to fit.

Outputs:
  results/unknown_check.csv            share refused / unsure / sure, per photo group
  results/fig_unknown_check.png        cotton and other leaves: first version vs now
  results/unknown_check_diagnosis.csv  accuracy of the diagnosis: familiar or not
  models/unknown_check.npz             both checks, used by the app

Run from the project folder:  python src/unknown_check.py
"""
import random
from pathlib import Path

import matplotlib
import matplotlib.ticker
import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageEnhance, ImageFilter
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from classifier import load_model, prepare

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
PLANTDOC = ROOT / "data/raw/plantdoc/repo"
CACHE = ROOT / "data/cache/unknown_features.npz"
CACHE_ALTERED = ROOT / "data/cache/unknown_features_altered.npz"
RESULTS = ROOT / "results"
RULE_FILE = ROOT / "models/unknown_check.npz"
UNSEEN = ("apple", "grape", "corn")     # plants kept out of fitting
MAX_OTHER = 0.05          # cotton check: share of other leaves that may pass
MAX_FAMILIAR = 0.10       # familiar check: share of other leaves that may look familiar
NEIGHBOURS = 5
SEED = 42


def plantdoc_files(part):
    """PlantDoc photos of one part ('train' or 'test') with their plant name."""
    rows = []
    for path in sorted((PLANTDOC / part).rglob("*")):
        if path.suffix.lower() in (".jpg", ".jpeg", ".png"):
            rows.append({"path": str(path), "plant": path.parent.name.split()[0].lower()})
    return pd.DataFrame(rows)


@torch.no_grad()
def features(paths, model, info, change=lambda image: image):
    """576 features and 7 class probabilities for every photo (after an optional change)."""
    feats, probs = [], []
    for start in range(0, len(paths), 32):
        batch = []
        for path in paths[start:start + 32]:
            with Image.open(path) as image:
                batch.append(info["transform"](change(prepare(image))))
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


def centre_crop(image, share):
    side = int(min(image.size) * share)
    x, y = (image.width - side) // 2, (image.height - side) // 2
    return image.crop((x, y, x + side, y + side))


# Fixed changes, only for testing: what can go wrong with a phone photo
ALTERED = {
    "very close (40% crop)": lambda im: centre_crop(im, 0.4),
    "blurred": lambda im: im.filter(ImageFilter.GaussianBlur(im.width / 130)),
    "dark": lambda im: ImageEnhance.Brightness(im).enhance(0.55),
    "too bright": lambda im: ImageEnhance.Brightness(im).enhance(1.6),
}


def random_change(image, rng):
    """Random zoom, blur, light, colour and rotation, for the training photos."""
    image = image.copy()
    image.thumbnail((500, 500))
    if rng.random() < 0.6:
        side = int(min(image.size) * rng.uniform(0.4, 1))
        x, y = rng.randint(0, image.width - side), rng.randint(0, image.height - side)
        image = image.crop((x, y, x + side, y + side))
    if rng.random() < 0.5:
        image = image.filter(ImageFilter.GaussianBlur(rng.uniform(0.5, 4) * image.width / 500))
    image = ImageEnhance.Brightness(image).enhance(rng.uniform(0.5, 1.6))
    image = ImageEnhance.Color(image).enhance(rng.uniform(0.6, 1.4))
    image = ImageEnhance.Contrast(image).enhance(rng.uniform(0.7, 1.3))
    warm = np.array([rng.uniform(0.85, 1.15), 1, rng.uniform(0.85, 1.15)])
    image = Image.fromarray((np.asarray(image) * warm).clip(0, 255).astype("uint8"))
    return image.rotate(rng.choice([0, 90, 180, 270]), expand=True)


def load_altered(groups):
    """Features of altered photos: 2 random copies (training), 1 per fixed change (test)."""
    if CACHE_ALTERED.exists():
        with np.load(CACHE_ALTERED) as saved:
            return {name: (saved[f"{name}_f"], saved[f"{name}_p"])
                    for name in sorted({k[:-2] for k in saved.files})}
    model, info = load_model()
    rng = random.Random(SEED)
    data = {}
    for name in ["train", "other_train"]:
        paths = [p for p in groups[name]["path"] for _ in range(2)]
        data[name] = features(paths, model, info, lambda im: random_change(im, rng))
    for name, change in ALTERED.items():
        data[name] = features(list(groups["test"]["path"]), model, info, change)
    np.savez(CACHE_ALTERED, **{f"{n}_f": d[0] for n, d in data.items()},
             **{f"{n}_p": d[1] for n, d in data.items()})
    return data


def fit_cotton_check(groups, data, altered, dev):
    """Logistic regression -> weights and offset; score >= 0 means cotton."""
    seen = ~groups["other_train"]["plant"].isin(UNSEEN).to_numpy()
    fit = seen & ~dev
    cotton = np.concatenate([data["train"][0], altered["train"][0]])
    other = np.concatenate([data["other_train"][0][fit],
                            altered["other_train"][0][np.repeat(fit, 2)]])
    x = np.concatenate([cotton, other])
    scaler = StandardScaler().fit(x)
    logistic = LogisticRegression(C=0.01, class_weight="balanced", max_iter=5000,
                                  random_state=SEED)
    logistic.fit(scaler.transform(x), np.r_[np.ones(len(cotton)), np.zeros(len(other))])
    weights = logistic.coef_[0] / scaler.scale_
    offset = logistic.intercept_[0] - weights @ scaler.mean_
    scores = data["other_train"][0][seen & dev] @ weights + offset
    return weights, offset - np.quantile(scores, 1 - MAX_OTHER)


def similarity(f, train):
    """Average cosine similarity to the 5 nearest cotton training photos."""
    return np.sort(unit(f) @ unit(train).T, axis=1)[:, -NEIGHBOURS:].mean(axis=1)


def plot(table):
    """Photos refused as 'not cotton': first version vs now."""
    y = np.arange(len(table))
    fig, ax = plt.subplots(figsize=(8, 5.6))
    for offset, column, colour, label in [
            (-0.19, "refused_first_version", "#f47230", "First version (similarity only)"),
            (0.19, "refused", "#257de0", "Now (trained on altered photos too)")]:
        bars = ax.barh(y + offset, table[column], height=0.34, color=colour, label=label)
        ax.bar_label(bars, [f"{v:.0%}" for v in table[column]], padding=3, fontsize=9)
    ax.set_yticks(y, [f"{p} (n={n})" for p, n in zip(table["photos"], table["n"])])
    ax.invert_yaxis()
    ax.set_xlim(0, 1.1)
    ax.set_xlabel('Share of photos refused as "not a cotton leaf"')
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.4, -0.12), ncol=2, frameon=False)
    fig.savefig(RESULTS / "fig_unknown_check.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    groups, data = load_groups()
    altered = load_altered(groups)
    train = data["train"][0]
    seen = ~groups["other_train"]["plant"].isin(UNSEEN).to_numpy()
    dev = np.random.RandomState(SEED).rand(len(seen)) < 0.25
    weights, offset = fit_cotton_check(groups, data, altered, dev)
    familiar_min = float(np.quantile(similarity(data["other_train"][0][seen], train),
                                     1 - MAX_FAMILIAR))
    info = load_model()[1]
    classes, high = np.array(info["classes"]), info["thresholds"]["high"]

    plant = groups["other_test"]["plant"].to_numpy()
    f_other, p_other = data["other_test"]
    unseen = np.isin(plant, UNSEEN)
    sets = {"Cotton test (SAR-CLD)": data["test"],
            **{f"Cotton test, {name}": altered[name] for name in ALTERED},
            "Cotton, other dataset (EWU)": data["ewu_external"],
            "Other leaves, seen plants": (f_other[~unseen], p_other[~unseen]),
            "Other leaves, unseen plants": (f_other[unseen], p_other[unseen]),
            "of these: apple": (f_other[plant == "apple"], p_other[plant == "apple"])}
    rows = []
    for name, (f, p) in sets.items():
        cotton = f @ weights + offset >= 0
        familiar = similarity(f, train) >= familiar_min
        sure = cotton & familiar & (p.max(axis=1) >= high)
        rows.append({"photos": name, "n": len(f), "refused": (~cotton).mean(),
                     "shown_not_sure": (cotton & ~sure).mean(), "shown_sure": sure.mean(),
                     "refused_first_version": (~familiar).mean(),
                     "sure_without_checks": (p.max(axis=1) >= high).mean()})
    table = pd.DataFrame(rows).round(3)
    table.to_csv(RESULTS / "unknown_check.csv", index=False)
    plot(table)
    print(table.to_string(index=False))

    # Is the diagnosis right? (only photos of classes the model knows)
    rows = []
    truth = {"Cotton test (SAR-CLD)": groups["test"]["class"].to_numpy(),
             **{f"Cotton test, {n}": groups["test"]["class"].to_numpy() for n in ALTERED},
             "Cotton, other dataset (EWU)": groups["ewu_external"]["class"].to_numpy()}
    for name, label in truth.items():
        known = np.isin(label, classes)
        f, p, label = sets[name][0][known], sets[name][1][known], label[known]
        order = classes[np.argsort(-p, axis=1)]
        top1, top2 = order[:, 0] == label, (order[:, :2] == label[:, None]).any(axis=1)
        cotton = f @ weights + offset >= 0
        familiar = similarity(f, train) >= familiar_min
        for part, mask in [("familiar", cotton & familiar), ("unfamiliar", cotton & ~familiar)]:
            if mask.any():
                rows.append({"photos": name, "part": part, "n": mask.sum(),
                             "top1_correct": top1[mask].mean(), "top2_correct": top2[mask].mean()})
    diagnosis = pd.DataFrame(rows).round(3)
    diagnosis.to_csv(RESULTS / "unknown_check_diagnosis.csv", index=False)
    print(diagnosis.to_string(index=False))

    np.savez_compressed(RULE_FILE, weights=weights.astype(np.float32), offset=offset,
                        train=unit(train).astype(np.float16), threshold=familiar_min,
                        neighbours=NEIGHBOURS)


if __name__ == "__main__":
    main()
