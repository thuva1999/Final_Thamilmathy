"""Step 8b: the remaining report figures + one file with all headline numbers.

Reads only the CSV files already in results/ (no training, no images needed).
Run from the project folder:  python src/report_figures.py

Makes (in results/):
  fig_model_comparison.png   test macro-F1 of all models (baselines vs. CNN)
  fig_per_class_recall.png   recall per class: random forest vs. both CNNs
  fig_domain_shift.png       same classes, SAR-CLD test vs. EWU photos
  fig_confidence_bands.png   share of high / medium / low answers per dataset
  fig_pipeline.png           the system: photo -> classifier -> rule -> RAG -> advice
  report_numbers.md          every number the report needs, with its source file
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"

TEXT_COLOR, MUTED_COLOR, GRID_COLOR = "#0b0b0b", "#52514e", "#e4e3df"
# Categorical slots in fixed order (checked with the colour-blindness validator)
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
# One-hue ordinal ramp for high / medium / low (dark = more confident)
BAND_COLORS = {"high": "#1b64be", "medium": "#6aabf1", "low": "#b6d5f8"}

MODEL_NAMES = {"majority_class": "Majority class", "random_forest": "Random forest\n(colour + texture)",
               "cnn_small_noaug": "MobileNetV3\nno augmentation",
               "cnn_small_aug": "MobileNetV3\nwith augmentation (app)"}


def style(ax, title, grid_axis="x"):
    """Shared look: left title, light grid, no top/right frame."""
    ax.set_title(title, loc="left", fontsize=11, color=TEXT_COLOR)
    ax.grid(axis=grid_axis, color=GRID_COLOR, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED_COLOR, labelsize=9)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    for side in ["left", "bottom"]:
        ax.spines[side].set_color(GRID_COLOR)


def save(fig, name):
    fig.tight_layout()
    fig.savefig(RESULTS / name, dpi=150)
    plt.close(fig)
    print("saved results/" + name)


# ---------- Figures ----------

def model_comparison():
    df = pd.read_csv(RESULTS / "model_comparison.csv")
    labels = [MODEL_NAMES[n] for n in df["name"]][::-1]
    values = df["macro_f1"].tolist()[::-1]
    fig, ax = plt.subplots(figsize=(7, 3.4))
    bars = ax.barh(labels, values, color=BLUE, height=0.55)
    ax.bar_label(bars, fmt="%.3f", fontsize=9, color=TEXT_COLOR, padding=3)
    ax.set_xlim(0, 1.08)
    ax.set_xlabel("Macro-F1 on the SAR-CLD-2024 test split (319 photos)", color=MUTED_COLOR)
    style(ax, "The fine-tuned CNN beats both baselines")
    save(fig, "fig_model_comparison.png")


def per_class_recall():
    rf = pd.read_csv(RESULTS / "baseline_per_class_recall.csv").set_index("class")
    noaug = pd.read_csv(RESULTS / "cnn_per_class_recall_small_noaug.csv").set_index("class")
    aug = pd.read_csv(RESULTS / "cnn_per_class_recall_small_aug.csv").set_index("class")
    classes = rf.index.tolist()
    series = [("Random forest", rf["random_forest"], ORANGE),
              ("CNN, no augmentation", noaug["recall"], AQUA),
              ("CNN with augmentation (app)", aug["recall"], BLUE)]
    y = np.arange(len(classes))[::-1]
    height = 0.26
    fig, ax = plt.subplots(figsize=(7.5, 5.6))
    for i, (label, values, color) in enumerate(series):
        bars = ax.barh(y + (1 - i) * (height + 0.02), values.loc[classes], height,
                       color=color, label=label)
        ax.bar_label(bars, fmt="%.2f", fontsize=7, color=TEXT_COLOR, padding=2)
    ax.set_yticks(y, classes)
    ax.set_xlim(0, 1.12)
    ax.set_xlabel("Recall on the test split (share of each class found)", color=MUTED_COLOR)
    style(ax, "Recall per class")
    ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.12),
              ncol=3)
    save(fig, "fig_per_class_recall.png")


def domain_shift():
    df = pd.read_csv(RESULTS / "external_test.csv")
    models = ["cnn_small_noaug", "cnn_small_aug"]
    x = np.arange(len(models))
    width = 0.36
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    for i, (dataset, label, color) in enumerate([
            ("SAR-CLD test", "SAR-CLD-2024 test (same source as training, 75 photos)", BLUE),
            ("EWU external", "East West University photos (350 photos)", ORANGE)]):
        values = [df[(df["model"] == m) & (df["dataset"] == dataset)]["macro_f1"].iloc[0]
                  for m in models]
        bars = ax.bar(x + (i - 0.5) * (width + 0.02), values, width, color=color, label=label)
        ax.bar_label(bars, fmt="%.2f", fontsize=9, color=TEXT_COLOR, padding=2)
    ax.set_xticks(x, [MODEL_NAMES[m].replace("\n", " ") for m in models])
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("Macro-F1 (Bacterial Blight + Healthy Leaf)", color=MUTED_COLOR)
    style(ax, "Big drop on photos from another source", grid_axis="y")
    ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    save(fig, "fig_domain_shift.png")


def confidence_bands():
    df = pd.read_csv(RESULTS / "confidence_bands.csv")
    df = df[df["dataset"] != "SAR-CLD validation"].iloc[::-1]
    names = {"SAR-CLD test": "SAR-CLD test", "EWU shared classes": "EWU, known classes",
             "EWU unseen diseases": "EWU, unknown diseases"}
    fig, ax = plt.subplots(figsize=(7.5, 3.2))
    for row_i, r in enumerate(df.itertuples()):
        left = 0
        for band in ["high", "medium", "low"]:
            share = getattr(r, f"share_{band}")
            ax.barh(row_i, share, left=left, color=BAND_COLORS[band], height=0.55,
                    edgecolor="white", linewidth=2,
                    label=band.capitalize() if row_i == 0 else None)
            if share >= 0.06:
                ax.text(left + share / 2, row_i, f"{share:.0%}", ha="center", va="center",
                        fontsize=8, color="white" if band != "low" else TEXT_COLOR)
            left += share
        note = (f"{r.accuracy_high:.0%} of 'high' correct" if pd.notna(r.accuracy_high)
                else "no correct class exists")
        ax.text(1.02, row_i, note, va="center", fontsize=8, color=MUTED_COLOR)
    ax.set_yticks(range(len(df)), [names[d] for d in df["dataset"]])
    ax.set_xlim(0, 1.32)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1], ["0%", "25%", "50%", "75%", "100%"])
    ax.set_xlabel("Share of photos per confidence band", color=MUTED_COLOR)
    style(ax, "Confidence rule: 'high' is reliable in-domain, not on other photos")
    ax.legend(frameon=False, fontsize=8, ncol=3, loc="upper center",
              bbox_to_anchor=(0.4, -0.25))
    save(fig, "fig_confidence_bands.png")


def pipeline():
    """Boxes and arrows: the two AI parts and how the first feeds the second."""
    steps = [
        ("Photo", "one cotton leaf\n(camera or upload)", "#f3f2ef"),
        ("Leaf check", "not cotton: no\ndiagnosis; unfamiliar\nphoto: never 'Sure'", "#d8e8fb"),
        ("Classifier", "MobileNetV3-Small\n7 classes, top-3 +\nconfidence", "#d8e8fb"),
        ("Confidence rule", "high ≥ 0.75: diagnosis\n0.5–0.75: 'A or B'\n< 0.5: retake photo",
         "#d8e8fb"),
        ("Retrieval", "knowledge-base rows\nfor the class\n(exact map, else\nembeddings)",
         "#fde3d4"),
        ("LLM (Gemini)", "4-part advice in\nEnglish / Uzbek /\nRussian, cites rows", "#fde3d4"),
        ("Safety check", "numbers not in rows?\n→ show table rows\n(also if no AI)", "#fde3d4"),
    ]
    fig, ax = plt.subplots(figsize=(12.8, 2.9))
    ax.set_xlim(0, len(steps) * 1.8)
    ax.set_ylim(-0.6, 1.9)
    ax.axis("off")
    for i, (title, body, color) in enumerate(steps):
        x = i * 1.8 + 0.1
        ax.add_patch(FancyBboxPatch((x, 0), 1.5, 1.35, boxstyle="round,pad=0.02,rounding_size=0.08",
                                    facecolor=color, edgecolor="#9c9b97", linewidth=0.8))
        ax.text(x + 0.75, 1.17, title, ha="center", va="center", fontsize=9.5,
                fontweight="bold", color=TEXT_COLOR)
        ax.text(x + 0.75, 0.55, body, ha="center", va="center", fontsize=7.8, color=TEXT_COLOR)
        if i < len(steps) - 1:
            ax.add_patch(FancyArrowPatch((x + 1.53, 0.67), (x + 1.87, 0.67),
                                         arrowstyle="-|>", mutation_scale=12, color=MUTED_COLOR))
    ax.text(0.1 + 2 * 1.8 + 0.75, 1.65, "Area 4: computer vision (built and evaluated by me)",
            ha="center", fontsize=9, color="#1b64be")
    ax.text(0.1 + 5 * 1.8 + 0.75, 1.65, "Area 5: language model with retrieval (RAG)",
            ha="center", fontsize=9, color="#b8501f")
    ax.text(len(steps) * 0.9, -0.4, "Streamlit app shows: class, confidence, runner-up, "
            "advice, source rows, 'not a replacement for an agronomist'",
            ha="center", fontsize=8.5, color=MUTED_COLOR)
    save(fig, "fig_pipeline.png")


# ---------- All numbers in one file ----------

def report_numbers():
    split = pd.read_csv(RESULTS / "split_counts.csv")
    comp = pd.read_csv(RESULTS / "model_comparison.csv")
    cnn = pd.read_csv(RESULTS / "cnn_metrics.csv")
    ext = pd.read_csv(RESULTS / "external_test.csv")
    bands = pd.read_csv(RESULTS / "confidence_bands.csv")
    dups = pd.read_csv(RESULTS / "duplicate_pairs.csv")

    def md(df):
        """A table as Markdown (no extra library needed)."""
        rows = [list(df.columns), ["---"] * len(df.columns)]
        rows += [["" if pd.isna(v) else str(v) for v in r] for r in df.itertuples(index=False)]
        return "\n".join("| " + " | ".join(map(str, r)) + " |" for r in rows)

    totals = split[split["class"] == "TOTAL"].iloc[0]
    lines = [
        "# CottonCare: numbers for the report",
        "Made by `src/report_figures.py` from the CSV files in `results/`.\n",
        "## Data",
        f"- SAR-CLD-2024 originals after cleaning: train {totals['train']}, "
        f"val {totals['val']}, test {totals['test']} (seed 42, grouped by near-duplicates).",
        f"- Near-duplicate pairs found (pHash distance ≤ 4): {len(dups)}; "
        f"cross-class pairs: {int((dups['label'] == 'DIFFERENT class').sum())}.",
        "- Source: `split_counts.csv`, `duplicate_pairs.csv`, `data_summary.txt`.\n",
        "## Classifier (SAR-CLD-2024 test split)", md(comp.round(3)),
        "\nTraining (CPU): " + "; ".join(
            f"{r.name}: best epoch {r.best_epoch}, {r.train_minutes} min"
            for r in cnn[cnn["split"] == "test"].itertuples()) + "\n",
        "## External test (shared classes: Bacterial Blight, Healthy Leaf)", md(ext),
        "\n## Confidence rule (app model)", md(bands),
        "\nThresholds: high if top-1 ≥ 0.7538 (≥ 98% accuracy on validation); low if < 0.5.\n",
    ]
    auto = RESULTS / "advice_auto_checks.csv"
    if auto.exists():
        lines += ["## Advice: automatic checks (20 cases)", md(pd.read_csv(auto)), ""]
    rating = RESULTS / "advice_rating_summary.csv"
    if rating.exists():
        lines += ["## Advice: ratings (1-5)", md(pd.read_csv(rating)), ""]
    lines += ["## Figures",
              "| File | Shows |", "|---|---|",
              "| fig_pipeline.png | system overview (two AI areas) |",
              "| class_counts.png, example_grid.png | data |",
              "| duplicate_examples.png | data problem: near-duplicates / label conflicts |",
              "| fig_model_comparison.png | baselines vs. CNN |",
              "| fig_per_class_recall.png | recall per class |",
              "| confusion_cnn_small_aug_test.png | confusion matrix (app model) |",
              "| train_curve_small_aug.png | training curve |",
              "| fig_domain_shift.png, confusion_cnn_small_aug_ewu.png | external test drop |",
              "| gradcam_sar_test_small_aug.png, gradcam_ewu_small_aug.png | where the model looks |",
              "| coverage_curve.png, fig_confidence_bands.png | confidence rule |",
              "| advice_ratings.png | advice rating (after you rate) |",
              "| report/app_sketch.png + app screenshots | the app |"]
    (RESULTS / "report_numbers.md").write_text("\n".join(lines), encoding="utf-8")
    print("saved results/report_numbers.md")


def main():
    model_comparison()
    per_class_recall()
    domain_shift()
    confidence_bands()
    pipeline()
    report_numbers()


if __name__ == "__main__":
    main()
