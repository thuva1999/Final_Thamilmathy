"""Step 8a: advice evaluation - 20 AI answers vs. the raw knowledge-base rows.

Two commands (run from the project folder):

  python src/advice_eval.py generate   # asks Gemini for 20 answers -> results/advice_eval.csv
  python src/advice_eval.py summary    # after you filled in the ratings -> table + figure

The 20 cases: 6 disease classes x 3 languages with high confidence (18), plus 2 real
"medium" test photos ("possibly A or B"). Healthy Leaf is left out: it always gets
the same fixed message, not an AI answer.

For every case the CSV holds the AI answer, the table version the app would show
without AI, automatic checks, and EMPTY rating columns (1-5) for you and an agronomist:
  llm_correctness  - does the AI answer agree with the knowledge-base rows? (5 = fully)
  llm_clarity      - would a farmer understand it? (5 = very clear)
  table_clarity    - same question for the raw table version
Open results/advice_eval_readable.md to read the cases comfortably.
"""
import argparse
import re
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from advisor import (TEXT, class_label, context_text, fallback_advice, fallback_compare,
                     llm_advice, llm_compare, unsupported_numbers)
from knowledge_base import retrieve

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
OUT_CSV = RESULTS / "advice_eval.csv"
OUT_MD = RESULTS / "advice_eval_readable.md"
PROBS_TEST = RESULTS / "probs_small_aug_test.csv"

LANGS = ["en", "uz", "ru"]
RATINGS = ["llm_correctness", "llm_clarity", "table_clarity"]
# Second rater: Claude (AI) filled these separate columns; the student's own ratings
# stay in RATINGS. The summary reports each rater and their agreement.
RATERS = {"student": RATINGS, "claude": ["claude_" + c for c in RATINGS]}
REVIEW = ["rater_comment", "agronomist_agrees", "agronomist_comment"]
PAUSE_SECONDS = 5   # between requests, to stay inside the free-tier rate limit
SEED = 42

TEXT_COLOR, MUTED_COLOR, GRID_COLOR = "#0b0b0b", "#52514e", "#e4e3df"
SERIES_COLORS = ["#257de0", "#f47230"]   # AI answer (blue), table rows (orange)


# ---------- Choosing the 20 cases ----------

def test_predictions():
    """Test-split predictions of the app model, with confidence and runner-up."""
    df = pd.read_csv(PROBS_TEST)
    prob_cols = [c for c in df.columns if c.startswith("prob_")]
    probs = df[prob_cols].to_numpy()
    order = np.argsort(-probs, axis=1)
    names = [c[5:] for c in prob_cols]
    df["confidence"] = probs.max(axis=1)
    df["runner_up"] = [names[i] for i in order[:, 1]]
    df["runner_up_prob"] = probs[np.arange(len(df)), order[:, 1]]
    return df


def choose_cases(thresholds):
    """18 high-confidence cases (6 classes x 3 languages) + 2 medium cases."""
    df = test_predictions()
    high = df[(df["confidence"] >= thresholds["high"]) & (df["true"] == df["pred"])]
    cases = []
    for cls in sorted(high["true"].unique()):
        if cls == "Healthy Leaf":
            continue
        picks = high[high["true"] == cls].sample(len(LANGS), random_state=SEED)
        for lang, r in zip(LANGS, picks.itertuples()):
            cases.append(dict(image=r.path, true_class=r.true, predicted=r.pred,
                              confidence=round(r.confidence, 3), runner_up=r.runner_up,
                              band="high", language=lang))
    medium = df[(df["confidence"] >= thresholds["low"]) &
                (df["confidence"] < thresholds["high"]) &
                (df["pred"] != "Healthy Leaf") & (df["runner_up"] != "Healthy Leaf")]
    for lang, r in zip(["en", "ru"], medium.sample(2, random_state=SEED).itertuples()):
        cases.append(dict(image=r.path, true_class=r.true, predicted=r.pred,
                          confidence=round(r.confidence, 3), runner_up=r.runner_up,
                          band="medium", language=lang))
    for i, case in enumerate(cases, start=1):
        case["case_id"] = f"A{i:02d}"
    return cases


# ---------- Generating one answer ----------

def cited_ids(text):
    return sorted(set(re.findall(r"KB\d{3}", text)))


def run_case(case):
    """Ask the LLM (same prompts as the app) and add the automatic checks."""
    lang, a, b = case["language"], case["predicted"], case["runner_up"]
    if case["band"] == "high":
        rows, _ = retrieve(a)
        table = fallback_advice(a, rows, lang).markdown
        ask = lambda: llm_advice(a, rows, lang)  # noqa: E731
    else:
        rows_a, _ = retrieve(a)
        rows_b, _ = retrieve(b)
        rows = pd.concat([rows_a[rows_a["feature"] == "Symptoms"],
                          rows_b[rows_b["feature"] == "Symptoms"]])
        table = fallback_compare(a, b, rows_a, rows_b, lang).markdown
        ask = lambda: llm_compare(a, b, rows, lang)  # noqa: E731

    start = time.time()
    try:
        answer, model, error = *ask(), ""
    except RuntimeError as e:
        answer, model, error = "", "", str(e)[:300]
    seconds = round(time.time() - start, 1)

    t = TEXT[lang]
    bad_numbers = unsupported_numbers(answer, context_text(rows)) if answer else []
    cites = cited_ids(answer)
    headings = [t["what_it_is"], t["do_now"], t["prevent"], t["agronomist"]]
    return {
        **case,
        "kb_rows": " ".join(rows["row_id"]),
        "llm_model": model,
        "seconds": seconds,
        "llm_ok": bool(answer),
        "passed_safety_check": bool(answer) and not bad_numbers,
        "unsupported_numbers": " ".join(bad_numbers),
        "cites_rows": len(cites),
        "cites_only_retrieved_rows": bool(cites) and set(cites) <= set(rows["row_id"]),
        "has_4_headings": (all(f"### {h}" in answer for h in headings)
                           if case["band"] == "high" else ""),
        "words": len(answer.split()),
        "app_would_show": "llm" if answer and not bad_numbers else "table",
        "llm_answer": answer,
        "table_version": table,
        "error": error,
        **{c: "" for c in RATINGS + REVIEW},
    }


# ---------- Commands ----------

def has_ratings(df):
    cols = [c for cols in RATERS.values() for c in cols if c in df.columns]
    return df[cols].notna().any().any()


def generate(force, retry):
    import json
    thresholds = json.loads((ROOT / "models/model_info.json").read_text())["thresholds"]
    old = pd.read_csv(OUT_CSV, encoding="utf-8-sig") if OUT_CSV.exists() else None
    if old is not None and has_ratings(old) and not (force or retry):
        sys.exit(f"{OUT_CSV.name} already has ratings. Use --retry (only failed cases) "
                 "or --force (start again, ratings are lost).")

    cases = choose_cases(thresholds)
    if retry and old is not None:
        todo = set(old.loc[~old["llm_ok"].astype(bool), "case_id"])
        rows = old.set_index("case_id").to_dict("index")
    else:
        todo = {c["case_id"] for c in cases}
        rows = {}

    for case in cases:
        if case["case_id"] not in todo:
            continue
        print(f"{case['case_id']} {case['band']:6s} {case['language']} "
              f"{case['predicted']} ...", end=" ", flush=True)
        result = run_case(case)
        rows[case["case_id"]] = {k: v for k, v in result.items() if k != "case_id"}
        print(f"{result['seconds']} s, {result['app_would_show']}"
              + (f" ({result['error'][:80]})" if result["error"] else ""))
        time.sleep(PAUSE_SECONDS)

    df = pd.DataFrame.from_dict(rows, orient="index").rename_axis("case_id").reset_index()
    df = df.sort_values("case_id")
    df.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")  # -sig: Excel shows Cyrillic
    write_readable(df)
    auto_checks(df)
    print(f"\nSaved {OUT_CSV.relative_to(ROOT)} and {OUT_MD.relative_to(ROOT)}")


def write_readable(df):
    """The 20 cases as one Markdown file (AI answer and table version for each)."""
    parts = ["# CottonCare advice evaluation: 20 cases\n",
             "Rate each case in `advice_eval.csv` (1 = bad, 5 = very good): "
             "**llm_correctness** (agrees with the knowledge-base rows, nothing invented), "
             "**llm_clarity** and **table_clarity** (would a farmer understand it?).\n"]
    for r in df.itertuples():
        parts += [
            f"\n---\n\n## {r.case_id}: {r.predicted} ({r.band}, {r.language})\n",
            f"Photo `{r.image}`, confidence {r.confidence}, runner-up {r.runner_up}. "
            f"Rows: {r.kb_rows}. Model: {r.llm_model or '-'}, {r.seconds} s. "
            f"Safety check: {'passed' if r.passed_safety_check else 'FAILED'}.\n",
            "### A. AI answer\n", (r.llm_answer if isinstance(r.llm_answer, str) and
                                    r.llm_answer else f"_No answer: {r.error}_") + "\n",
            "### B. Table version (shown without AI)\n", f"{r.table_version}\n",
        ]
    OUT_MD.write_text("\n".join(parts), encoding="utf-8")


def auto_checks(df):
    """Automatic checks over all cases and per language."""
    out = []
    for name, g in [("all", df), *df.groupby("language")]:
        ok = g[g["llm_ok"].astype(bool)]
        high = ok[ok["band"] == "high"]
        out.append({
            "group": name, "cases": len(g),
            "llm_answered": len(ok),
            "passed_safety_check": int(g["passed_safety_check"].astype(bool).sum()),
            "cites_rows": int((ok["cites_rows"] > 0).sum()),
            "cites_only_retrieved_rows": int(ok["cites_only_retrieved_rows"].astype(bool).sum()),
            "has_4_headings_high": f"{int((high['has_4_headings'] == True).sum())}/{len(high)}",  # noqa: E712
            "median_seconds": round(ok["seconds"].median(), 1) if len(ok) else np.nan,
            "median_words": int(ok["words"].median()) if len(ok) else 0,
        })
    table = pd.DataFrame(out)
    table.to_csv(RESULTS / "advice_auto_checks.csv", index=False)
    print(table.to_string(index=False))


def summary():
    """Mean ratings (AI vs. table) per rater, overall and per language, + agreement."""
    df = pd.read_csv(OUT_CSV, encoding="utf-8-sig")
    auto_checks(df)
    rows = []
    for rater, cols in RATERS.items():
        if not all(c in df.columns for c in cols):
            continue
        rated = df.dropna(subset=cols, how="all")
        for name, g in [("all", rated), *rated.groupby("language")]:
            if len(g):
                rows.append({"rater": rater, "group": name, "rated_cases": len(g),
                             **{base: round(g[c].mean(), 2) for base, c in zip(RATINGS, cols)}})
    if not rows:
        sys.exit("\nNo ratings yet: fill in llm_correctness, llm_clarity and table_clarity "
                 f"(1-5) in {OUT_CSV.relative_to(ROOT)}, save it as CSV, then run again.")
    table = pd.DataFrame(rows)
    table.to_csv(RESULTS / "advice_rating_summary.csv", index=False)
    print("\n" + table.to_string(index=False))
    agreement(df)
    for rater in table["rater"].unique():
        plot_ratings(table[table["rater"] == rater], rater)


def agreement(df):
    """Student vs. Claude on the cases both rated: exact match and mean difference."""
    out = []
    for base in RATINGS:
        both = df[[base, "claude_" + base]].dropna()
        if len(both):
            diff = (both[base] - both["claude_" + base]).abs()
            out.append({"score": base, "cases": len(both), "exact_agreement": round((diff == 0).mean(), 2),
                        "within_1_point": round((diff <= 1).mean(), 2),
                        "mean_abs_difference": round(diff.mean(), 2)})
    if out:
        table = pd.DataFrame(out)
        table.to_csv(RESULTS / "advice_rater_agreement.csv", index=False)
        print("\nAgreement student vs. Claude:\n" + table.to_string(index=False))


def plot_ratings(table, rater):
    """Clarity of the AI answer vs. the table rows per language (+ AI correctness)."""
    groups = table["group"].tolist()
    x = np.arange(len(groups))
    width = 0.36
    fig, ax = plt.subplots(figsize=(7, 4))
    for i, (col, label) in enumerate([("llm_clarity", "AI answer"),
                                      ("table_clarity", "Knowledge-base rows")]):
        bars = ax.bar(x + (i - 0.5) * (width + 0.02), table[col], width,
                      color=SERIES_COLORS[i], label=label)
        ax.bar_label(bars, fmt="%.1f", fontsize=8, color=TEXT_COLOR, padding=2)
    for xi, value in zip(x, table["llm_correctness"]):
        ax.annotate(f"AI correctness {value:.1f}", (xi, 5.35), ha="center", fontsize=8,
                    color=MUTED_COLOR)
    ax.set_xticks(x, [g if g != "all" else "All" for g in groups])
    ax.set_ylim(0, 5.7)
    ax.set_ylabel("Mean clarity rating (1-5)", color=MUTED_COLOR)
    who = "rated by Claude (AI)" if rater == "claude" else "rated by the student"
    ax.set_title(f"Advice clarity: AI answer vs. raw knowledge-base rows ({who})", loc="left",
                 fontsize=10, color=TEXT_COLOR)
    ax.grid(axis="y", color=GRID_COLOR, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2, fontsize=9)
    fig.tight_layout()
    name = "advice_ratings.png" if rater == "student" else f"advice_ratings_{rater}.png"
    fig.savefig(RESULTS / name, dpi=150)
    plt.close(fig)
    print(f"Saved results/{name}")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=["generate", "summary"])
    parser.add_argument("--retry", action="store_true", help="only redo failed cases")
    parser.add_argument("--force", action="store_true", help="start again (drops ratings)")
    args = parser.parse_args()
    if args.command == "generate":
        generate(args.force, args.retry)
    else:
        summary()


if __name__ == "__main__":
    main()
