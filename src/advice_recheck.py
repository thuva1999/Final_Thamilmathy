"""Re-check of the Uzbek and Russian advice after the translation fixes (2026-12-11).

The 20 rated cases in results/advice_eval.csv describe the OLDER answers; this script
regenerates the 12 uz/ru high-confidence cases with the current advisor (glossary,
row roles, fixed source typos) into results/advice_uz_ru_recheck.md, without touching
the ratings.

Run from the project folder:  python src/advice_recheck.py
"""
import sys
import time
sys.path.insert(0, "src"); sys.stdout.reconfigure(encoding="utf-8")
import pandas as pd
from advisor import get_advice
cases = pd.read_csv("results/advice_eval.csv", encoding="utf-8-sig")
cases = cases[(cases.band == "high") & cases.language.isin(["uz", "ru"])]
out = ["# Uzbek/Russian advice re-check after the glossary fix (2026-12-11)\n",
       "Same classes as the rated cases; generated after adding the term glossary to the "
       "prompt and fixing source typos. The ratings in advice_eval.csv describe the OLDER answers.\n"]
for r in cases.itertuples():
    t = time.time()
    a = get_advice([(r.true_class, r.confidence), (r.runner_up, 0.0)], "high", r.language)
    print(r.case_id, r.language, a.method, a.model, f"{time.time()-t:.1f}s", a.note[:80])
    out.append(f"\n## {r.case_id} - {r.true_class} ({r.language}) - method {a.method}, model {a.model}\n\n{a.markdown}\n")
open("results/advice_uz_ru_recheck.md", "w", encoding="utf-8").write("\n".join(out))
