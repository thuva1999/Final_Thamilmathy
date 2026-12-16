# CottonCare: project brief for Claude

This is my CSAI-3210 Introduction to AI final project at Webster University in Tashkent (Fall 2026). Read this whole file before writing code, and follow it in every session.

## About me and my setup
- Windows laptop, CPU only (no GPU). Use PowerShell commands.
- Python 3.14 in a virtual environment (`.venv`). (Changed from 3.11 on 2026-11-22: 3.14 is already installed.)
- I am not a strong programmer. Explain each step briefly, give exact commands, and say where each file goes.
- Repo: https://github.com/thuva1999/Final_Thamilmathy
- Commit after each working step with a clear message.
- I trained MobileNetV3 before (midterm car brand classifier), so keep a similar style.

## What the app does
A cotton farmer in Uzbekistan takes or uploads a photo of a cotton leaf. The app says which disease, pest or stress problem it most likely has (with confidence), then gives short, source-based advice in Uzbek, Russian or English.

User sentence: "A cotton farmer in Uzbekistan will use this to photograph a cotton leaf and learn which disease or problem it has and what to do about it, in Uzbek, Russian or English."

## Course rules (must follow)
- Combine at least two AI areas, where the output of one feeds the other.
  - Area 4, Computer vision: my leaf classifier (I build, train and evaluate it).
  - Area 5, Language models: pretrained LLM with retrieval (RAG) for advice.
- At least one part built and evaluated by me: the classifier (+ the confidence rule).
- Allowed data: datasets from universities / research institutes. NOT allowed: standard teaching datasets (MNIST, Iris, Titanic, Boston housing, and similar). Do NOT use PlantVillage.
- Must be a deployed app another person can use (Streamlit).
- Regular commits to GitHub.

## Datasets (download manually from Mendeley Data; do NOT commit images to GitHub)
1. **SAR-CLD-2024** (Daffodil International University, Data in Brief 2024) https://data.mendeley.com/datasets/b3jy2p6k8w (DOI 10.17632/b3jy2p6k8w). 2,137 original field photos + 7,000 augmented copies, 7 classes (diseases, pests, stress; includes bacterial blight, curl virus, healthy). USE ONLY THE ORIGINAL IMAGES. Never put augmented copies of a test image in training. Read the real class folder names from the download; don't assume them. → main train / validation / test (e.g., 70/15/15, stratified, seed fixed).
2. **Cotton Leaf Image Dataset for Disease Classification** (East West University, 2025) https://data.mendeley.com/datasets/t9hgvk2h9p/1 (DOI 10.17632/t9hgvk2h9p.1). Original set: Alternaria leaf spot 173, bacterial blight 218, Fusarium wilt 337, healthy 333, Verticillium wilt 312. Use ONLY the original set. → external test on classes shared with SAR-CLD-2024 (at least bacterial blight and healthy). Write a class mapping file `data/class_mapping.csv`.
3. **Cotton disease treatment dataset** (Mendeley Data, 2025) https://data.mendeley.com/datasets/533j2mzd4s/1 (DOI 10.17632/533j2mzd4s.1). Table of 12 cotton diseases/pests with symptoms and treatments from 70+ sources. → knowledge base for RAG. Map each classifier class to its rows.

Folder layout: `data/raw/sarcld2024/`, `data/raw/ewu_cotton/`, `data/raw/treatment/` (all in .gitignore).
Before training: check for duplicate / near-duplicate images (perceptual hash) across splits and report them.

## Pipeline
- Image → resize/crop (224×224) → fine-tuned MobileNetV3-Small or -Large (torchvision, ImageNet weights).
- Output: top-3 classes + softmax confidence.
- Confidence rule (threshold chosen on the validation set, e.g. to keep ≥90% accuracy on accepted images):
  - high → diagnosis + advice;
  - medium → "Possibly A or B" + how to tell them apart (from the knowledge base);
  - low → no diagnosis; ask for a clearer photo of a single leaf.
- RAG: retrieve knowledge-base rows for the predicted class (exact mapping first, sentence-embedding search as backup) → LLM writes advice with four parts: what it is, what to do now, how to prevent it, when to call an agronomist. Show the source row. Never invent pesticide names or doses that are not in the retrieved text. Output language: Uzbek (Latin), Russian or English. Keep the LLM behind one module (`src/advisor.py`) with an API key in `.env`; add a no-LLM fallback that shows the knowledge-base row directly, so the app works without a key.
- Streamlit app: camera/upload, photo preview, result card (class, confidence, runner-up), advice, source, language switch, "first check, not a replacement for an agronomist" note. Works on a phone browser. Uploaded photos are not saved unless the user ticks "allow saving to improve the model".

## Evaluation (for the report)
- Metrics: macro-F1, per-class recall, confusion matrix (SAR-CLD-2024 test split).
- Baselines on the same split:
  - majority class,
  - random forest on colour histograms (HSV) + simple texture features (e.g., LBP or GLCM),
  - fine-tuned MobileNetV3 (main), with and without augmentation.
- External test: F1/recall on the East West University photos for the shared classes → report the drop.
- Confidence rule: share of test images marked "not sure" and accuracy on the rest (coverage vs. accuracy curve).
- Advice: 20 generated answers rated 1–5 by me for correctness against the knowledge base and clarity, vs. showing the raw knowledge-base row. Save a CSV for an agronomist to check.
- Optional: Grad-CAM images to show which part of the leaf the model looks at.
- Save all results as CSV + PNG in `results/`. Training must finish on a CPU in reasonable time (small model, few epochs, freeze early layers first).

## Suggested repo structure
```
Final_Thamilmathy/
  CLAUDE.md
  README.md               # includes dataset citations (DOIs) and download instructions
  requirements.txt
  .env.example            # LLM_API_KEY=
  .gitignore              # .venv, .env, data/raw, models/*.pt, uploads/
  data/class_mapping.csv
  data/splits/            # CSV lists of train/val/test file paths (not the images)
  src/
    explore_data.py       # counts, example grid, image sizes, duplicate check
    make_splits.py
    features.py           # colour + texture features
    baselines.py          # majority + random forest
    train_cnn.py
    evaluate.py           # metrics, confusion matrix, external test, threshold curve
    gradcam.py            # optional
    knowledge_base.py     # load treatment table, map classes, embeddings
    advisor.py            # retrieval + LLM + fallback, 3 languages
  app.py                  # Streamlit
  models/
  results/
```

## Build order (one step per session; stop and let me test after each)
1. Setup: venv, requirements.txt (torch + torchvision CPU, numpy, pandas, pillow, scikit-learn, scikit-image, matplotlib, imagehash, streamlit, sentence-transformers, python-dotenv, LLM client), README, .gitignore, .env.example. Tell me exactly where to unzip each dataset.
2. explore_data.py: class counts per dataset, example grid (one image per class), image sizes, duplicate check (for my proposal's Data section: first rows, one plot, one problem found).
3. make_splits.py + baselines (majority, random forest).
4. CNN training on CPU + evaluation + augmentation comparison.
5. External test + confidence threshold + coverage curve (+ Grad-CAM if time).
6. Knowledge base + advisor (RAG, 3 languages, fallback).
7. Streamlit app.
8. Advice evaluation CSV + all report figures.
9. Deployment (Streamlit Community Cloud or Hugging Face Spaces) with the model file and knowledge base, but not the training images.

## Rules for the code
- Keep it simple and readable; small functions with short comments.
- Fix random seeds; log the class list and threshold with the saved model.
- Never commit .env, API keys, dataset images or user photos.
- Respect dataset licenses: cite every dataset by DOI in README and in the app's About page.
- If something in this brief is unclear (for example the real class names in the download), ask me before guessing.

---

## Progress log and facts found (Claude updates this)
**NEXT: user rates the 20 cases themselves (own columns) or accepts Claude's ratings as a labelled second rater; app screenshots; native-speaker check; name in proposal.** Gemini key is in `.env` (never commit it).

- **2026-12-16, technical report written:** `report/make_technical_report.py` -> `report/technical_report_thamilmathy.docx` + `.pdf` (10 pages, not committed; more detail than the final report: settings, algorithms, reproduction steps). Numbers are typed in the script. New `src/system_test.py` -> `results/system_test.csv` (leaf check + classifier + confidence rule together) and `results/test_intervals.csv` (bootstrap 95%: app model macro-F1 0.934-0.978). **'Sure' but wrong, before -> with leaf check:** EWU shared classes 153 -> 67 (of 154 'Sure' answers), EWU unknown diseases 450 -> 61, SAR test 6 -> 6. Known gap: the number check always allows 1-4, so it misses an invented dose of 1-4.
- **2026-12-15, 'not a cotton leaf' check** (user: an apple leaf got a cotton disease). `src/unknown_check.py` -> `models/unknown_check.npz` (committed, 1.5 MB), `looks_like_cotton()` in classifier.py: mean cosine similarity of the 576 CNN features to the 5 nearest SAR-CLD train photos, must be >= 0.7437 (threshold: at most 10% of PlantDoc TRAIN photos pass, apple/grape/corn excluded from setting it). Other-leaf data: PlantDoc (IIT Gandhinagar, CC BY 4.0, not PlantVillage; 773 photos in data/raw/plantdoc, gitignored). Confident diagnosis, before -> now: other leaves (231 test photos) 61% -> 7%, apple 19/29 -> 5/29, cotton test 95% -> 93%. EWU shared classes: 62% pass; diagnosis correct 48% if accepted, 5% if refused, so the check also catches part of the domain shift. Known weakness: blurred / very close photos of real cotton are refused more often (development test: about 20%) -> app has an 'It is a cotton leaf - show the result' button + a warning. A trained classifier and a stricter threshold refused more apple leaves but also more real cotton. Results: `results/unknown_check.csv`, `unknown_check_diagnosis.csv`, `fig_unknown_check.png`.
- **2026-12-16, final report written:** `report/make_report.py` -> `report/report_thamilmathy.docx` + `.pdf` (7 pages; docx, pdf and `app_screens.png` are NOT committed because they contain dataset photos). Numbers are typed in the script: update them if results change. fig_pipeline.png now shows the leaf check. Section 5.5 says the ratings were given by Claude and that no agronomist / native speaker checked the advice: update when the user rates.
- **2026-12-16, cotton leaf check REPLACED** (user: most leaves were refused as not cotton). Cause: similarity to the SAR close-ups alone refused 67% of EWU cotton, 60% of blurred and 65% of very close cotton photos. Now two checks, `check_leaf()` in classifier.py: (1) logistic regression cotton / other leaf on the 576 features, trained on SAR train + PlantDoc train incl. random altered copies (zoom, blur, light, colour; EWU never used) -> "other" = refused; (2) the old similarity (>= 0.7437) only marks "unfamiliar" -> band high becomes medium + warning. Refused now: SAR test 0.6%, very close 4%, blurred 1%, EWU 14%, other plants 86% (apple 27/29); other plants shown as "Sure" 1% (3/231). Limits: 14% of other leaves still get "Not sure: A or B"; unfamiliar EWU photos of shared classes are nearly always misdiagnosed (top-1 5%, top-2 9%), so the warning matters. Replaces the numbers in the 2026-12-15 entry below. (PlantDoc/EWU test results were seen while comparing options; choice was based on the development parts.)
- **2026-12-15, live app broke after a push (ImportError looks_like_cotton), fixed.** Streamlit Cloud ran the new app.py with the old `classifier` module still in memory. `drop_old_modules()` in app.py now reloads advisor/classifier/knowledge_base/weather once when their files change (new src modules: add the name there). Always open the live app after a push; manual fix = Manage app > Reboot.
- **2026-12-15, leaf scanner replaces st.camera_input** (user: camera not comfortable). `src/scanner.py` = st.components.v2 component: back camera, frame + scan line, round capture button, flash button if supported, square crop to the frame, fallback button to the phone's own camera app if the browser blocks the camera; camera off after capture and in other tabs. The frame is only a guide (no automatic leaf detection). Photo kept in `st.session_state['scan_photo']`. **Also fixed:** (1) after opening another tab the user could not return to 'Check a leaf', because the st.tabs `default` changed on every rerun -> default now changes only with the language; (2) photo source reset to Upload on a language change -> radio key per language + remembered choice. Tested with a fake camera filming a test leaf, blocked camera, 16 tab/language taps, upload in 3 languages. Not tested on a real iPhone/Android.
- **2026-12-15, language bug REPRODUCED and fixed.** With a photo uploaded, changing the language made photo + result + advice disappear: uploader/radio/camera/checkbox had no `key`, so the translated label created a new empty widget. Fixed with fixed keys (`photo_source`, `uploaded_photo`, `camera_photo`, `allow_save`); radio options are now 'upload'/'camera' + format_func; each photo saved only once per session (`saved_ids`). Tested in a phone-size browser with a real upload: en -> uz -> ru -> uz. Lesson: test language switching WITH a real uploaded photo. **Main cause on the live app: Streamlit Cloud has no LLM_API_KEY** (technical note 'no LLM_API_KEY'), so advice is the English table in every language; SOLVED the same day: the user added it in the app's Settings > Secrets; live test with 2 uploaded photos (Leaf Redding, Curl Virus) gave Gemini advice in en, uz and ru. Failed-AI answers are no longer kept in the cache. The free Streamlit app also goes to sleep when unused (press 'Yes, get this app back up!'; open it before a demo).
- **2026-12-12, logo + version pin.** Logo `assets/logo.svg` = own drawing of a 'cotton tree' (navy branches, white bolls, green leaves; style from an example picture the user showed, picture itself NOT used - unknown licence) in a white box (header via base64 <img> because st.html strips inline <svg>; also page_icon). `requirements.txt` pins `streamlit==1.68.*` (Cloud installs newest; local .venv upgraded to 1.68). User reported uz/ru buttons 'not working' on phone: could NOT reproduce - live app switched to Russian in a phone-size browser test; asked user which part stays English (Streamlit's own 'Upload / 20MB per file' text and the About page are English).
- **2026-12-12, extra app tabs (user asked for features like the 'Agri AI' app; user said skip the chat/advisor feature).** New tabs: My checks (st.session_state only, thumbnails, never on disk), Weather (`src/weather.py`: Open-Meteo, no key, CC BY 4.0, 13 regional centres; spray rule = APP RULE wind ≤15 / gusts ≤25 km/h / rain chance <50% for 6 h, next good 3-h daylight window; based on KB018), Calendar (`data/crop_calendar.csv`, 19 tasks by stage, each citing KB rows; stage months in app.py STAGES are APPROXIMATE, not from a source - user should confirm or cite). External sources for spray thresholds / Uzbek calendar could not be fetched (search filter, USDA 403). Checked: AppTest en/uz/ru no exceptions, phone screenshots of all tabs. **Phone bug fixed same day:** language switch looked stuck and the Calendar tab showed weather parts, because every tab ran on each rerun and the leaf tab waited up to 45 s for Gemini. Now lazy tabs (`st.tabs(key=f'tabs_{lang}', on_change='rerun')`, `.open`): only the open tab is built; the leaf tab is always built LAST (keeps the uploaded photo) and asks the AI only when open; open tab remembered across languages (`tab_index`); language control `required=True`.
- **2026-12-11, Uzbek mistranslations fixed.** advisor.py: `GLOSSARY` (uz + ru farming terms: volunteer cotton = o'z-o'zidan unib chiqqan g'o'za nihollari, early sowing = erta ekish, jassid = jassid NOT shira, ...) added to the system prompt; prompt forbids the words 'context'/'row'. knowledge_base.py: `TEXT_FIXES` for source typos (vounteer, debries, powde; only KB009/KB012 changed). Re-check (`src/advice_recheck.py` -> `results/advice_uz_ru_recheck.md`, 12 uz/ru cases): A02/A11/A14 now correct, no 'context' leaks. **Found during the re-check:** KB017 herbicides were STILL listed under do_now in ru (A09) because the prompt asked for 'at most 3 products' -> context rows now carry a role (TREATMENT / description / prevention / CAUSE - never recommend) and products may come only from TREATMENT rows; verified en/uz/ru list no herbicide. Left: occasional split suffix ('qoldiqlari ni'). **Dose lines** now translated too (`DOSE_RULE` in advisor.py: only the product name stays as written, numbers copied exactly, units kg/ga / кг/га); last re-check: most dose lines fully translated, a stray English word ('water') sometimes left; A15 hit a Gemini 504 -> table fallback (English, expected). advice_eval.csv ratings stay on the old answers.
- **2026-12-11, advice rating by Claude (user asked).** Brief says the student rates, so Claude's scores are in SEPARATE columns `claude_llm_correctness / claude_llm_clarity / claude_table_clarity / claude_note`; the student's columns stay empty. `summary` now reports each rater, `advice_rater_agreement.csv` once both exist, and `advice_ratings_claude.png`. Claude means: correctness 4.10 (en 4.57, ru 4.00, uz 3.67), AI clarity 3.80, table clarity 2.35. Main problems found: (1) **KB017 bug** - herbicides that injure cotton were filed under do_now, so A07/A09 recommended Fomesafen/Diuron/Fluridone as remedies; FIXED in knowledge_base.py (feature renamed `Herbicides_that_can_injure_cotton`, part what_it_is; only KB017 changed) and verified live in en/ru. Ratings describe the version BEFORE the fix - say so in the report. (2) Uzbek mistranslations that change meaning (volunteer cotton -> growing cotton A02, early sowing -> morning sowing A11, jassid -> aphid A14). (3) prompt wording 'context' leaking into answers (A17, A18), English dose lines in uz/ru.


- **2026-12-10, UI redesign** (user: default look too plain): language buttons at the top (st.segmented_control; sidebar hidden on phones), green header banner, numbered steps 1 Photo / 2 Result / 3 Advice, HTML result card per band (badge icon + words + bars), tip/disclaimer boxes, advice in a white card (`key="advice"`), Nunito font via theme config, Streamlit menu/footer hidden. Checked with phone-size Edge screenshots (en/uz) and AppTest for medium/low/healthy cards.
- **Advisor change (same day):** the LLM now writes only parts 1-3; part 4 (when to call an agronomist) is the fixed TEXT['agronomist_text'], because the lite model copied prompt instructions into that part in Uzbek. The 20 cases were REGENERATED after this change (user agreed, no ratings existed). First run: 18/20 answered, 2 Gemini timeouts (504) -> app would have shown table rows (real fallback rate for the report); `--retry` filled both. Final auto checks: 20/20 answered, safety check, row citations, 18/18 four headings; median 6.6 s, 197 words.
- **2026-12-10, after phone test:** camera no longer starts on page load (upload is the default; camera only when chosen via a radio, because st.tabs starts the camera even in a hidden tab). Bacterial Blight label now also says 'angular leaf spot' (en) / 'угловатая пятнистость' (ru) - same disease (Xanthomonas citri pv. malvacearum, gommoz).
- **2026-12-10, deployed** by the user on Streamlit Community Cloud: https://cottoncare.streamlit.app/ (health check OK). Link added to README and About page.

- **2026-12-10, Step 9 (deployment prep)** done in the repo; the click-through on share.streamlit.io must be done by the user (GitHub login).
  - Licences checked via the Mendeley public API: all 3 datasets are **CC BY 4.0**. Real title of the treatment dataset: "A Comprehensive Dataset of Cotton Plant Diseases for National Disease Identification and Treatment Guidance" (now used in SOURCE, README, About page). About page has a Licence section (changes made, no endorsement) and notes that saved photos online live only on the server's temporary disk.
  - `requirements.txt` = app only (CPU torch==2.15.*, torchvision==0.29.*, numpy, pandas, pillow, streamlit, python-dotenv, google-genai); `requirements-dev.txt` = everything else (-r requirements.txt). Linux cp312 CPU wheels confirmed to exist. Choose Python 3.12 on Streamlit Cloud (streamlit 1.68 needs >=3.11).
  - `models/cottoncare_model.pt` (5.9 MB) is now committed (gitignore exception); other .pt files stay ignored. `.streamlit/secrets.toml` gitignored; the key goes into Streamlit Cloud Secrets as LLM_API_KEY.

- **2026-12-10, Step 8 (src/advice_eval.py, src/report_figures.py).**
  - Advice evaluation: 20 cases (6 disease classes x en/uz/ru, high band, real correct test photos; + 2 medium cases en/ru; Healthy Leaf excluded = fixed text). `results/advice_eval.csv` (utf-8-sig, empty rating columns llm_correctness / llm_clarity / table_clarity 1-5 + rater/agronomist comments) and `results/advice_eval_readable.md`. Automatic checks (`advice_auto_checks.csv`): 20/20 answered by gemini-3.5-flash-lite, 20/20 passed the number safety check, 20/20 cite only retrieved rows, 18/18 high answers have the 4 headings, median 4.6 s, 166 words. Observed: product/dose lines stay in English inside uz/ru answers (prompt says keep names exactly), source typos copied (e.g. "bleaching powde").
  - `summary` command -> advice_rating_summary.csv + advice_ratings.png once ratings exist; `generate --retry` redoes failed cases only; generate refuses to overwrite ratings without --force.
  - Report figures: fig_model_comparison, fig_per_class_recall, fig_domain_shift, fig_confidence_bands, fig_pipeline + `results/report_numbers.md` (all headline numbers + figure list). Still needed from the user: app screenshots for the report.

- **2026-12-10, Step 7 (app.py, src/classifier.py, .streamlit/config.toml)** built and tested headless (AppTest): high-band photo → Gemini 4-part advice with KB row ids; healthy photo in Uzbek → fixed message; no exceptions in en/uz/ru or on About page.
  - `src/classifier.py`: loads `models/cottoncare_model.pt` without downloading ImageNet weights, applies EXIF rotation, returns top-3 + band.
  - App: sidebar language (en/uz/ru) + pages (Check a leaf / About); photo tip; camera or upload tabs; result card coloured by band (high = class + confidence + runner-up; medium = "A or B"; low = retake); top-3 bars; advice cached per (result, language); source rows + citation; disclaimer; photos saved to `uploads/` only if the box is ticked. About page (English) has the method, results, EWU limitation, privacy and the 3 DOIs.
  - For deployment: the key can come from `st.secrets["LLM_API_KEY"]` (copied into the environment).

- **2026-11-24, Step 6 tested with Gemini.** New free keys cannot use gemini-2.5-*; models that exist for this key: 3.5-flash(-lite), 3.6/3.7/3.8-flash, 3.1-flash-lite. Free tier is often overloaded (503/504), so advisor tries `gemini-3.5-flash-lite` first (fast), retries busy models once, 20 s per request, 45 s total, then falls back to table rows. Working LLM answers seen in English and Russian; lite model makes occasional small language slips (e.g. Russian typos) - note for the Step 8 advice rating.

- **2026-11-23, Step 6 (knowledge_base.py, advisor.py)** built; fallback tested, Gemini path not yet tested (no key).
  - `data/knowledge_base.csv` (committed; cleaned copy of the treatment table, 71 rows, row ids KB001–KB071, column `part` = what_it_is / do_now / prevent; feature typos fixed). Check the Mendeley licence (expected CC BY 4.0) before deployment because the table is redistributed.
  - Retrieval: exact class→disease mapping first (Healthy Leaf → no rows, fixed message); embedding backup with all-MiniLM-L6-v2, similarity ≥ 0.35.
  - Advisor: `get_advice(top, band, language)` → `Advice(markdown, sources, method, model, note)`. high → 4-part LLM advice from rows; medium → "Possibly A or B" from Symptoms rows; low → retake message. Safety check rejects LLM answers with numbers not in the retrieved rows (falls back to table rows). Gemini models tried in order: gemini-3.6-flash, gemini-3-flash-preview, gemini-2.5-flash (override with `LLM_MODEL`). Fixed UI texts and class names in en/uz/ru (Uzbek/Russian wording should be checked by a native speaker).

- **2026-11-22, Step 1 (Setup)** done: CLAUDE.md, README.md, requirements.txt, .gitignore, .env.example, src/check_setup.py, git repo connected to GitHub.
- Python 3.14 is used for `.venv` (decided 2026-11-22; no 3.11 install).
- Project folder is inside OneDrive. `.venv` and `data/raw/` are large; OneDrive syncing them can lock files during `pip install`.
- LLM for advice: **Google Gemini free tier** (package `google-genai`, key in `.env` as `LLM_API_KEY`), decided 2026-11-22.
- 2026-11-23: **All 3 datasets in place.** SAR-CLD-2024 originals extracted to `data/raw/sarcld2024/Original Dataset/<class>/*.jpg` (2,137 images, file names like `BBC00001.jpg`). Counts: `Bacterial Blight` 250, `Curl Virus` 431, `Healthy Leaf` 257, `Herbicide Growth Damage` 280, `Leaf Hopper Jassids` 225, `Leaf Redding` 578, `Leaf Variegation` 116. Classes are imbalanced (5× between largest and smallest), so use macro-F1 and class weights.
- **2026-11-23, Step 2 (explore_data.py)** done. Outputs in `results/` (class_counts, example_grid, image_sizes, duplicate_pairs, duplicate_examples, treatment_first_rows, data_summary.txt) and `data/image_index.csv` (path, class, size, pHash per image; reuse in Step 3).
  - All SAR-CLD images are 800×800 JPG; all EWU images are 700×700 PNG.
  - **Problem found (duplicates, pHash distance ≤ 4): 293 pairs, 541 images.** SAR-CLD: 6 cross-class pairs (Curl Virus CV00018–CV00022 = Healthy Leaf HL00085/HL00101–HL00104, distance 0; Leaf Redding LR00064 ≈ Leaf Variegation LV00116) and 6 same-class near-duplicates. EWU: 26 cross-class pairs (mostly Alternaria = Verticillium) and 255 same-class pairs (173 in Healthy Leaf). No duplicates across the two datasets.
  - Step 3 must: keep near-duplicates in the same split (group by hash), and handle the cross-class conflicts (ask the user: drop both copies is the default proposal).
  - Treatment table: 71 non-empty rows; features have typos (`Hebicides`, `Fungisides`, `Preventive_measeures`) to normalise in Step 6. Healthy Leaf has no rows (expected).
- **2026-11-23, Step 3 (make_splits.py, features.py, evaluate.py, baselines.py)** done. User agreed: near-duplicates grouped (same split), cross-class conflict groups removed, EWU deduplicated (one photo per group).
  - SAR-CLD splits (seed 42, stratified by group): train 1,487 / val 319 / test 319; 12 conflict photos removed; 0 near-duplicate pairs across splits.
  - EWU external test: 1,082 unique photos (291 removed), 350 in shared classes (Bacterial Blight 179, Healthy Leaf 171). `data/class_mapping.csv` written.
  - Baselines (test): majority class acc 0.273 / macro-F1 0.061; random forest (54 HSV+LBP+GLCM features, 300 trees, balanced) acc 0.893 / macro-F1 0.891 (val 0.914). The CNN must beat 0.891.
  - `src/evaluate.py` holds shared helpers (compute_metrics, per_class_recall, plot_confusion_matrix). Feature cache: `data/cache/` (gitignored).
- **2026-11-23, Step 4 (in progress):** user chose **Google Colab (T4 GPU)** for training. `src/train_cnn.py` (auto GPU/CPU, `--augment/--no-augment`, `--arch small|large`, `--quick` smoke test; 5 head + 10 fine-tune epochs, class-weighted loss, best epoch by val macro-F1) and `notebooks/train_colab.ipynb` (clones repo, unzips `MyDrive/CottonCare/cottoncare_data.zip` into data/raw, trains both runs, copies models/ + results/ to `MyDrive/CottonCare/step4_output`). Data zip made at `Downloads/cottoncare_data.zip`. CPU smoke test passed.
- **2026-11-23, Step 4 done (on laptop CPU; user will use Colab later).** MobileNetV3-Small, 5 head + 10 fine-tune epochs, best epoch 15 in both runs.
  - no augmentation: val macro-F1 0.969, **test acc 0.953 / macro-F1 0.958**, 8.3 min CPU → `models/cnn_small_noaug.pt`
  - with augmentation: val 0.954, **test acc 0.956 / macro-F1 0.957**, 11.3 min CPU → `models/cnn_small_aug.pt`
  - Both beat random forest (0.891) by ~0.07. Augmentation makes no difference on the in-domain test split (1 image); its val curve was still rising at epoch 15 (more epochs may help). Remaining errors: Bacterial Blight / Leaf Hopper Jassids / Leaf Redding (spotted classes). Model files 5.9 MB each (gitignored until deployment).
- **2026-11-23, Step 5 done** (`src/evaluate.py` main + `src/gradcam.py`).
  - **Big domain drop on EWU (shared classes, 350 photos):** no-aug acc 0.091 / F1 0.159; aug acc 0.317 / F1 0.410 (vs ~0.95 / 0.96 on the same classes in SAR-CLD test). Most EWU leaves are predicted "Curl Virus", often with >90% confidence. Grad-CAM: the model looks at the leaf (not background); EWU photos are whole picked leaves on paper vs SAR close-ups on the plant, and EWU Bacterial Blight shows holes rather than small spots.
  - **User decision:** the app uses the **augmented model** (`small_aug`), not the best-validation one, because it is more robust on EWU. Must be stated in the report: this choice used the EWU result. Saved as `models/cottoncare_model.pt` (gitignored) + `models/model_info.json` (committed).
  - **Confidence rule:** high if top-1 ≥ **0.7538** (lowest threshold giving ≥98% val accuracy); low if top-1 < **0.5** (fixed rule; percentile rule collapsed the medium band); medium in between. SAR test: 95.3% high (98.0% correct), 3.8% medium (top-2 correct 91.7%), 0.9% low. EWU shared: 69% still "high" but only 37% correct, so softmax confidence does not detect domain shift. EWU unseen diseases: 61.5% high, 28.1% medium, 10.4% low.
  - **User decision:** the app shows a photo tip ("close-up of one leaf on the plant, in daylight") in Step 7.
  - Future work idea: stronger zoom-out augmentation / more epochs on Colab.
- Augmented copies (SAR-CLD and EWU) are never used; they and the extra zips were deleted on 2026-11-23. Only `data/raw/` holds data.
- 2026-11-22: EWU originals extracted to `data/raw/ewu_cotton/Cotton_Original_Dataset/<class>/*.png` (1,373 images). Class folders: `Alternaria Leaf Spot` 173, `Bacterial Blight` 218, `Fusarium Wilt` 337, `Healthy Leaf` 333, `Verticillium Wilt` 312. Shared with SAR-CLD-2024: `Bacterial Blight`, `Healthy Leaf` (same spelling).
- 2026-11-22: Treatment table extracted to `data/raw/treatment/A Comprehensive Dataset of Cotton Plant Diseases f/Data.csv` (82 rows; columns `Disease`, `Feature`, `Description`; blank separator rows between diseases). 12 diseases: Wilt, Bacterial Blight, Herbicide Growth Damage, Leaf Hopper Jassids, Curl Virus, Aphids, Fall Armyworm, Powdery Mildew, Cotton Boll Rot, Leaf Redding, Leaf Variegation, Target spot. All 6 non-healthy SAR-CLD classes match by exact name.
