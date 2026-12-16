"""Builds report/technical_report_thamilmathy.docx: how CottonCare is built, in detail.
(make_report.py makes the shorter final project report.)

The numbers are typed in the text below: update them if the CSV files in results/ change.
Run from the project folder:  python report/make_technical_report.py   (needs python-docx)
"""
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
OUT = ROOT / "report/technical_report_thamilmathy.docx"
GREEN = RGBColor(0x1B, 0x5E, 0x20)
WIDTH = 16.6   # text width in cm

doc = Document()
section = doc.sections[0]
section.page_width, section.page_height = Cm(21), Cm(29.7)
section.left_margin = section.right_margin = Cm(2.2)
section.top_margin = section.bottom_margin = Cm(2)


def set_style(name, size, before, after, bold=False, color=None, keep=False):
    style = doc.styles[name]
    style.font.name, style.font.size, style.font.bold = "Calibri", Pt(size), bold
    fonts = style.element.get_or_add_rPr().get_or_add_rFonts()
    for key in list(fonts.attrib):
        if "Theme" in key:
            del fonts.attrib[key]
    for key in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
        fonts.set(qn(key), "Calibri")
    if color is not None:
        style.font.color.rgb = color
    style.paragraph_format.space_before = Pt(before)
    style.paragraph_format.space_after = Pt(after)
    style.paragraph_format.keep_with_next = keep


set_style("Normal", 11, 0, 6)
doc.styles["Normal"].paragraph_format.line_spacing = 1.08
set_style("Title", 22, 0, 4, True, GREEN)
for border in doc.styles["Title"].element.findall(".//" + qn("w:pBdr")):
    border.getparent().remove(border)   # no line under the title
set_style("Heading 1", 15, 16, 5, True, GREEN, True)
set_style("Heading 2", 12, 10, 3, True, RGBColor(0x33, 0x33, 0x33), True)
set_style("List Bullet", 11, 0, 3)
set_style("List Number", 11, 0, 3)
set_style("Caption", 9.5, 2, 10, False, RGBColor(0x55, 0x55, 0x55))
counts = {"Figure": 0, "Table": 0}


def runs(p, text):
    """**bold** parts inside a text."""
    for i, part in enumerate(text.split("**")):
        if part:
            p.add_run(part).bold = True if i % 2 else None
    return p


def para(text, style=None):
    return runs(doc.add_paragraph(style=style), text)


def bullets(*items, style="List Bullet"):
    for item in items:
        para(item, style)


def h1(text):
    doc.add_heading(text, 1)


def h2(text):
    doc.add_heading(text, 2)


def caption(kind, text, above=False):
    counts[kind] += 1
    p = para(f"**{kind} {counts[kind]}.** {text}", "Caption")
    if above:
        p.paragraph_format.keep_with_next = True
        p.paragraph_format.space_before, p.paragraph_format.space_after = Pt(8), Pt(3)


def figure(path, text, width=WIDTH):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.keep_with_next = True
    p.paragraph_format.space_after = Pt(2)
    shape = p.add_run().add_picture(str(path), width=Cm(width))
    shape._inline.docPr.set("descr", text.replace("**", ""))
    caption("Figure", text)


def table(text, widths, rows, bold_rows=()):
    caption("Table", text, above=True)
    t = doc.add_table(rows=len(rows), cols=len(widths))
    t.style, t.autofit = "Table Grid", False
    for i, row in enumerate(rows):
        tr_pr = t.rows[i]._tr.get_or_add_trPr()
        tr_pr.append(OxmlElement("w:cantSplit"))
        if i == 0:
            tr_pr.append(OxmlElement("w:tblHeader"))
        for j, value in enumerate(row):
            cell = t.cell(i, j)
            cell.width = t.columns[j].width = Cm(widths[j])
            p = cell.paragraphs[0]
            p.paragraph_format.space_before = p.paragraph_format.space_after = Pt(2)
            p.paragraph_format.keep_with_next = i < len(rows) - 1
            runs(p, value)
            for run in p.runs:
                run.font.size = Pt(9.5)
                if i == 0 or i in bold_rows:
                    run.bold = True
            # number columns (short values that start with a digit): right, header too
            if j and all(len(r[j]) <= 16 and (r[j][0].isdigit() or r[j] == "–")
                         for r in rows[1:]):
                p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
            if i == 0:
                shade = OxmlElement("w:shd")
                for k, v in (("w:val", "clear"), ("w:color", "auto"), ("w:fill", "E3F0E3")):
                    shade.set(qn(k), v)
                cell._tc.get_or_add_tcPr().append(shade)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)


def page_number():
    p = section.footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run()
    for kind, text in (("begin", None), (None, "PAGE"), ("end", None)):
        if kind:
            el = OxmlElement("w:fldChar")
            el.set(qn("w:fldCharType"), kind)
        else:
            el = OxmlElement("w:instrText")
            el.text = text
        run._r.append(el)


def mono(text, size=9.5):
    """Formula or command lines in a fixed-width font."""
    p = doc.add_paragraph()
    p.paragraph_format.left_indent = Cm(0.6)
    p.paragraph_format.line_spacing = 1.0
    p.paragraph_format.space_before, p.paragraph_format.space_after = Pt(2), Pt(8)
    p.paragraph_format.keep_together = True
    lines = text.split("\n")
    for i, line in enumerate(lines):
        run = p.add_run(line)
        run.font.name, run.font.size = "Consolas", Pt(size)
        if i < len(lines) - 1:
            run.add_break()


page_number()
doc.core_properties.title = "CottonCare: technical report"
doc.core_properties.author = "Thamilmathy Thavakkumar"

# ---------------------------------------------------------------- title
doc.add_paragraph("CottonCare: technical report", style="Title")
para("**Thamilmathy Thavakkumar** · CSAI-3210 Introduction to AI · Webster University in "
     "Tashkent · December 2026")
para("App: https://cottoncare.streamlit.app/ · Code: "
     "https://github.com/thuva1999/Final_Thamilmathy")

h1("Summary")
para("CottonCare is a web app that names the most likely problem on a photographed cotton leaf "
     "and gives advice with sources in Uzbek, Russian or English. This report describes how the "
     "system is built, how each part was tested and how to reproduce the results.")
bullets(
    "**Design.** A leaf check, a fine-tuned MobileNetV3-Small and a confidence rule decide what "
    "can be said about the photo. Retrieval from a treatment table and a language model (Google "
    "Gemini) then turn the result into advice.",
    "**Result on familiar photos.** 95.6% accuracy and 0.957 macro-F1 on 319 test photos (95% "
    "interval for macro-F1: 0.934 to 0.978). A random forest reaches 0.891.",
    "**Main weakness.** On photos from another university, accuracy on the two shared classes "
    "falls to 31.7%.",
    "**Effect of the safeguards.** On those 350 photos, the leaf check cuts confident wrong "
    "answers from 153 to 67. This lowers the risk but does not remove it: 67 of the 154 answers "
    "still shown as “Sure” are wrong.")

# ---------------------------------------------------------------- 1
h1("1. System overview")
figure(RESULTS / "fig_pipeline.png",
       "The pipeline. Blue steps are computer vision, orange steps are retrieval and the "
       "language model.")
para("Everything except the language model runs inside one Streamlit process on a CPU. The "
     "vision part passes two values to the advice part: the ranked classes and a confidence "
     "band (high, medium or low). The photo itself is never sent to the language model.")
table("Main modules.", [5.2, 11.4],
      [["File", "Task"],
       ["app.py", "User interface, languages, session state and the order of the steps"],
       ["src/classifier.py", "Loads the model; check_leaf() and classify() for one photo"],
       ["src/advisor.py", "get_advice(): prompts, Gemini calls, number check, table fallback"],
       ["src/knowledge_base.py", "Cleans the treatment table and retrieves rows for a class"],
       ["src/scanner.py", "Camera component for the browser (frame, flash, crop)"],
       ["src/weather.py", "Forecast from Open-Meteo and the spraying rule"],
       ["src/make_splits.py, baselines.py, train_cnn.py",
        "Data splits, baseline models and network training"],
       ["src/evaluate.py, unknown_check.py, system_test.py",
        "External test and thresholds, leaf check, and the test of all vision parts together"]])

# ---------------------------------------------------------------- 2
h1("2. Data preparation")
table("Datasets (all CC BY 4.0).", [5.2, 6.6, 4.8],
      [["Dataset", "Content used", "Role"],
       ["SAR-CLD-2024 [1]", "2,137 original photos, 800 × 800, 7 classes",
        "Training, validation, test"],
       ["East West University, EWU [2]", "1,373 original photos, 700 × 700, 5 classes",
        "External test only"],
       ["Treatment table [3]", "71 rows, 12 diseases and pests", "Knowledge base"],
       ["PlantDoc [4]", "773 photos of other plants (542 train, 231 test)", "Leaf check"]])
para("The augmented copies supplied with the two cotton datasets are not used, because a copy "
     "of a test photo in the training set would make the score too high.")
h2("2.1 Duplicate check")
para("Each photo gets a 64-bit perceptual hash (pHash). Two photos count as near-duplicates if "
     "their hashes differ in at most 4 bits. This found 293 pairs with 541 photos. Linked pairs "
     "are joined into groups (connected components), and the groups are handled as follows:")
bullets(
    "**A group with different labels is removed**, because the correct label is unknown. This "
    "removed 12 SAR-CLD-2024 photos and 52 EWU photos.",
    "**A SAR-CLD-2024 group always stays in one split.** The script stops if any near-duplicate "
    "pair crosses two splits; none does.",
    "**EWU keeps one photo per group**, which removed 239 extra copies and left 1,082 photos. "
    "Of these, 350 belong to the two shared classes.")
h2("2.2 Splits")
para("SAR-CLD-2024 groups are divided 70/15/15, stratified by class, with seed 42.")
table("SAR-CLD-2024 photos per class and split.", [7.0, 3.2, 3.2, 3.2],
      [["Class", "Train", "Validation", "Test"],
       ["Bacterial blight", "175", "37", "38"], ["Curl virus", "298", "64", "64"],
       ["Healthy leaf", "177", "38", "37"], ["Herbicide growth damage", "196", "42", "42"],
       ["Leaf hopper jassids", "157", "34", "34"],
       ["Leaf reddening (“Leaf Redding”)", "403", "87", "87"],
       ["Leaf variegation", "81", "17", "17"], ["Total", "1,487", "319", "319"]],
      bold_rows=(8,))

# ---------------------------------------------------------------- 3
h1("3. Leaf classifier")
h2("3.1 Network")
para("The model is MobileNetV3-Small [5] from torchvision with ImageNet weights. Its 13 feature "
     "blocks and a global average pooling layer turn a 224 × 224 photo into 576 numbers. A "
     "layer with 1,024 units, dropout of 0.2 and a new 7-class output layer follow. The network "
     "has 1.53 million parameters and a 5.9 MB file.")
h2("3.2 Training")
table("Training settings.", [4.6, 12.0],
      [["Setting", "Value"],
       ["Phase 1", "5 epochs, classifier layers only, learning rate 0.001"],
       ["Phase 2", "10 epochs, classifier and feature blocks 7 to 13, learning rate 0.0001"],
       ["Optimiser", "AdamW, weight decay 0.0001, batch size 32"],
       ["Loss", "Cross-entropy with class weights"],
       ["Input", "Resized to 224 × 224, ImageNet mean and standard deviation"],
       ["Augmentation", "Random crop (70–100% of the area), horizontal and vertical flips, "
                        "rotation up to 20°, brightness, contrast and saturation ±20%, hue "
                        "shift up to 0.02"],
       ["Kept version", "Epoch with the best validation macro-F1 (epoch 15 in both runs)"],
       ["Time on a laptop CPU", "8.3 minutes without and 11.3 minutes with augmentation"]])
para("The largest class has five times as many photos as the smallest, so rare classes count "
     "more in the loss. With N training photos, K = 7 classes and n(c) photos in class c, the "
     "weight is:")
mono("w(c) = N / (K · n(c))")
para("Frozen layers also keep their ImageNet batch normalisation statistics, which would "
     "otherwise still change during training.")
figure(RESULTS / "train_curve_small_aug.png",
       "Training with augmentation. Validation macro-F1 was still rising at epoch 15, so more "
       "epochs may help a little.", 14)
h2("3.3 Baselines")
para("The first baseline always predicts the largest class. The second is a random forest with "
     "300 trees and balanced class weights. It uses 54 hand-made features per photo: 34 HSV "
     "colour histogram values, 10 local binary pattern values and 10 grey-level co-occurrence "
     "values.")

# ---------------------------------------------------------------- 4
h1("4. Safeguards for the diagnosis")
h2("4.1 Confidence rule")
para("The confidence is the highest softmax probability, p. The app acts on it as follows:")
bullets("**High, p ≥ 0.7538:** one diagnosis and full advice.",
        "**Medium, 0.5 ≤ p < 0.7538:** “possibly A or B” and how to tell them apart.",
        "**Low, p < 0.5:** no diagnosis; the app asks for a better photo.")
para("The upper threshold is the lowest value at which accepted validation photos are at least "
     "98% correct. The lower one is a fixed choice: below 0.5, the model’s own probability says "
     "that its best guess is more likely wrong than right.")
h2("4.2 Leaf check")
para("Softmax probabilities always add up to 1, so the classifier also gives a cotton disease "
     "to an apple leaf. Two checks on the 576 features therefore run before the diagnosis:")
bullets(
    "**Cotton or other leaf.** A logistic regression (C = 0.01, balanced classes) is trained on "
    "SAR-CLD-2024 and PlantDoc training photos, plus two randomly altered copies of each (zoom, "
    "blur, light, colour, rotation). Its cut-off lets about 5% of held-out other leaves pass. "
    "If the photo fails, the app gives no diagnosis unless the user confirms that it is cotton.",
    "**Familiar or unfamiliar photo.** The app takes the mean cosine similarity to the five "
    "nearest cotton training photos. Below 0.7437 the photo is unfamiliar: a high band is "
    "lowered to medium and a warning is shown. At this value, about 10% of the other leaves "
    "used to set it look familiar.")
para("Apple, grape and corn photos were kept out of fitting and out of both cut-offs, so they "
     "act as unseen plants. EWU photos were not used for fitting either. The similarity check "
     "stores the features of all 1,487 training photos in a 1.5 MB file.")

# ---------------------------------------------------------------- 5
h1("5. Advice")
h2("5.1 Knowledge base and retrieval")
para("The treatment table is cleaned once and saved with row numbers KB001 to KB071. Cleaning "
     "corrects misspelled field names and a few words. Every row is assigned to one part of the "
     "advice: what it is (25 rows), what to do now (34) or how to prevent it (12).")
para("A fixed table maps each classifier class to its disease. This is safer than a similarity "
     "search, because the seven class names are known in advance. A search with sentence "
     "embeddings (all-MiniLM-L6-v2, minimum similarity 0.35) exists for other names, but none "
     "of the current classes needs it, so the online app does not install it. Healthy leaves "
     "get a fixed message.")
h2("5.2 Prompt")
para("Gemini receives the retrieved rows and these main rules (temperature 0.2):")
bullets(
    "Use only facts from the rows, and add the row number after each fact.",
    "Recommend at most three products, and only from rows marked as treatment. Rows that list "
    "causes are marked “never recommend”.",
    "Put non-chemical steps before chemical ones and keep to about 200 simple words.",
    "Translate farming terms with the given glossary (19 Uzbek and 12 Russian entries), but "
    "copy product names and numbers exactly.")
para("The model writes three parts: what it is, what to do now and how to prevent it. The "
     "fourth part, when to call an agronomist, is fixed text. In the medium band the model gets "
     "only the symptom rows of both classes and is told to write no treatment.")
h2("5.3 Number check and fallback")
para("The app collects all numbers in the answer, ignoring row numbers, and compares them with "
     "the numbers in the retrieved rows:")
mono("unsupported = numbers(answer) − numbers(rows) − {1, 2, 3, 4}\n"
     "if unsupported is not empty: show the table rows instead of the answer")
para("The numbers 1 to 4 are always allowed because they appear in lists and in the fixed "
     "agronomist text. The check therefore misses an invented dose of 1, 2, 3 or 4. It also "
     "cannot detect a wrong product name, or a correct number next to the wrong product.")
para("The app tries up to four Gemini models in order, starting with the fastest "
     "(gemini-3.5-flash-lite). One request may take 20 seconds, and no new model is tried after "
     "45 seconds. If all fail, or no API key is set, the app shows the table rows in English.")

# ---------------------------------------------------------------- 6
h1("6. Results")
h2("6.1 Classifier on the test set")
table("Results on the 319 SAR-CLD-2024 test photos. Intervals are 95% bootstrap intervals with "
      "2,000 resamples, calculated for the networks only.", [6.6, 2.6, 2.6, 4.8],
      [["Model", "Accuracy", "Macro-F1", "Macro-F1 interval"],
       ["Majority class", "0.273", "0.061", "–"],
       ["Random forest", "0.893", "0.891", "–"],
       ["MobileNetV3, no augmentation", "0.953", "0.958", "0.935 to 0.978"],
       ["MobileNetV3, augmentation (app)", "0.956", "0.957", "0.934 to 0.978"]], bold_rows=(4,))
para("This test set shows no real difference between the two networks. Their intervals are "
     "almost identical, and each is right on a few photos that the other gets wrong (5 photos "
     "for the app model, 4 for the other).")
table("App model per class on the test set.", [6.2, 2.6, 2.6, 2.6, 2.6],
      [["Class", "Precision", "Recall", "F1", "Photos"],
       ["Bacterial blight", "0.944", "0.895", "0.919", "38"],
       ["Curl virus", "0.984", "0.953", "0.968", "64"],
       ["Healthy leaf", "0.925", "1.000", "0.961", "37"],
       ["Herbicide growth damage", "1.000", "1.000", "1.000", "42"],
       ["Leaf hopper jassids", "0.886", "0.912", "0.899", "34"],
       ["Leaf reddening", "0.954", "0.954", "0.954", "87"],
       ["Leaf variegation", "1.000", "1.000", "1.000", "17"]])
para("Jassids and bacterial blight are the hardest classes. The perfect score for leaf "
     "variegation rests on only 17 photos, so it should be read with care.")
figure(RESULTS / "confusion_cnn_small_aug_test.png",
       "Confusion matrix of the app model on the test set.", 11)
h2("6.2 External test")
table("Accuracy and macro-F1 on the two shared classes.", [6.6, 5.0, 5.0],
      [["Model", "SAR-CLD-2024 test (75)", "EWU (350)"],
       ["No augmentation", "0.960 / 0.973", "0.091 / 0.159"],
       ["Augmentation (app)", "0.947 / 0.959", "0.317 / 0.410"]], bold_rows=(2,))
para("The app model recognises 104 of 171 healthy EWU leaves but only 7 of 179 with bacterial "
     "blight. EWU shows picked leaves on paper, while SAR-CLD-2024 shows close-ups on the "
     "plant. In the Grad-CAM heat maps [6] I checked, the model mostly looks at the leaf and "
     "not at the paper, so the background alone does not seem to explain the drop.")
para("The version without augmentation had the better validation score (0.969 against 0.954). I "
     "still chose the augmented one because of this test. The EWU photos therefore influenced "
     "the choice of model, and 0.317 may be slightly optimistic.")
h2("6.3 All vision parts together")
figure(RESULTS / "coverage_curve.png",
       "Confidence rule alone: share of photos answered as “Sure” and accuracy on them. On EWU, "
       "a higher threshold hardly improves accuracy.", 11.5)
para("Figure 4 shows why a confidence threshold is not enough: on EWU the model is often "
     "confident and wrong. Table 8 counts what the app shows once the leaf check is added.")
table("What the app shows for each photo group (number of photos). “Before” is the confidence "
      "rule alone; “now” includes the leaf check.",
      [4.4, 1.7, 2.9, 2.9, 1.5, 1.6, 1.6],
      [["Photo group", "Photos", "“Sure” before (wrong)", "“Sure” now (wrong)", "A or B",
        "Retake", "Refused"],
       ["SAR-CLD-2024 test", "319", "304 (6)", "296 (6)", "18", "3", "2"],
       ["EWU, shared classes", "350", "243 (153)", "154 (67)", "144", "21", "31"],
       ["EWU, unknown diseases", "732", "450 (450)", "61 (61)", "482", "66", "123"]])
para("Every “Sure” answer for an unknown disease is wrong, because the model has no name for "
     "it. The leaf check reduces these from 450 to 61 and costs only 8 “Sure” answers on the "
     "familiar test set.")
para("The “A or B” answers are also weak on unfamiliar photos. The correct class is one of the "
     "two for 17 of 18 test photos, but for only 40 of 144 EWU photos of shared classes.")
h2("6.4 Leaf check")
table("Result of the leaf check on different photo groups.", [7.0, 2.4, 3.6, 3.6],
      [["Photo group", "Photos", "Refused", "Shown as “Sure”"],
       ["Cotton test set", "319", "0.6%", "92.8%"],
       ["Cotton test set, very close (40% crop)", "319", "4.1%", "31.3%"],
       ["Cotton test set, blurred", "319", "1.3%", "34.2%"],
       ["Cotton test set, dark", "319", "0.0%", "86.5%"],
       ["Cotton test set, too bright", "319", "3.1%", "63.3%"],
       ["Cotton, EWU (all classes)", "1,082", "14.2%", "19.9%"],
       ["Other plants, seen in training", "159", "87.4%", "1.3%"],
       ["Other plants, unseen", "72", "81.9%", "0.0%"]])
para("An earlier version refused every unfamiliar photo. It rejected 67% of the EWU cotton "
     "photos and 60% of the blurred test photos, so an unfamiliar photo now gets a warning "
     "instead. I saw the PlantDoc and EWU test results while comparing versions, which may make "
     "the numbers in Tables 8 and 9 slightly optimistic.")
h2("6.5 Advice")
para("I tested 20 cases: six problem classes in three languages and two “A or B” cases. In the "
     "first run 18 were answered and 2 timed out; a second try answered those two. All 20 "
     "answers passed the number check and cited only retrieved rows. The median response time "
     "was 6.6 seconds.")
para("An AI model (Claude), not a person, rated the answers from 1 to 5. Average correctness "
     "was 4.57 in English, 4.00 in Russian and 3.67 in Uzbek. Clarity was 3.80 on average, "
     "compared with 2.35 for the raw table.")
para("The rating also revealed two faults that the number check could not catch: herbicides "
     "that injure cotton were recommended as treatment, and some Uzbek terms were mistranslated. "
     "I added the row roles and the glossary in Section 5.2 to correct them. The ratings "
     "describe the version before these changes. No agronomist or native speaker has checked "
     "the advice.")
h2("6.6 Speed")
para("On my laptop CPU, loading the model takes about 0.1 seconds. The leaf check and the "
     "classification take about 17 milliseconds each for one 800 × 800 photo. Almost all "
     "waiting time comes from the language model. I did not measure the speed on the free "
     "server.")

# ---------------------------------------------------------------- 7
h1("7. App and deployment")
bullets(
    "**Hosting.** Streamlit Community Cloud runs the app from the GitHub repository and updates "
    "it after each push. The model file is in the repository; the photo datasets are not.",
    "**Packages.** requirements.txt holds only what the app needs, with fixed versions of "
    "PyTorch, torchvision and Streamlit. Training tools are in requirements-dev.txt.",
    "**API key.** It is stored in the server’s secrets or in a local .env file, never in the "
    "repository.",
    "**Caching.** The model is loaded once per server. Advice is kept for each combination of "
    "result and language, but failed answers are not, so the next try asks again.",
    "**Photos.** The camera component crops the photo to the frame and limits it to 1,024 "
    "pixels. Photos are saved only if the user ticks a box, and online they go only to the "
    "server’s temporary disk.",
    "**Weather.** The spraying rule needs six hours with wind up to 15 km/h, gusts up to 25 "
    "km/h, a rain chance below 50% and less than 0.5 mm of rain. These limits are my own choice, "
    "not an official standard.")
para("Two problems appeared only in real use. Changing the language created new, empty input "
     "fields, so the photo and result disappeared; fixed internal keys solved this. After one "
     "update the server ran the new app with old modules still in memory; the app now reloads "
     "its modules when their files change.")

# ---------------------------------------------------------------- 8
h1("8. Limitations and next steps")
table("Known technical limits and how I would address them.", [8.3, 8.3],
      [["Limitation", "Next step"],
       ["Accuracy collapses on a different photo style, and performance on Uzbek farms is "
        "unknown.", "Collect and label photos from Uzbek fields; retrain and test on other "
        "farms."],
       ["Wilts, Alternaria and other diseases are missing from the model.",
        "Add these classes from a source that is not also the test set."],
       ["One split and one seed were used. The validation set chose both the epoch and the "
        "upper threshold.", "Repeat with several seeds or cross-validation."],
       ["The number check does not verify product names or which dose belongs to which product.",
        "Compare every product and dose pair with the table."],
       ["The network runs twice per photo, once for the leaf check and once for the diagnosis.",
        "Reuse the 576 features, which would nearly halve the vision time."],
       ["The advice depends on a free online service, and the fallback is in English.",
        "Store checked Uzbek and Russian advice for each class."],
       ["Advice quality was rated only by an AI model.",
        "Ask an agronomist and native speakers to rate it."]])

# ---------------------------------------------------------------- 9
h1("9. How to reproduce the results")
para("The results were made with Python 3.14, PyTorch 2.15 and seed 42 on Windows. First "
     "download the four datasets [1–4] into data/raw; the README lists the links and the PlantDoc "
     "selection. Then run these commands from the project folder in PowerShell:")
mono("""python -m venv .venv
.venv\\Scripts\\Activate.ps1
pip install -r requirements-dev.txt
python src/explore_data.py                # duplicate check, image index
python src/make_splits.py                 # train / validation / test lists
python src/baselines.py                   # majority class, random forest
python src/train_cnn.py --no-augment
python src/train_cnn.py --augment
python src/evaluate.py --main small_aug   # external test, thresholds, app model
python src/gradcam.py small_aug           # heat maps
python src/unknown_check.py               # leaf check
python src/system_test.py                 # all vision parts together, intervals
python src/knowledge_base.py              # clean treatment table
streamlit run app.py                      # the app""", 9)
para("The evaluation scripts write their tables and figures to the results folder. If the model "
     "changes, delete data/cache first, because unknown_check.py reuses saved features. Small "
     "differences are possible on other hardware. Advice texts are not exactly repeatable, "
     "because Gemini can answer differently each time and its models change.")

h1("10. Use of AI tools")
para("I used Claude (Anthropic) in Claude Code as a coding assistant. It helped to write and "
     "debug the code, run the evaluations and draft this report, and it gave the advice ratings "
     "in Section 6.5. Google Gemini writes the advice inside the app.")

h1("References")
for i, ref in enumerate([
    "SAR-CLD-2024: cotton leaf disease dataset. Daffodil International University, Mendeley "
    "Data, 2024. https://doi.org/10.17632/b3jy2p6k8w",
    "Cotton Leaf Image Dataset for Disease Classification. East West University, Mendeley Data, "
    "2025. https://doi.org/10.17632/t9hgvk2h9p.1",
    "A Comprehensive Dataset of Cotton Plant Diseases for National Disease Identification and "
    "Treatment Guidance. Mendeley Data, 2025. https://doi.org/10.17632/533j2mzd4s.1",
    "Singh, D., Jain, N., Jain, P., Kayal, P., Kumawat, S., Batra, N. PlantDoc: A Dataset for "
    "Visual Plant Disease Detection. CoDS-COMAD 2020. https://doi.org/10.1145/3371158.3371196",
    "Howard, A., et al. Searching for MobileNetV3. ICCV 2019.",
    "Selvaraju, R. R., et al. Grad-CAM: Visual Explanations from Deep Networks via "
    "Gradient-based Localization. ICCV 2017."], start=1):
    p = para(f"[{i}]\t{ref}")
    p.paragraph_format.left_indent, p.paragraph_format.first_line_indent = Cm(0.9), Cm(-0.9)
    p.paragraph_format.tab_stops.add_tab_stop(Cm(0.9))
    p.paragraph_format.space_after = Pt(3)
para("Weather data in the app: Open-Meteo.com (CC BY 4.0).")

doc.save(OUT)
print("saved", OUT)
