"""Builds report/report_thamilmathy.docx from the text below and the figures in results/.

Run from the project folder:  python report/make_report.py   (needs python-docx)
"""
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
OUT = ROOT / "report/report_thamilmathy.docx"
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
            if j and rows[1][j][0].isdigit():   # number columns: right, header too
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


page_number()
doc.core_properties.title = "CottonCare: final project report"
doc.core_properties.author = "Thamilmathy Thavakkumar"

# ---------------------------------------------------------------- title
doc.add_paragraph("CottonCare: a photo-based cotton leaf check with advice in Uzbek, "
                  "Russian and English", style="Title")
para("**Thamilmathy Thavakkumar** · CSAI-3210 Introduction to AI · Webster University in "
     "Tashkent · Final project report, December 2026")
para("App: https://cottoncare.streamlit.app/ · Code: "
     "https://github.com/thuva1999/Final_Thamilmathy")

h1("Summary")
para("CottonCare is a web app for cotton farmers in Uzbekistan. The farmer photographs a "
     "cotton leaf. The app names the most likely disease, pest or stress problem, says how "
     "sure it is, and gives short advice with sources in Uzbek, Russian or English. It joins "
     "two AI areas: a computer vision model that I trained and evaluated, and a pretrained "
     "language model that writes advice from a published treatment table.")
bullets(
    "**On its own dataset the classifier works well:** 95.6% accuracy and 0.957 macro-F1 on "
    "319 test photos. The best baseline, a random forest, reaches 0.891.",
    "**On photos from another university it does not:** accuracy falls to 31.7% on the two "
    "classes both datasets share. This is the most important finding of the project.",
    "**The app is built around this weakness.** It refuses most leaves of other plants, says "
    "“not sure” when a photo looks unlike the training photos, and tells the farmer when to "
    "call an agronomist.",
    "**CottonCare is a first check, not a replacement for an agronomist.** It has not been "
    "tested on leaves from Uzbek fields or by farmers.")

# ---------------------------------------------------------------- 1
h1("1. Problem and user")
para("A cotton farmer in Uzbekistan will use this to photograph a cotton leaf and learn which "
     "disease or problem it has and what to do about it, in Uzbek, Russian or English.")
para("Cotton is one of Uzbekistan’s main crops, and many farms are far from an agronomist. "
     "Different problems can look similar on a leaf. A wrong guess can lead to the wrong "
     "pesticide, which costs money and can harm people and soil. Much of the treatment "
     "information is in English. A quick first check on a phone can help the farmer decide "
     "whether to act, take a better photo or ask an expert.")

# ---------------------------------------------------------------- 2
h1("2. How the system works")
figure(RESULTS / "fig_pipeline.png",
       "The pipeline. Blue steps are computer vision (Area 4), orange steps are the language "
       "model with retrieval (Area 5).")
para("The two areas depend on each other. The predicted class is the search query for the "
     "treatment table, and the confidence band decides what the language model is asked to "
     "write: full advice, or how to tell two possible problems apart. Without the classifier "
     "there is nothing to retrieve; without the language model the farmer gets only a class "
     "name or an English table.")

# ---------------------------------------------------------------- 3
h1("3. Data")
table("Datasets. All four are published under CC BY 4.0. No standard teaching dataset is used.",
      [4.6, 7.0, 5.0],
      [["Dataset", "Content", "Use"],
       ["SAR-CLD-2024, Daffodil International University [1]",
        "Original field photos: 2,137 in 7 classes. The 7,000 augmented copies are not used.",
        "Train, validation and test"],
       ["Cotton Leaf Image Dataset, East West University (EWU) [2]",
        "1,373 original photos in 5 classes; 2 classes are shared with SAR-CLD-2024.",
        "External test only"],
       ["Cotton disease treatment dataset [3]",
        "71 rows on 12 cotton diseases and pests: symptoms, treatment, prevention.",
        "Knowledge base for the advice"],
       ["PlantDoc, IIT Gandhinagar [4]",
        "773 selected photos of leaves of other plants (542 for training, 231 for testing).",
        "“Not a cotton leaf” check"]])
para("The seven SAR-CLD-2024 classes are bacterial blight, curl virus, healthy leaf, herbicide "
     "growth damage, leaf hopper jassids, leaf reddening (“Leaf Redding” in the dataset) and "
     "leaf variegation.")
h2("Problems found in the data")
bullets(
    "**The same photo with two labels.** A perceptual-hash check found 293 near-duplicate "
    "pairs. Six pairs in SAR-CLD-2024 had different labels, for example the same photo as "
    "curl virus and as healthy leaf. I removed those 12 photos.",
    "**Duplicates that could leak into the test set.** I kept all other near-duplicates in "
    "the same split, so no near-duplicate pair crosses the splits. In EWU I kept one photo "
    "per group, which left 1,082 photos.",
    "**Uneven classes.** The largest class has 578 photos and the smallest 116. I therefore "
    "use macro-F1, which counts every class equally, and a class-weighted loss.")
para("The final SAR-CLD-2024 split is 1,487 training, 319 validation and 319 test photos "
     "(70/15/15, stratified, seed 42).")
figure(RESULTS / "example_grid.png", "One example photo per class from both image datasets. "
       "SAR-CLD-2024 shows leaves on the plant; EWU shows picked leaves on paper.", 14.5)

# ---------------------------------------------------------------- 4
h1("4. Methods")
h2("4.1 Leaf classifier")
para("The classifier is a MobileNetV3-Small network [5] with ImageNet weights. It is small "
     "(5.9 MB) and fast enough for a free server without a GPU. A photo is resized to 224 × 224 "
     "pixels. The convolutional layers turn it into 576 features that describe colours, edges "
     "and textures, and the last layers turn these features into one probability per class.")
para("I trained it in two phases on a laptop CPU. First, only the new classification layers "
     "learned (5 epochs, learning rate 0.001). Then the second half of the network also learned "
     "(10 epochs, learning rate 0.0001). I trained one version without augmentation and one "
     "with random crops, flips, rotation and colour changes. Training took 8 and 11 minutes.")
para("The two baselines use the same split: always predicting the largest class, and a random "
     "forest on 54 hand-made colour and texture features (HSV histograms, LBP and GLCM).")
h2("4.2 Confidence rule")
para("The highest class probability decides what the app says. I chose the upper threshold on "
     "the validation set, as the lowest value that keeps at least 98% accuracy.")
bullets("**High (at least 0.754):** one diagnosis and full advice.",
        "**Medium (0.5 to 0.754):** “possibly A or B” and how to tell them apart.",
        "**Low (below 0.5):** no diagnosis; the app asks for a clearer photo.")
h2("4.3 Cotton leaf check")
para("The classifier knows only cotton, so it also gives an apple leaf a cotton disease. Two "
     "checks on the 576 features reduce this problem:")
bullets(
    "**Is it cotton?** A logistic regression separates cotton from other leaves. It also "
    "learns from zoomed, blurred, darker and brighter copies of the training photos. Apple, "
    "grape and corn were kept out of its training, so they test it on unseen plants.",
    "**Does the photo look familiar?** The app compares the photo with the five most similar "
    "training photos. If the similarity is too low, the app never says “Sure” and shows a "
    "warning.")
h2("4.4 Advice from the knowledge base")
para("The app first looks up the rows for the predicted class in the treatment table. A search "
     "with sentence embeddings is the backup for text without an exact match. Google Gemini "
     "then writes the advice from these rows only [6]: what it is, what to do now and how to "
     "prevent it. A fixed text explains when to call an agronomist. Every point cites its row.")
para("If the answer contains a number that is not in the rows, the app rejects it and shows "
     "the table rows instead. It does the same when the AI service is not available. This check "
     "covers numbers such as doses; it does not prove that every sentence is correct.")

# ---------------------------------------------------------------- 5
h1("5. Results")
h2("5.1 Classifier on the test set")
table("Results on the 319 SAR-CLD-2024 test photos.", [8.6, 4.0, 4.0],
      [["Model", "Accuracy", "Macro-F1"],
       ["Majority class", "27.3%", "0.061"],
       ["Random forest", "89.3%", "0.891"],
       ["MobileNetV3-Small, no augmentation", "95.3%", "0.958"],
       ["MobileNetV3-Small, with augmentation (in the app)", "95.6%", "0.957"]], bold_rows=(4,))
para("The network beats the random forest by about 0.07 macro-F1. Augmentation makes no real "
     "difference on this test set: the two versions differ by one photo. Recall is lowest for "
     "bacterial blight (0.895) and jassids (0.912). Of the 14 errors, 8 are mix-ups among "
     "bacterial blight, jassids and leaf reddening, which all discolour the leaf.")
figure(RESULTS / "confusion_cnn_small_aug_test.png",
       "Confusion matrix of the app model on the test set.", 11.5)
h2("5.2 Photos from another university")
table("The same models on the two shared classes (bacterial blight and healthy leaf).",
      [6.6, 5.0, 5.0],
      [["Model", "SAR-CLD-2024 test (75 photos)", "EWU (350 photos)"],
       ["No augmentation", "96.0% / F1 0.973", "9.1% / F1 0.159"],
       ["With augmentation", "94.7% / F1 0.959", "31.7% / F1 0.410"]], bold_rows=(2,))
para("Both models fail on the EWU photos. Bacterial blight is almost never recognised (recall "
     "0.039), and many leaves are called curl virus. The heat maps in Figure 4 show that the "
     "model mostly looks at the leaf, not the paper. The likely reason is that the photos are "
     "different: whole picked leaves on paper instead of close-ups on the plant, and blight "
     "that appears as holes instead of small spots.")
figure(RESULTS / "gradcam_ewu_small_aug.png",
       "Grad-CAM heat maps [7] for six EWU photos. Bright areas influenced the prediction most. "
       "Five of the six predictions are wrong.")
para("I chose the version with augmentation for the app because it is more robust here. This "
     "means the EWU photos influenced my choice of model, so 31.7% may be slightly optimistic.")
h2("5.3 Confidence rule")
table("How often each answer is given, and how often it is right (before the leaf check).",
      [5.6, 2.2, 2.2, 2.2, 4.4],
      [["Photos", "High", "Medium", "Low", "Accuracy when high"],
       ["SAR-CLD-2024 test (319)", "95.3%", "3.8%", "0.9%", "98.0%"],
       ["EWU, shared classes (350)", "69.4%", "23.1%", "7.4%", "37.0%"]])
para("On familiar photos the rule works: a “sure” answer is right 98% of the time. On the EWU "
     "photos the model stays confident while it is wrong. A confidence threshold alone "
     "therefore cannot protect the farmer from unfamiliar photos. This is why I added the "
     "leaf check.")
h2("5.4 Cotton leaf check")
para("My first version used only the similarity to the training photos. In use, the app then "
     "refused most cotton leaves. Tests confirmed it: 60% of blurred and 67% of EWU cotton "
     "photos were refused. The current version learns from altered photos and uses similarity "
     "only for the warning.")
table("Share of photos refused as “not a cotton leaf”, and share shown as “Sure” now.",
      [6.4, 1.8, 2.8, 2.8, 2.8],
      [["Photos", "Number", "Refused, first version", "Refused, now", "Shown as “Sure”, now"],
       ["Cotton test set", "319", "1.9%", "0.6%", "92.8%"],
       ["Cotton test set, blurred", "319", "59.6%", "1.3%", "34.2%"],
       ["Cotton test set, very close", "319", "65.2%", "4.1%", "31.3%"],
       ["Cotton, EWU (all classes)", "1,082", "66.9%", "14.2%", "19.9%"],
       ["Other plants, seen in training", "159", "91.8%", "87.4%", "1.3%"],
       ["Other plants, unseen", "72", "93.1%", "81.9%", "0.0%"],
       ["Apple only (part of unseen)", "29", "82.8%", "93.1%", "0.0%"]])
para("Without any check, 61% of the 231 leaves of other plants got a “Sure” cotton diagnosis; "
     "now about 1% do. About 14% still pass as cotton. The warning is also useful: for EWU "
     "photos of the shared classes, the diagnosis was right for 49% of the familiar photos but "
     "only 5% of the unfamiliar ones. I saw the test results while comparing versions, so "
     "these numbers may be slightly optimistic too.")
h2("5.5 Advice")
para("I generated advice for 20 cases: the six problem classes in three languages, plus two "
     "“A or B” cases. In the first run Gemini answered 18 of 20; two requests timed out, and "
     "the app would have shown the table rows. After a second try for those two, all 20 "
     "answers passed the number check and cited only retrieved rows. The median time was 6.6 "
     "seconds.")
table("Advice ratings from 1 (poor) to 5 (good), given by an AI model (Claude), not by a person.",
      [4.6, 2.4, 3.2, 3.2, 3.2],
      [["Language", "Cases", "Correctness", "Clarity", "Clarity of raw table"],
       ["English", "7", "4.57", "4.00", "3.00"],
       ["Russian", "7", "4.00", "4.14", "2.00"],
       ["Uzbek", "6", "3.67", "3.17", "2.00"],
       ["All", "20", "4.10", "3.80", "2.35"]], bold_rows=(4,))
para("The written advice was rated clearer than the raw table in every language. Uzbek, the "
     "most important language for the user, was the weakest. The rating also found real errors:")
bullets(
    "Herbicides that damage cotton were listed as a treatment, because I had put one table row "
    "in the wrong group.",
    "Some Uzbek farming terms were mistranslated. For example, “early sowing” became “morning "
    "sowing”.")
para("I corrected the row, added a glossary of farming terms and made the instructions to the "
     "language model stricter. A repeat check of 12 Uzbek and Russian cases no longer showed "
     "the mistranslations I had targeted. The ratings in Table 6 describe the version before "
     "these corrections. The advice has not yet been checked by an agronomist or a native "
     "speaker.")

# ---------------------------------------------------------------- 6
h1("6. The app")
figure(ROOT / "report/app_screens.png",
       "The live app on a phone-size screen: a result, advice in Uzbek, a refused leaf of "
       "another plant, and the weather page.")
para("The app is built with Streamlit and runs on Streamlit Community Cloud. It opens in a "
     "phone browser without an account. The main parts are:")
bullets(
    "**Check a leaf:** upload a photo or scan a leaf with the back camera, then see the result "
    "and the advice with its sources.",
    "**My checks:** the results of the current visit.",
    "**Weather:** a forecast for 13 regional centres and a simple rule for when to spray. The "
    "wind and rain limits are my own rule, not an official standard.",
    "**Calendar:** tasks for each stage of the season, taken from the treatment table. The "
    "months are approximate.",
    "**About:** method, results, limits and dataset sources.")
para("Testing on a phone found problems that tests on the computer had missed, such as the "
     "result disappearing when the language changed. These are fixed.")

# ---------------------------------------------------------------- 7
h1("7. Limitations")
bullets(
    "**Unfamiliar photos.** The classifier is reliable only on photos similar to its training "
    "photos. Accuracy on Uzbek farms is unknown.",
    "**Only seven classes.** Fusarium wilt, Verticillium wilt, Alternaria and others are "
    "unknown to the model and may be given a wrong name.",
    "**Leaf check errors.** Some leaves of other plants pass, and some real cotton is refused. "
    "The farmer can still ask for the result, with a warning.",
    "**Advice is not local.** The treatment table is general, so some products may not be "
    "registered in Uzbekistan.",
    "**Outside services.** The app needs internet, and the advice depends on a free AI service "
    "that is sometimes overloaded. The backup table is in English.",
    "**No user test.** No farmer has used the app in a field yet.")

h1("8. Ethics and privacy")
para("The main risk is that a farmer trusts a wrong diagnosis and sprays the wrong product, or "
     "misses a spreading disease. The app reduces this risk with “not sure” answers, warnings, "
     "cited sources, the number check and a clear note that it does not replace an agronomist. "
     "It cannot remove the risk.")
para("Photos are not saved unless the user ticks a box to allow it, and they are never sent to "
     "the language model; it receives only the predicted class and the table rows. All datasets "
     "are cited. The repository does not contain the photo collections, only a few small "
     "example figures.")

h1("9. Conclusion and next steps")
para("CottonCare shows that a small network can recognise seven cotton leaf conditions with "
     "95.6% accuracy on photos like its training data, and that its output can guide a language "
     "model to useful advice with sources. The external test shows that this score does not "
     "carry over to a different kind of photo. I would improve it in this order:")
bullets("Collect and label leaf photos from Uzbek fields, retrain the model and test it on "
        "photos from other farms.",
        "Add the missing diseases, especially the wilts.",
        "Have an agronomist and a native Uzbek speaker check the advice.",
        "Test the app with a small group of farmers.",
        "Make a version that works without internet.", style="List Number")

h1("10. Use of AI tools")
para("I used Claude (Anthropic) in Claude Code as a coding assistant. It helped to write and "
     "debug the code, run the evaluations and draft this report, and it gave the advice ratings "
     "in Table 6. Google Gemini writes the advice inside the app.")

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
    "Lewis, P., et al. Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks. "
    "NeurIPS 2020.",
    "Selvaraju, R. R., et al. Grad-CAM: Visual Explanations from Deep Networks via "
    "Gradient-based Localization. ICCV 2017."], start=1):
    p = para(f"[{i}]\t{ref}")
    p.paragraph_format.left_indent, p.paragraph_format.first_line_indent = Cm(0.9), Cm(-0.9)
    p.paragraph_format.tab_stops.add_tab_stop(Cm(0.9))
    p.paragraph_format.space_after = Pt(3)
para("Weather data in the app: Open-Meteo.com (CC BY 4.0).")

doc.save(OUT)
print("saved", OUT)
