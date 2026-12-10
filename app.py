"""Step 7: CottonCare Streamlit app.

A farmer takes or uploads a photo of one cotton leaf. The classifier (Step 4/5) says
which problem it most likely has, with a confidence band; the advisor (Step 6) gives
source-based advice in English, Uzbek or Russian.

Run from the project folder:  streamlit run app.py
"""
import html
import os
import sys
from datetime import datetime
from pathlib import Path

import streamlit as st
from PIL import Image

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from advisor import class_label, get_advice, source_citation  # noqa: E402
from classifier import load_model, classify  # noqa: E402

UPLOADS = ROOT / "uploads"   # only used when the user ticks "allow saving" (gitignored)

LANGUAGES = {"English": "en", "O'zbekcha": "uz", "Русский": "ru"}

UI = {
    "en": {
        "page_diagnose": "Check a leaf", "page_about": "About",
        "tagline": "Photo of a cotton leaf → problem + what to do",
        "step_photo": "Add a photo", "step_result": "Result", "step_advice": "Advice",
        "or": "or", "sure": "Sure", "not_sure": "Not sure", "retake_badge": "Retake photo",
        "subtitle": "Photograph one cotton leaf to find out which disease or problem it "
                    "most likely has, and what to do about it.",
        "tip": "**Photo tip:** a close-up of **one leaf on the plant**, in daylight, with "
               "the leaf filling most of the picture. The model was trained on such photos "
               "and is much less reliable on picked leaves or whole plants.",
        "camera": "Take a photo", "upload": "Upload a photo",
        "upload_label": "Choose a leaf photo (JPG or PNG). On a phone you can also take a "
                        "new photo with your camera here.",
        "photo_source": "Photo source",
        "save": "Allow saving my photo to improve the model",
        "saved": "Thank you, your photo was saved.",
        "your_photo": "Your photo", "result": "Result",
        "high": "High confidence", "medium": "Not sure: two possible problems",
        "low": "Too unsure for a diagnosis",
        "confidence": "Confidence", "runner_up": "Second most likely",
        "top3": "Top 3 guesses", "advice": "Advice",
        "thinking": "Writing advice... (can take up to 45 seconds)",
        "by_ai": "Written by AI ({model}) only from the knowledge-base rows below.",
        "by_table": "Shown directly from the knowledge base.",
        "sources": "Sources used (knowledge-base rows)",
        "technical": "Technical note",
        "disclaimer": "This is a **first check, not a replacement for an agronomist**. "
                      "Always read the product label and follow local rules before using "
                      "any chemical.",
        "privacy": "Your photo is not saved unless you tick the box above.",
    },
    "uz": {
        "page_diagnose": "Bargni tekshirish", "page_about": "Ilova haqida",
        "tagline": "Paxta bargi surati → muammo + nima qilish kerak",
        "step_photo": "Surat qo'shing", "step_result": "Natija", "step_advice": "Maslahat",
        "or": "yoki", "sure": "Ishonchli", "not_sure": "Aniq emas",
        "retake_badge": "Qayta suratga oling",
        "subtitle": "Bitta paxta bargini suratga oling: ilova uning qaysi kasallik yoki "
                    "muammoga ega ekanini va nima qilish kerakligini aytadi.",
        "tip": "**Surat bo'yicha maslahat:** **o'simlikdagi bitta bargni** kunduzgi "
               "yorug'likda yaqindan, barg rasmning katta qismini egallaydigan qilib "
               "suratga oling. Uzilgan barglar yoki butun o'simlik suratlarida model "
               "ancha kam ishonchli.",
        "camera": "Suratga olish", "upload": "Surat yuklash",
        "upload_label": "Barg suratini tanlang (JPG yoki PNG). Telefonda shu yerda kamera "
                        "bilan yangi surat ham olishingiz mumkin.",
        "photo_source": "Surat manbasi",
        "save": "Modelni yaxshilash uchun suratimni saqlashga ruxsat beraman",
        "saved": "Rahmat, suratingiz saqlandi.",
        "your_photo": "Sizning suratingiz", "result": "Natija",
        "high": "Yuqori ishonch", "medium": "Aniq emas: ikki ehtimoliy muammo",
        "low": "Tashxis uchun ishonch juda past",
        "confidence": "Ishonch", "runner_up": "Ikkinchi ehtimoliy",
        "top3": "Eng ehtimoliy 3 ta javob", "advice": "Maslahat",
        "thinking": "Maslahat yozilmoqda... (45 soniyagacha davom etishi mumkin)",
        "by_ai": "Sun'iy intellekt ({model}) tomonidan faqat quyidagi bilimlar bazasi "
                 "qatorlari asosida yozilgan.",
        "by_table": "To'g'ridan-to'g'ri bilimlar bazasidan ko'rsatilgan.",
        "sources": "Foydalanilgan manbalar (bilimlar bazasi qatorlari)",
        "technical": "Texnik izoh",
        "disclaimer": "Bu **dastlabki tekshiruv, agronom o'rnini bosmaydi**. Har qanday "
                      "kimyoviy vositadan foydalanishdan oldin yorlig'ini o'qing va mahalliy "
                      "qoidalarga amal qiling.",
        "privacy": "Yuqoridagi belgini qo'ymasangiz, suratingiz saqlanmaydi.",
    },
    "ru": {
        "page_diagnose": "Проверить лист", "page_about": "О приложении",
        "tagline": "Фото листа хлопчатника → проблема + что делать",
        "step_photo": "Добавьте фото", "step_result": "Результат", "step_advice": "Совет",
        "or": "или", "sure": "Уверенно", "not_sure": "Нет уверенности",
        "retake_badge": "Переснимите фото",
        "subtitle": "Сфотографируйте один лист хлопчатника, чтобы узнать, какая болезнь "
                    "или проблема у него наиболее вероятна и что делать.",
        "tip": "**Совет по фото:** снимайте крупным планом **один лист на растении**, при "
               "дневном свете, чтобы лист занимал большую часть кадра. На сорванных листьях "
               "или снимках целого растения модель работает гораздо хуже.",
        "camera": "Сделать фото", "upload": "Загрузить фото",
        "upload_label": "Выберите фото листа (JPG или PNG). На телефоне здесь можно "
                        "также сделать новое фото камерой.",
        "photo_source": "Источник фото",
        "save": "Разрешаю сохранить моё фото для улучшения модели",
        "saved": "Спасибо, ваше фото сохранено.",
        "your_photo": "Ваше фото", "result": "Результат",
        "high": "Высокая уверенность", "medium": "Нет уверенности: две возможные проблемы",
        "low": "Слишком низкая уверенность для диагноза",
        "confidence": "Уверенность", "runner_up": "Второй вероятный вариант",
        "top3": "Три наиболее вероятных варианта", "advice": "Совет",
        "thinking": "Пишем совет... (может занять до 45 секунд)",
        "by_ai": "Написано ИИ ({model}) только на основе строк базы знаний ниже.",
        "by_table": "Показано напрямую из базы знаний.",
        "sources": "Использованные источники (строки базы знаний)",
        "technical": "Техническое примечание",
        "disclaimer": "Это **предварительная проверка, она не заменяет агронома**. Перед "
                      "применением любого химического препарата прочитайте этикетку и "
                      "соблюдайте местные правила.",
        "privacy": "Ваше фото не сохраняется, если вы не поставите отметку выше.",
    },
}

# Look of each confidence band: icon + label + colour (never colour alone)
BAND_LOOK = {"high": ("✅", "sure"), "medium": ("⚠️", "not_sure"), "low": ("📷", "retake_badge")}

CSS = """
<style>
#MainMenu, footer, [data-testid="stToolbar"], [data-testid="stDecoration"] { display: none; }
[data-testid="stHeader"] { background: transparent; }
.block-container { padding-top: 1.2rem; max-width: 760px; }

.cc-hero { display: flex; align-items: center; gap: 14px; padding: 18px 20px;
  border-radius: 18px; color: #fff; margin-bottom: 6px;
  background: linear-gradient(135deg, #1b5e20 0%, #2e7d32 55%, #66a35a 100%);
  box-shadow: 0 6px 18px rgba(27, 94, 32, .18); }
.cc-logo { font-size: 2.3rem; background: rgba(255,255,255,.16); border-radius: 14px;
  width: 58px; height: 58px; display: flex; align-items: center; justify-content: center; }
.cc-title { font-size: 1.7rem; font-weight: 800; line-height: 1.1; }
.cc-tag { font-size: .95rem; opacity: .92; margin-top: 2px; }

.cc-step { display: flex; align-items: center; gap: 10px; margin: 18px 0 8px;
  font-weight: 800; font-size: 1.1rem; color: #1f2a1f; }
.cc-step span { background: #2e7d32; color: #fff; width: 28px; height: 28px;
  border-radius: 50%; display: inline-flex; align-items: center; justify-content: center;
  font-size: .95rem; }

.cc-note { border-radius: 14px; padding: 12px 14px; font-size: .93rem; line-height: 1.45;
  display: flex; gap: 10px; margin: 6px 0; }
.cc-note .ic { font-size: 1.3rem; line-height: 1.2; }
.cc-tip { background: #eaf3e6; color: #1f3d1f; }
.cc-warn { background: #fff6e5; color: #5c3d00; }

.cc-card { border-radius: 16px; padding: 16px 18px; background: #fff;
  border: 1px solid #e3e8df; border-left: 7px solid var(--c);
  box-shadow: 0 3px 12px rgba(0,0,0,.05); }
.cc-badge { display: inline-block; font-weight: 700; font-size: .85rem; color: var(--c);
  background: var(--bg); border-radius: 999px; padding: 3px 11px; }
.cc-name { font-size: 1.45rem; font-weight: 800; color: #1f2a1f; margin: 8px 0 4px;
  line-height: 1.2; }
.cc-row { display: flex; justify-content: space-between; font-size: .9rem; color: #4a564a;
  margin-top: 8px; }
.cc-bar { height: 9px; background: #edf0ea; border-radius: 99px; overflow: hidden;
  margin-top: 4px; }
.cc-bar div { height: 100%; background: var(--c); border-radius: 99px; }
.cc-high { --c: #2e7d32; --bg: #e8f5e9; }
.cc-medium { --c: #b26a00; --bg: #fff3dc; }
.cc-low { --c: #c62828; --bg: #fdecea; }

[data-testid="stFileUploaderDropzone"] { border: 2px dashed #8bbf7f; border-radius: 14px;
  background: #f6faf3; }
[data-testid="stImage"] img { border-radius: 14px; max-height: 280px; object-fit: cover; }
[data-testid="stVerticalBlockBorderWrapper"] { border-radius: 16px; }
.st-key-advice { background: #fff; border-radius: 16px; }
[data-testid="stMarkdownContainer"] h3 { font-size: 1.12rem; font-weight: 800;
  color: #1b5e20; padding: .9rem 0 .2rem; }
[data-testid="stExpander"] details { border-radius: 12px; }
</style>
"""


def inject_css():
    st.html(CSS)


def hero(t):
    st.html(f"""<div class="cc-hero"><div class="cc-logo">🌱</div><div>
      <div class="cc-title">CottonCare</div>
      <div class="cc-tag">{html.escape(t["tagline"])}</div></div></div>""")


def step(number, label):
    st.html(f'<div class="cc-step"><span>{number}</span>{html.escape(label)}</div>')


def note(kind, icon, markdown_text):
    """Small coloured box (tip / warning); **bold** in the text becomes <b>."""
    text = html.escape(markdown_text)
    parts = text.split("**")
    text = "".join(f"<b>{x}</b>" if i % 2 else x for i, x in enumerate(parts))
    st.html(f'<div class="cc-note cc-{kind}"><div class="ic">{icon}</div><div>{text}</div></div>')


def bar_row(label, p):
    return (f'<div class="cc-row"><span>{html.escape(label)}</span><b>{p:.0%}</b></div>'
            f'<div class="cc-bar"><div style="width:{p * 100:.1f}%"></div></div>')


# ---------- Cached resources ----------

@st.cache_resource
def get_model():
    """Load the classifier once per server (not on every click)."""
    return load_model()


@st.cache_data(show_spinner=False, max_entries=200)
def cached_advice(top, band, language):
    """Same result + language -> reuse the advice (saves LLM calls and waiting time)."""
    return get_advice(list(top), band, language)


def use_streamlit_secret():
    """On Streamlit Cloud the key comes from st.secrets instead of the .env file."""
    try:
        if "LLM_API_KEY" in st.secrets and not os.getenv("LLM_API_KEY"):
            os.environ["LLM_API_KEY"] = st.secrets["LLM_API_KEY"]
    except Exception:  # no secrets file locally: .env is used instead
        pass


# ---------- Page parts ----------

def photo_input(t):
    """Camera or upload; returns the uploaded file (or None)."""
    # Upload is the default; the live camera starts only when the user picks it
    # (st.tabs would start the camera at once, even in a hidden tab).
    choice = st.radio(t["photo_source"], [t["upload"], t["camera"]], horizontal=True,
                      label_visibility="collapsed")
    if choice == t["camera"]:
        return st.camera_input(t["camera"], label_visibility="collapsed")
    return st.file_uploader(t["upload_label"], type=["jpg", "jpeg", "png"])


def save_photo(photo_file, top):
    """Save the photo only with the user's permission (file name = time + prediction)."""
    UPLOADS.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    label = top[0][0].replace(" ", "_")
    suffix = Path(photo_file.name).suffix or ".jpg"
    (UPLOADS / f"{stamp}_{label}{suffix}").write_bytes(photo_file.getvalue())


def result_card(top, band, lang, t):
    """Card: badge (icon + words), disease name, confidence bars; colour = band."""
    (best, p_best), (second, p_second) = top[0], top[1]
    icon, badge_key = BAND_LOOK[band]
    if band == "high":
        name = class_label(best, lang)
        rows = bar_row(t["confidence"], p_best) + bar_row(
            f'{t["runner_up"]}: {class_label(second, lang)}', p_second)
    elif band == "medium":
        name = f'{class_label(best, lang)} {t["or"]} {class_label(second, lang)}'
        rows = bar_row(class_label(best, lang), p_best) + bar_row(class_label(second, lang),
                                                                  p_second)
    else:
        name = t["low"]
        rows = bar_row(f'{t["confidence"]}: {class_label(best, lang)}', p_best)
    st.html(f"""<div class="cc-card cc-{band}">
      <span class="cc-badge">{icon} {html.escape(t[badge_key])}</span>
      <div class="cc-name">{html.escape(name)}</div>{rows}</div>""")
    with st.expander(t["top3"]):
        for cls, p in top:
            st.progress(p, text=f"{class_label(cls, lang)}: {p:.1%}")


def advice_section(top, band, lang, t):
    """Advice text, how it was made, and the source rows."""
    step(3, t["step_advice"])
    with st.spinner(t["thinking"]):
        advice = cached_advice(tuple(top), band, lang)
    with st.container(border=True, key="advice"):
        st.markdown(advice.markdown)
        if advice.method == "llm":
            st.caption("🤖 " + t["by_ai"].format(model=advice.model))
        elif advice.method == "fallback":
            st.caption("📚 " + t["by_table"])
    if not advice.sources.empty:
        with st.expander(t["sources"]):
            st.dataframe(advice.sources[["row_id", "disease", "feature", "text"]],
                         hide_index=True, width="stretch")
            st.caption(source_citation())
    if advice.note:
        with st.expander(t["technical"]):
            st.caption(advice.note)


def diagnose_page(lang, t):
    step(1, t["step_photo"])
    note("tip", "📸", t["tip"])
    photo_file = photo_input(t)
    allow_save = st.checkbox(t["save"])
    st.caption("🔒 " + t["privacy"])
    if photo_file is None:
        return

    image = Image.open(photo_file)
    model, info = get_model()
    top, band = classify(image, model, info)

    step(2, t["step_result"])
    col_photo, col_result = st.columns([2, 3], vertical_alignment="center")
    with col_photo:
        st.image(image, width="stretch")
    with col_result:
        result_card(top, band, lang, t)

    advice_section(top, band, lang, t)
    note("warn", "⚠️", t["disclaimer"])

    if allow_save:
        save_photo(photo_file, top)
        st.toast(t["saved"])


def about_page():
    """About page (English only): how it works, results, limits, datasets with DOIs."""
    _, info = get_model()
    ext = {row["dataset"]: row for row in info["external_test"]}
    st.markdown(f"""
### How CottonCare works
1. **Computer vision.** A MobileNetV3-Small network (ImageNet weights, fine-tuned with
   augmentation) sorts the photo into one of 7 classes:
   {", ".join(info["classes"])}.
2. **Confidence rule.** If the best class has at least {info["thresholds"]["high"]:.0%}
   probability, the app gives a diagnosis. Between {info["thresholds"]["low"]:.0%} and
   {info["thresholds"]["high"]:.0%} it says "possibly A or B" and how to tell them apart.
   Below {info["thresholds"]["low"]:.0%} it asks for a clearer photo.
3. **Advice (retrieval + language model).** The rows for the predicted problem are taken
   from a published cotton treatment table. Google Gemini rewrites only these rows into
   short advice in English, Uzbek or Russian. If the AI answer contains numbers that are
   not in the table, or the AI is not available, the table rows are shown directly.

### How well it works
- Test photos from SAR-CLD-2024 (not used for training): accuracy
  **{info["test_metrics"]["accuracy"]:.1%}**, macro-F1 **{info["test_metrics"]["macro_f1"]:.3f}**.
- Photos from a different dataset (East West University; bacterial blight and healthy
  leaves only): accuracy **{ext["EWU external"]["accuracy"]:.1%}**. These are picked leaves
  photographed on paper, so the model is much weaker on photos that look different from
  its training photos. Please follow the photo tip.

### Limits
- Only the 7 classes above are known. Other diseases (for example Fusarium or
  Verticillium wilt) will be given a wrong class, sometimes with high confidence.
- Uzbek and Russian texts were machine-assisted and still need a check by a native speaker.
- This is a student project (CSAI-3210, Webster University in Tashkent), not an
  official agricultural service.

### Privacy
Photos are processed in memory and are **not saved** unless you tick
"allow saving my photo to improve the model". In the online version, saved photos
are kept only on the server's temporary disk and are deleted when the app restarts.

### Datasets (please cite)
1. *SAR-CLD-2024: cotton leaf disease dataset.* Daffodil International University.
   Mendeley Data, 2024. DOI [10.17632/b3jy2p6k8w](https://doi.org/10.17632/b3jy2p6k8w).
   Used for training and testing the classifier (original images only).
2. *Cotton Leaf Image Dataset for Disease Classification.* East West University.
   Mendeley Data, 2025. DOI [10.17632/t9hgvk2h9p.1](https://doi.org/10.17632/t9hgvk2h9p.1).
   Used as an external test set.
3. *A Comprehensive Dataset of Cotton Plant Diseases for National Disease Identification and Treatment Guidance* (cotton disease treatment dataset). Mendeley Data, 2025.
   DOI [10.17632/533j2mzd4s.1](https://doi.org/10.17632/533j2mzd4s.1).
   Used as the knowledge base for the advice.

### Licence
All three datasets are published under
[Creative Commons Attribution 4.0 (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/).
**Changes made:** the image datasets were only used to train and test the model (no images
are shown or shared by this app). The treatment table is shown in a cleaned form: empty
rows removed, typos in the feature names fixed, row ids (KB001–KB071) added, and
each feature grouped into "what it is / what to do now / how to prevent it". The dataset
authors do not endorse this app.

Live app: [https://cottoncare.streamlit.app/](https://cottoncare.streamlit.app/) · Code: [github.com/thuva1999/Final_Thamilmathy](https://github.com/thuva1999/Final_Thamilmathy)
""")


def main():
    st.set_page_config(page_title="CottonCare", page_icon="🌱", layout="centered",
                       initial_sidebar_state="collapsed")
    use_streamlit_secret()
    inject_css()

    choice = st.segmented_control("Language / Til / Язык", list(LANGUAGES),
                                  default="English", key="language",
                                  label_visibility="collapsed")
    lang = LANGUAGES[choice or "English"]
    t = UI[lang]
    hero(t)

    check_tab, about_tab = st.tabs([f'🔍 {t["page_diagnose"]}', f'ℹ️ {t["page_about"]}'])
    with check_tab:
        diagnose_page(lang, t)
    with about_tab:
        about_page()


main()
