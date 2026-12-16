"""Step 7: CottonCare Streamlit app.

A farmer takes or uploads a photo of one cotton leaf. The classifier (Step 4/5) says
which problem it most likely has, with a confidence band; the advisor (Step 6) gives
source-based advice in English, Uzbek or Russian.

Run from the project folder:  streamlit run app.py
"""
import base64
import hashlib
import html
import io
import os
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))


def drop_old_modules():
    """After a push, Streamlit Cloud can run the new app.py with the old src modules still
    in memory (ImportError). Forget them once when a file changed, so they load again."""
    names = ("knowledge_base", "advisor", "classifier", "weather")
    version = tuple((ROOT / "src" / f"{name}.py").stat().st_mtime_ns for name in names)
    if getattr(sys, "cottoncare_version", None) != version:
        for name in names:
            sys.modules.pop(name, None)
        sys.cottoncare_version = version


drop_old_modules()

from advisor import class_label, get_advice, source_citation  # noqa: E402
from classifier import check_leaf, classify, load_model  # noqa: E402
import weather  # noqa: E402
from scanner import scan_leaf  # noqa: E402

LOGO = ROOT / "assets" / "logo.svg"   # cotton boll logo (header + browser tab)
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
        "camera": "Scan a leaf", "scan_again": "Scan another leaf",
        "scan_hint": "Put one leaf inside the frame", "scan_shot": "Take the photo",
        "scan_flash": "Flash on / off",
        "scan_blocked": "The camera could not start. Allow the camera in your browser, or use "
                        "your phone's own camera:",
        "scan_phone": "Open phone camera",
        "not_cotton_badge": "Check the photo",
        "not_cotton": "This does not look like a cotton leaf",
        "not_cotton_why": "The app only knows cotton leaves, so it gives no diagnosis here. "
                          "**Is it cotton?** Then the photo may be blurred, too dark or too "
                          "far away: take a new close-up of one leaf on the plant.",
        "is_cotton": "It is a cotton leaf – show the result",
        "less_sure": "This photo looks different from the cotton photos the app knows. **The "
                     "result is less reliable.** Try a sharp close-up of one leaf on the plant, in "
                     "daylight, or ask an agronomist.",
        "upload": "Upload a photo",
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
        "page_history": "My checks", "page_weather": "Weather", "page_calendar": "Calendar",
        "history_empty": "No checks yet. Each photo you check appears here.",
        "history_note": "Kept only while this page is open; nothing is saved.",
        "history_clear": "Clear the list",
        "region": "Your region", "kmh": "km/h",
        "now": "Now", "temp": "Temperature", "wind": "Wind", "rain_chance": "Rain chance",
        "spray_title": "Can I spray now?",
        "spray_ok": "Good time to spray (next {h} hours)",
        "spray_wait": "Better wait",
        "reason_wind": "Wind up to {v:.0f} km/h (limit {lim} km/h): the spray drifts away [KB018].",
        "reason_gust": "Gusts up to {v:.0f} km/h (limit {lim} km/h) [KB018].",
        "reason_rain": "Rain chance up to {v:.0f}% ({mm:.1f} mm): rain can wash the product off.",
        "next_window": "Next good time: **{day}, {start:02d}:00–{end:02d}:00**",
        "no_window": "No good 3-hour time in the next 2 days.",
        "forecast": "Next 3 days",
        "col_day": "Day", "col_temp": "Min / max °C",
        "col_chance": "Rain, %", "col_wind": "Wind, km/h",
        "spray_rule": "**App rule** (not from a dataset): spray only if, for the next {h} "
                      "hours, wind ≤ {w} km/h, gusts ≤ {g} km/h and rain chance < {r}%. The "
                      "knowledge base says: avoid spraying in windy conditions [KB018]. "
                      "Always follow the product label.",
        "weather_source": "Weather data: Open-Meteo.com (CC BY 4.0), regional centre.",
        "weather_error": "Weather data could not be loaded. Please try again later.",
        "calendar_intro": "What to do at each stage of the cotton season. Every task comes "
                          "from the treatment knowledge base (row ids in brackets). Months are "
                          "approximate for Uzbekistan: your local agronomist knows the exact "
                          "dates for your area.",
        "this_month": "Now",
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
        "camera": "Bargni skanerlash", "scan_again": "Boshqa bargni skanerlash",
        "scan_hint": "Bitta bargni ramka ichiga joylang", "scan_shot": "Suratga olish",
        "scan_flash": "Chiroqni yoqish / o'chirish",
        "scan_blocked": "Kamera ishga tushmadi. Brauzerda kameraga ruxsat bering yoki "
                        "telefoningiz kamerasidan foydalaning:",
        "scan_phone": "Telefon kamerasini ochish",
        "not_cotton_badge": "Suratni tekshiring",
        "not_cotton": "Bu g'o'za bargiga o'xshamaydi",
        "not_cotton_why": "Ilova faqat g'o'za barglarini biladi, shuning uchun bu yerda tashxis "
                          "qo'ymaydi. **Bu g'o'zami?** Unda surat xira, qorong'i yoki juda "
                          "uzoqdan olingan bo'lishi mumkin: o'simlikdagi bitta bargni yaqindan "
                          "qayta suratga oling.",
        "is_cotton": "Bu g'o'za bargi – natijani ko'rsatish",
        "less_sure": "Bu surat ilova biladigan g'o'za suratlaridan farq qiladi. **Natija kamroq "
                     "ishonchli.** O'simlikdagi bitta bargni kunduzi, yaqindan va aniq suratga "
                     "oling yoki agronomdan so'rang.",
        "upload": "Surat yuklash",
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
        "page_history": "Tekshiruvlarim", "page_weather": "Ob-havo", "page_calendar": "Taqvim",
        "history_empty": "Hali tekshiruv yo'q. Tekshirgan har bir suratingiz shu yerda chiqadi.",
        "history_note": "Faqat sahifa ochiq turgan paytda saqlanadi; hech narsa yozib "
                        "olinmaydi.",
        "history_clear": "Ro'yxatni tozalash",
        "region": "Viloyatingiz", "kmh": "km/soat",
        "now": "Hozir", "temp": "Harorat", "wind": "Shamol", "rain_chance": "Yomg'ir ehtimoli",
        "spray_title": "Hozir purkasam bo'ladimi?",
        "spray_ok": "Purkash uchun qulay vaqt (keyingi {h} soat)",
        "spray_wait": "Kutib turgan ma'qul",
        "reason_wind": "Shamol {v:.0f} km/soatgacha (chegara {lim} km/soat): dori shamolda "
                       "uchib ketadi [KB018].",
        "reason_gust": "Shamol zarbi {v:.0f} km/soatgacha (chegara {lim} km/soat) [KB018].",
        "reason_rain": "Yomg'ir ehtimoli {v:.0f}% gacha ({mm:.1f} mm): yomg'ir dorini yuvib "
                       "ketishi mumkin.",
        "next_window": "Keyingi qulay vaqt: **{day}, {start:02d}:00–{end:02d}:00**",
        "no_window": "Keyingi 2 kunda 3 soatlik qulay vaqt yo'q.",
        "forecast": "Keyingi 3 kun",
        "col_day": "Kun", "col_temp": "Min / maks °C",
        "col_chance": "Yomg'ir, %", "col_wind": "Shamol, km/soat",
        "spray_rule": "**Ilova qoidasi** (ma'lumotlar to'plamidan emas): keyingi {h} soat "
                      "davomida shamol ≤ {w} km/soat, shamol zarbi ≤ {g} km/soat va yomg'ir "
                      "ehtimoli < {r}% bo'lsagina purkang. Bilimlar bazasida: shamolli havoda "
                      "purkamang [KB018]. Har doim dori yorlig'iga amal qiling.",
        "weather_source": "Ob-havo ma'lumotlari: Open-Meteo.com (CC BY 4.0), viloyat markazi.",
        "weather_error": "Ob-havo ma'lumotlarini yuklab bo'lmadi. Keyinroq qayta urinib ko'ring.",
        "calendar_intro": "G'o'za mavsumining har bir bosqichida nima qilish kerak. Har bir "
                          "vazifa bilimlar bazasidan olingan (qavs ichida qator raqami). Oylar "
                          "O'zbekiston uchun taxminiy: aniq muddatlarni mahalliy agronomingiz "
                          "biladi.",
        "this_month": "Hozir",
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
        "camera": "Сканировать лист", "scan_again": "Сканировать другой лист",
        "scan_hint": "Поместите один лист в рамку", "scan_shot": "Сделать фото",
        "scan_flash": "Включить / выключить вспышку",
        "scan_blocked": "Камера не запустилась. Разрешите доступ к камере в браузере или "
                        "используйте камеру телефона:",
        "scan_phone": "Открыть камеру телефона",
        "not_cotton_badge": "Проверьте фото",
        "not_cotton": "Это не похоже на лист хлопчатника",
        "not_cotton_why": "Приложение знает только листья хлопчатника, поэтому здесь не ставит "
                          "диагноз. **Это хлопчатник?** Тогда фото может быть размытым, тёмным "
                          "или снятым издалека: снимите крупным планом один лист на растении.",
        "is_cotton": "Это лист хлопчатника – показать результат",
        "less_sure": "Это фото отличается от фото хлопчатника, которые знает приложение. "
                     "**Результат менее надёжен.** Сделайте чёткий крупный снимок одного листа на "
                     "растении при дневном свете или посоветуйтесь с агрономом.",
        "upload": "Загрузить фото",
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
        "page_history": "Мои проверки", "page_weather": "Погода", "page_calendar": "Календарь",
        "history_empty": "Проверок пока нет. Каждое проверенное фото появится здесь.",
        "history_note": "Хранится, только пока страница открыта; ничего не сохраняется.",
        "history_clear": "Очистить список",
        "region": "Ваша область", "kmh": "км/ч",
        "now": "Сейчас", "temp": "Температура", "wind": "Ветер", "rain_chance": "Вероятность дождя",
        "spray_title": "Можно ли опрыскивать сейчас?",
        "spray_ok": "Подходящее время для опрыскивания (ближайшие {h} ч)",
        "spray_wait": "Лучше подождать",
        "reason_wind": "Ветер до {v:.0f} км/ч (предел {lim} км/ч): раствор сносит ветром [KB018].",
        "reason_gust": "Порывы до {v:.0f} км/ч (предел {lim} км/ч) [KB018].",
        "reason_rain": "Вероятность дождя до {v:.0f}% ({mm:.1f} мм): дождь может смыть препарат.",
        "next_window": "Следующее подходящее время: **{day}, {start:02d}:00–{end:02d}:00**",
        "no_window": "В ближайшие 2 дня нет подходящих 3 часов подряд.",
        "forecast": "Ближайшие 3 дня",
        "col_day": "День", "col_temp": "Мин / макс °C",
        "col_chance": "Дождь, %", "col_wind": "Ветер, км/ч",
        "spray_rule": "**Правило приложения** (не из набора данных): опрыскивайте, только если "
                      "в ближайшие {h} ч ветер ≤ {w} км/ч, порывы ≤ {g} км/ч и вероятность "
                      "дождя < {r}%. В базе знаний: не опрыскивайте в ветреную погоду [KB018]. "
                      "Всегда следуйте этикетке препарата.",
        "weather_source": "Данные о погоде: Open-Meteo.com (CC BY 4.0), областной центр.",
        "weather_error": "Не удалось загрузить погоду. Попробуйте позже.",
        "calendar_intro": "Что делать на каждом этапе сезона хлопчатника. Каждая задача взята "
                          "из базы знаний (номер строки в скобках). Месяцы для Узбекистана "
                          "приблизительные: точные сроки для вашего района знает местный агроном.",
        "this_month": "Сейчас",
    },
}

CALENDAR_FILE = ROOT / "data" / "crop_calendar.csv"

# Crop stages: (icon, name, approximate months in Uzbekistan, months as numbers).
# The months are APPROXIMATE (not from a dataset) - edit them here if your source differs.
STAGES = {
    "before_sowing": ("🧰", {"en": "Before sowing", "uz": "Ekishdan oldin",
                            "ru": "До посева"},
                      {"en": "March – early April", "uz": "Mart – aprel boshi",
                       "ru": "Март – начало апреля"}, [3]),
    "sowing": ("🌱", {"en": "Sowing and the first two weeks", "uz": "Ekish va dastlabki ikki hafta",
                     "ru": "Посев и первые две недели"},
               {"en": "April", "uz": "Aprel", "ru": "Апрель"}, [4]),
    "seedlings": ("🌿", {"en": "Young plants", "uz": "Yosh o'simliklar",
                        "ru": "Молодые растения"},
                  {"en": "May – June", "uz": "May – iyun", "ru": "Май – июнь"}, [5, 6]),
    "flowering": ("🌼", {"en": "Flowering and bolls", "uz": "Gullash va ko'saklar",
                        "ru": "Цветение и коробочки"},
                  {"en": "July – August", "uz": "Iyul – avgust", "ru": "Июль – август"}, [7, 8]),
    "harvest": ("🧺", {"en": "Harvest and after", "uz": "Hosil yig'ish va undan keyin",
                      "ru": "Уборка и после неё"},
                {"en": "September – February", "uz": "Sentyabr – fevral",
                 "ru": "Сентябрь – февраль"}, [9, 10, 11, 12, 1, 2]),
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
.cc-logo { font-size: 2.3rem; background: #fff; border-radius: 14px;
  width: 58px; height: 58px; display: flex; align-items: center; justify-content: center; }
.cc-logo img { width: 48px; height: 48px; }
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

.cc-hist { display: flex; gap: 12px; align-items: center; background: #fff;
  border: 1px solid #e3e8df; border-left: 6px solid var(--c); border-radius: 14px;
  padding: 8px 12px; margin: 8px 0; }
.cc-hist img { width: 64px; height: 64px; object-fit: cover; border-radius: 10px; }
.cc-hist .nm { font-weight: 800; color: #1f2a1f; }
.cc-hist .sub { font-size: .85rem; color: #4a564a; }
.cc-now-row { display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px; margin: 6px 0; }
.cc-now-row > div { background: #fff; border: 1px solid #e3e8df; border-radius: 14px;
  padding: 10px 6px; text-align: center; }
.cc-now-row .ic { font-size: 1.3rem; }
.cc-now-row .v { font-size: 1.3rem; font-weight: 800; color: #1f2a1f; }
.cc-now-row .l { font-size: .78rem; color: #4a564a; line-height: 1.2; }
.cc-spray { border-radius: 16px; padding: 14px 18px; background: #fff;
  border: 1px solid #e3e8df; border-left: 7px solid var(--c); margin: 8px 0; }
.cc-spray .big { font-size: 1.25rem; font-weight: 800; color: #1f2a1f; }
.cc-spray ul { margin: 6px 0 0 1.1rem; padding: 0; font-size: .92rem; }
.cc-stage { background: #fff; border: 1px solid #e3e8df; border-radius: 16px;
  padding: 12px 16px; margin: 10px 0; }
.cc-stage.now { border: 2px solid #2e7d32; box-shadow: 0 3px 12px rgba(46,125,50,.15); }
.cc-stage .hd { display: flex; justify-content: space-between; align-items: center;
  font-weight: 800; font-size: 1.05rem; color: #1b5e20; }
.cc-stage .mo { font-size: .85rem; color: #4a564a; font-weight: 600; }
.cc-stage ul { margin: 6px 0 0 1.1rem; padding: 0; font-size: .93rem; line-height: 1.5; }
.cc-stage .kb { color: #6b776b; font-size: .8rem; }
.cc-now { background: #2e7d32; color: #fff; border-radius: 999px; padding: 1px 9px;
  font-size: .78rem; margin-left: 6px; }
</style>
"""


def inject_css():
    st.html(CSS)


def hero(t):
    # st.html removes inline <svg>, so the logo is embedded as an image (data URI)
    logo = base64.b64encode(LOGO.read_bytes()).decode()
    st.html(f"""<div class="cc-hero"><div class="cc-logo">
      <img src="data:image/svg+xml;base64,{logo}" alt="CottonCare logo"></div><div>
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
    """Load the classifier and both leaf checks once per server (not on every click)."""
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

class ScannedPhoto(io.BytesIO):
    """A scanned photo that behaves like an uploaded file."""
    name = "scan.jpg"


def forget_scan():
    """'Scan another leaf': drop the photo and use a fresh scanner (new key)."""
    st.session_state.pop("scan_photo", None)
    st.session_state["scan_number"] = st.session_state.get("scan_number", 0) + 1


def scanned_photo(t, active):
    """Scanner, or the photo already scanned in this session + 'scan another' button."""
    if "scan_photo" in st.session_state:
        st.button("📷 " + t["scan_again"], type="primary", key="scan_again",
                  on_click=forget_scan)
        return ScannedPhoto(st.session_state["scan_photo"])
    if active:              # not while another tab is open: keep the camera off
        scan_leaf({"hint": t["scan_hint"], "shot": t["scan_shot"], "flash": t["scan_flash"],
                   "blocked": t["scan_blocked"], "phone_camera": t["scan_phone"]},
                  key=f'scanner_{st.session_state.get("scan_number", 0)}')
    return None


def photo_input(t, active=True):
    """Scanner or upload; returns the photo file (or None)."""
    # Upload is the default; the live camera starts only when the user picks it
    # (st.tabs would start the camera at once, even in a hidden tab).
    # The fixed keys matter: without them Streamlit identifies a widget by its label, so
    # changing the language made a new, empty widget and the photo + result disappeared.
    # The radio sends its translated text, so it gets one key per language and starts with
    # the choice made in the previous language (see main).
    options = ["upload", "camera"]
    choice = st.radio(t["photo_source"], options, horizontal=True,
                      index=options.index(st.session_state["source_default"]),
                      format_func=lambda option: t[option],
                      key=f'photo_source_{st.session_state["tab_language"]}',
                      label_visibility="collapsed")
    st.session_state["source_choice"] = choice
    if choice == "camera":
        return scanned_photo(t, active)
    return st.file_uploader(t["upload_label"], type=["jpg", "jpeg", "png"],
                            key="uploaded_photo")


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
        # The AI failed (no key, timeout ...): forget this answer, so the next try asks again
        if advice.method == "fallback" and advice.note:
            cached_advice.clear(tuple(top), band, lang)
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


# ---------- History of checks (this browser session only) ----------

def add_to_history(photo_bytes, image, top, band):
    """Remember one check in st.session_state (never on disk); same photo only once."""
    history = st.session_state.setdefault("history", [])
    photo_id = hashlib.md5(photo_bytes).hexdigest()
    if any(item["id"] == photo_id for item in history):
        return
    thumb = image.convert("RGB").copy()
    thumb.thumbnail((128, 128))
    buffer = io.BytesIO()
    thumb.save(buffer, format="JPEG", quality=80)
    history.insert(0, {"id": photo_id, "time": datetime.now(), "top": top, "band": band,
                       "thumb": buffer.getvalue()})


def history_page(lang, t):
    history = st.session_state.get("history", [])
    st.caption("🔒 " + t["history_note"])
    if not history:
        note("tip", "🕘", t["history_empty"])
        return
    for item in history:
        (best, p_best), (second, _) = item["top"][0], item["top"][1]
        band = item["band"]
        icon, badge_key = BAND_LOOK[band]
        if band == "high":
            name = class_label(best, lang)
        elif band == "medium":
            name = f'{class_label(best, lang)} {t["or"]} {class_label(second, lang)}'
        else:
            name = t["low"]
        img = base64.b64encode(item["thumb"]).decode()
        st.html(f"""<div class="cc-hist cc-{band}"><img src="data:image/jpeg;base64,{img}">
          <div><div class="nm">{html.escape(name)}</div>
          <div class="sub">{icon} {html.escape(t[badge_key])} · {t["confidence"]} {p_best:.0%}
          · {item["time"]:%d.%m %H:%M}</div></div></div>""")
    if st.button(t["history_clear"]):
        st.session_state["history"] = []
        st.rerun()


# ---------- Weather and spray check ----------

@st.cache_data(ttl=1800, show_spinner=False)
def cached_forecast(region):
    """Forecast per region, refreshed every 30 minutes."""
    _, lat, lon = weather.REGIONS[region]
    return weather.get_forecast(lat, lon)


def weather_page(lang, t):
    region = st.selectbox(t["region"], list(weather.REGIONS), key="region",
                          format_func=lambda k: weather.region_name(k, lang))
    try:
        forecast = cached_forecast(region)
    except Exception:
        note("warn", "⚠️", t["weather_error"])
        return
    now = forecast["current"]
    current_hour = datetime.fromisoformat(now["time"]).replace(minute=0)
    chance = next((r["rain_chance"] for r in weather.hourly_rows(forecast)
                   if r["time"] == current_hour), 0)
    boxes = [("🌡️", t["temp"], f'{now["temperature_2m"]:.0f} °C'),
             ("💨", t["wind"], f'{now["wind_speed_10m"]:.0f} {t["kmh"]}'),
             ("🌧️", t["rain_chance"], f"{chance:.0f}%")]
    st.html('<div class="cc-now-row">' + "".join(
        f'<div><div class="ic">{ic}</div><div class="v">{html.escape(v)}</div>'
        f'<div class="l">{html.escape(label)}</div></div>' for ic, label, v in boxes) + "</div>")

    step("💧", t["spray_title"])
    check = weather.spray_check(forecast)
    if check["ok"]:
        look, title, items = "high", "✅ " + t["spray_ok"].format(h=weather.CHECK_HOURS), []
    else:
        look, title = "medium", "⏳ " + t["spray_wait"]
        items = []
        for reason in check["reasons"]:
            if reason[0] == "wind":
                items.append(t["reason_wind"].format(v=reason[1], lim=weather.MAX_WIND))
            elif reason[0] == "gust":
                items.append(t["reason_gust"].format(v=reason[1], lim=weather.MAX_GUST))
            else:
                items.append(t["reason_rain"].format(v=reason[1], mm=reason[2]))
    if check["window"] and not check["ok"]:
        start, end = check["window"]
        window = t["next_window"].format(day=f"{start:%d.%m}", start=start.hour, end=end)
    elif not check["window"]:
        window = t["no_window"]
    else:
        window = ""
    window_html = html.escape(window).replace("**", "")
    lis = "".join(f"<li>{html.escape(x)}</li>" for x in items)
    st.html(f"""<div class="cc-spray cc-{look}"><div class="big">{html.escape(title)}</div>
      {f"<ul>{lis}</ul>" if lis else ""}
      {f'<div style="margin-top:6px">{window_html}</div>' if window_html else ""}</div>""")
    note("tip", "ℹ️", t["spray_rule"].format(h=weather.CHECK_HOURS, w=weather.MAX_WIND,
                                             g=weather.MAX_GUST, r=weather.MAX_RAIN_CHANCE))

    step("📅", t["forecast"])
    d = forecast["daily"]
    table = pd.DataFrame({
        t["col_day"]: [datetime.fromisoformat(x).strftime("%d.%m") for x in d["time"]],
        t["col_temp"]: [f"{lo:.0f} / {hi:.0f}" for lo, hi in
                        zip(d["temperature_2m_min"], d["temperature_2m_max"])],
        t["col_chance"]: d["precipitation_probability_max"],
        t["col_wind"]: [round(x) for x in d["wind_speed_10m_max"]],
    })
    st.dataframe(table, hide_index=True, width="stretch")
    st.caption(t["weather_source"])


# ---------- Crop calendar ----------

@st.cache_data
def load_calendar():
    return pd.read_csv(CALENDAR_FILE, encoding="utf-8")


def calendar_page(lang, t):
    note("tip", "🗓️", t["calendar_intro"])
    tasks = load_calendar()
    month = datetime.now().month
    for key, (icon, names, months, month_numbers) in STAGES.items():
        is_now = month in month_numbers
        lis = "".join(
            f'<li>{html.escape(r[f"task_{lang}"])} <span class="kb">[{r.kb_rows}]</span></li>'
            for _, r in tasks[tasks["stage"] == key].iterrows())
        badge = f'<span class="cc-now">{html.escape(t["this_month"])}</span>' if is_now else ""
        st.html(f"""<div class="cc-stage{' now' if is_now else ''}">
          <div class="hd"><span>{icon} {html.escape(names[lang])}{badge}</span>
          <span class="mo">{html.escape(months[lang])}</span></div><ul>{lis}</ul></div>""")
    st.caption(source_citation())


def confirm_cotton(photo_id):
    st.session_state["confirmed_cotton"].add(photo_id)


def not_cotton_card(image, photo_id, t):
    """The photo does not look like a cotton leaf: no diagnosis and no advice, unless
    the user confirms that it is a cotton leaf."""
    step(2, t["step_result"])
    col_photo, col_text = st.columns([2, 3], vertical_alignment="center")
    with col_photo:
        st.image(image, width="stretch")
    with col_text:
        st.html(f"""<div class="cc-card cc-low">
          <span class="cc-badge">🍃 {html.escape(t["not_cotton_badge"])}</span>
          <div class="cc-name">{html.escape(t["not_cotton"])}</div></div>""")
    note("warn", "📷", t["not_cotton_why"])
    st.button(t["is_cotton"], key="is_cotton", on_click=confirm_cotton, args=(photo_id,))


def diagnose_page(lang, t, show_advice=True):
    """show_advice=False: tab not open -> keep the photo, but do not wait for the AI."""
    step(1, t["step_photo"])
    note("tip", "📸", t["tip"])
    photo_file = photo_input(t, active=show_advice)
    allow_save = st.checkbox(t["save"], key="allow_save")
    st.caption("🔒 " + t["privacy"])
    if photo_file is None:
        return

    image = Image.open(photo_file)
    model, info = get_model()
    photo_id = hashlib.md5(photo_file.getvalue()).hexdigest()
    leaf = check_leaf(image, model, info)   # "cotton", "unfamiliar" or "other"
    if leaf == "other" and photo_id not in st.session_state.setdefault("confirmed_cotton", set()):
        if show_advice:
            not_cotton_card(image, photo_id, t)
        return
    top, band = classify(image, model, info)
    if leaf != "cotton" and band == "high":
        band = "medium"   # unlike the training photos: never say "Sure"
    add_to_history(photo_file.getvalue(), image, top, band)
    if not show_advice:
        return

    step(2, t["step_result"])
    col_photo, col_result = st.columns([2, 3], vertical_alignment="center")
    with col_photo:
        st.image(image, width="stretch")
    with col_result:
        result_card(top, band, lang, t)
    if leaf != "cotton":
        note("warn", "⚠️", t["less_sure"])

    advice_section(top, band, lang, t)
    note("warn", "⚠️", t["disclaimer"])

    # Save each photo once (the page also re-runs on every language or tab change)
    saved_ids = st.session_state.setdefault("saved_ids", set())
    if allow_save and photo_id not in saved_ids:
        save_photo(photo_file, top)
        saved_ids.add(photo_id)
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
2. **Cotton leaf check.** A second small model decides "cotton or another plant". If it is
   another plant, the app gives no diagnosis (you can still ask for the result). If it is
   cotton but unlike the training photos, the app never says "Sure" and shows a warning.
3. **Confidence rule.** If the best class has at least {info["thresholds"]["high"]:.0%}
   probability, the app gives a diagnosis. Between {info["thresholds"]["low"]:.0%} and
   {info["thresholds"]["high"]:.0%} it says "possibly A or B" and how to tell them apart.
   Below {info["thresholds"]["low"]:.0%} it asks for a clearer photo.
4. **Advice (retrieval + language model).** The rows for the predicted problem are taken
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
- Leaves of other plants (231 PlantDoc test photos): **86%** are refused (27 of 29 apple
  leaves), and about 1% get a "Sure" result (without the check: about 61%).
- Cotton leaves wrongly refused: about 1% of the SAR-CLD-2024 test photos and 14% of the
  East West University photos.

### Limits
- The cotton leaf check can be wrong in both directions: some other leaves pass, and some
  real cotton leaves are refused.
- When the app warns that a photo looks different, the problem it names is often wrong.
- Only the 7 classes above are known. Other diseases (for example Fusarium or
  Verticillium wilt) will be given a wrong class, sometimes with high confidence.
- Uzbek and Russian texts were machine-assisted and still need a check by a native speaker.
- This is a student project (CSAI-3210, Webster University in Tashkent), not an
  official agricultural service.

### Privacy
Photos are processed in memory and are **not saved** unless you tick
"allow saving my photo to improve the model". In the online version, saved photos
are kept only on the server's temporary disk and are deleted when the app restarts.
The "My checks" list (small preview + result) lives only in your open browser tab
and disappears when you close or reload the page.

### Weather and calendar
- **Weather:** forecast from [Open-Meteo.com](https://open-meteo.com/) (CC BY 4.0) for the
  regional centre. The "can I spray now?" check is a simple app rule (next
  {weather.CHECK_HOURS} hours: wind ≤ {weather.MAX_WIND} km/h, gusts ≤ {weather.MAX_GUST} km/h,
  rain chance < {weather.MAX_RAIN_CHANCE}%), based on the knowledge-base advice to avoid
  spraying in windy conditions (KB018). It does not replace the product label.
- **Calendar:** every task comes from a knowledge-base row (row ids shown). The months per
  crop stage are approximate for Uzbekistan and are not from a dataset.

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
4. *PlantDoc: A Dataset for Visual Plant Disease Detection.* Singh et al., IIT Gandhinagar,
   CoDS-COMAD 2020. DOI [10.1145/3371158.3371196](https://doi.org/10.1145/3371158.3371196).
   Leaves of other plants, used to set and test the cotton leaf check.

### Licence
All four datasets are published under
[Creative Commons Attribution 4.0 (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/).
**Changes made:** the image datasets were only used to train and test the model (no images
are shown or shared by this app). The treatment table is shown in a cleaned form: empty
rows removed, typos in the feature names fixed, row ids (KB001–KB071) added, and
each feature grouped into "what it is / what to do now / how to prevent it". The dataset
authors do not endorse this app.

Live app: [https://cottoncare.streamlit.app/](https://cottoncare.streamlit.app/) · Code: [github.com/thuva1999/Final_Thamilmathy](https://github.com/thuva1999/Final_Thamilmathy)
""")


def main():
    st.set_page_config(page_title="CottonCare", page_icon=str(LOGO), layout="centered",
                       initial_sidebar_state="collapsed")
    use_streamlit_secret()
    inject_css()

    choice = st.segmented_control("Language / Til / Язык", list(LANGUAGES),
                                  default="English", key="language", required=True,
                                  label_visibility="collapsed")
    lang = LANGUAGES[choice or "English"]
    t = UI[lang]
    hero(t)

    labels = [f'🔍 {t["page_diagnose"]}', f'🕘 {t["page_history"]}',
              f'🌤️ {t["page_weather"]}', f'🗓️ {t["page_calendar"]}', f'ℹ️ {t["page_about"]}']
    # Lazy tabs: only the open tab is built, so switching language or tab is quick.
    # The key includes the language (labels change), and the open tab is remembered.
    # The default may only change together with the language: a default that changes on
    # every tap resets the tabs, and the user cannot go back to the first tab.
    if st.session_state.get("tab_language") != lang:
        st.session_state["tab_language"] = lang
        st.session_state["tab_default"] = st.session_state.get("tab_index", 0)
        st.session_state["source_default"] = st.session_state.get("source_choice", "upload")
    tabs = st.tabs(labels, key=f"tabs_{lang}", on_change="rerun",
                   default=labels[st.session_state["tab_default"]])
    index = next((i for i, tab in enumerate(tabs) if tab.open), 0)
    st.session_state["tab_index"] = index
    pages = {1: lambda: history_page(lang, t), 2: lambda: weather_page(lang, t),
             3: lambda: calendar_page(lang, t), 4: about_page}
    if index in pages:
        with tabs[index]:
            pages[index]()
    # The leaf tab is always built (last), so the uploaded photo is kept when the
    # user looks at another tab; the slow AI advice is only made when it is open.
    with tabs[0]:
        diagnose_page(lang, t, show_advice=(index == 0))


main()
