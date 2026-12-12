"""Weather + "can I spray now?" check for the app (Open-Meteo, free, no API key).

Weather data: Open-Meteo.com, licence CC BY 4.0 (attribution shown in the app).
The spray rule is a simple APP RULE, not from a dataset. The knowledge base only says
"avoid spraying in windy conditions" [KB018]; the limits below make that concrete.

Run from the project folder:  python src/weather.py   (prints the check for Tashkent)
"""
import json
import urllib.parse
import urllib.request
from datetime import datetime

API = "https://api.open-meteo.com/v1/forecast"
TIMEZONE = "Asia/Tashkent"

# Spray rule (app rule; shown to the user)
MAX_WIND = 15        # km/h, mean wind at 10 m
MAX_GUST = 25        # km/h
MAX_RAIN_CHANCE = 50  # %
MAX_RAIN_MM = 0.5    # mm in the check period
CHECK_HOURS = 6      # look at the next 6 hours
WINDOW_HOURS = 3     # a "good window" = 3 hours in a row that pass the rule
DAY_START, DAY_END = 6, 20   # only daylight hours are suggested

# Region centre (regional capital): name in en / uz / ru, latitude, longitude
REGIONS = {
    "tashkent": (("Tashkent", "Toshkent", "Ташкент"), 41.31, 69.28),
    "andijan": (("Andijan", "Andijon", "Андижан"), 40.78, 72.34),
    "fergana": (("Fergana", "Farg'ona", "Фергана"), 40.39, 71.79),
    "namangan": (("Namangan", "Namangan", "Наманган"), 41.00, 71.67),
    "samarkand": (("Samarkand", "Samarqand", "Самарканд"), 39.65, 66.96),
    "bukhara": (("Bukhara", "Buxoro", "Бухара"), 39.77, 64.42),
    "navoi": (("Navoi", "Navoiy", "Навои"), 40.10, 65.38),
    "kashkadarya": (("Kashkadarya (Qarshi)", "Qashqadaryo (Qarshi)", "Кашкадарья (Карши)"),
                    38.86, 65.80),
    "surkhandarya": (("Surkhandarya (Termez)", "Surxondaryo (Termiz)",
                      "Сурхандарья (Термез)"), 37.22, 67.28),
    "jizzakh": (("Jizzakh", "Jizzax", "Джизак"), 40.12, 67.84),
    "syrdarya": (("Syrdarya (Gulistan)", "Sirdaryo (Guliston)", "Сырдарья (Гулистан)"),
                 40.49, 68.78),
    "khorezm": (("Khorezm (Urgench)", "Xorazm (Urganch)", "Хорезм (Ургенч)"), 41.55, 60.63),
    "karakalpakstan": (("Karakalpakstan (Nukus)", "Qoraqalpog'iston (Nukus)",
                        "Каракалпакстан (Нукус)"), 42.46, 59.61),
}
LANG_INDEX = {"en": 0, "uz": 1, "ru": 2}


def region_name(key, language):
    return REGIONS[key][0][LANG_INDEX[language]]


def get_forecast(lat, lon, timeout=6):
    """Hourly + daily forecast for 3 days from Open-Meteo (raises on network errors)."""
    params = {
        "latitude": lat, "longitude": lon, "timezone": TIMEZONE, "forecast_days": 3,
        "wind_speed_unit": "kmh",
        "current": "temperature_2m,wind_speed_10m,precipitation",
        "hourly": "temperature_2m,precipitation_probability,precipitation,"
                  "wind_speed_10m,wind_gusts_10m",
        "daily": "temperature_2m_min,temperature_2m_max,precipitation_sum,"
                 "precipitation_probability_max,wind_speed_10m_max",
    }
    url = f"{API}?{urllib.parse.urlencode(params)}"
    with urllib.request.urlopen(url, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def hourly_rows(forecast):
    """Hourly forecast as a list of dicts with a datetime 'time'."""
    h = forecast["hourly"]
    rows = []
    for i, t in enumerate(h["time"]):
        rows.append({"time": datetime.fromisoformat(t),
                     "temp": h["temperature_2m"][i],
                     "rain_chance": h["precipitation_probability"][i] or 0,
                     "rain_mm": h["precipitation"][i] or 0,
                     "wind": h["wind_speed_10m"][i] or 0,
                     "gust": h["wind_gusts_10m"][i] or 0})
    return rows


def check_hours(rows):
    """Apply the spray rule to some hours. Returns a list of reasons (empty = OK)."""
    reasons = []
    wind = max(r["wind"] for r in rows)
    gust = max(r["gust"] for r in rows)
    chance = max(r["rain_chance"] for r in rows)
    rain_mm = sum(r["rain_mm"] for r in rows)
    if wind > MAX_WIND:
        reasons.append(("wind", wind))
    if gust > MAX_GUST:
        reasons.append(("gust", gust))
    if chance >= MAX_RAIN_CHANCE or rain_mm >= MAX_RAIN_MM:
        reasons.append(("rain", chance, rain_mm))
    return reasons


def spray_check(forecast, now=None):
    """Spray check for the next CHECK_HOURS hours + the next good daylight window."""
    rows = hourly_rows(forecast)
    now = now or datetime.fromisoformat(forecast["current"]["time"])
    start = now.replace(minute=0, second=0, microsecond=0)
    future = [r for r in rows if r["time"] >= start]
    reasons = check_hours(future[:CHECK_HOURS])

    window = None
    for i in range(len(future) - CHECK_HOURS):
        block = future[i:i + WINDOW_HOURS]
        daylight = all(DAY_START <= r["time"].hour < DAY_END for r in block)
        # the window itself and the hours after it must pass (rain soon after spraying)
        if daylight and not check_hours(future[i:i + CHECK_HOURS]):
            window = (block[0]["time"], block[-1]["time"].hour + 1)
            break
    return {"ok": not reasons, "reasons": reasons, "window": window}


def main():
    import sys
    sys.stdout.reconfigure(encoding="utf-8")
    (_, lat, lon) = REGIONS["tashkent"]
    forecast = get_forecast(lat, lon)
    print("current:", forecast["current"])
    print(spray_check(forecast))


if __name__ == "__main__":
    main()
