"""
generate_data.py
Generates a synthetic historical weather dataset for 10 famous Malaysian tourist spots.
Run once: python generate_data.py
"""

import numpy as np
import pandas as pd
import os

# Ensure paths are relative to this script's directory
os.chdir(os.path.dirname(os.path.abspath(__file__)))

SPOTS = {
    "Petronas Twin Towers (Kuala Lumpur)": {
        "lat": 3.158,  "lon": 101.711,
        "base_temp": 28, "rain_months": [3, 4, 5, 10, 11],
    },
    "Langkawi Island": {
        "lat": 6.35,   "lon": 99.80,
        "base_temp": 29, "rain_months": [5, 6, 7, 8, 9, 10],
    },
    "Penang Hill": {
        "lat": 5.42,   "lon": 100.27,
        "base_temp": 25, "rain_months": [4, 5, 9, 10, 11],
    },
    "Mount Kinabalu (Sabah)": {
        "lat": 6.07,   "lon": 116.56,
        "base_temp": 15, "rain_months": [1, 2, 11, 12],
    },
    "Mulu Caves (Sarawak)": {
        "lat": 4.04,   "lon": 114.81,
        "base_temp": 27, "rain_months": [1, 2, 3, 11, 12],
    },
    "Perhentian Islands (Terengganu)": {
        "lat": 5.90,   "lon": 102.76,
        "base_temp": 30, "rain_months": [11, 12, 1, 2, 3],
    },
    "Cameron Highlands": {
        "lat": 4.47,   "lon": 101.38,
        "base_temp": 18, "rain_months": [3, 4, 8, 9, 10],
    },
    "Taman Negara (Pahang)": {
        "lat": 4.38,   "lon": 102.44,
        "base_temp": 27, "rain_months": [3, 4, 5, 10, 11, 12],
    },
    "Redang Island (Terengganu)": {
        "lat": 5.78,   "lon": 103.01,
        "base_temp": 30, "rain_months": [11, 12, 1, 2, 3],
    },
    "Batu Caves (Kuala Lumpur)": {
        "lat": 3.24,   "lon": 101.68,
        "base_temp": 29, "rain_months": [3, 4, 5, 10, 11],
    },
}

CONDITION_MAP = {
    "Sunny": 0,
    "Partly Cloudy": 1,
    "Cloudy": 2,
    "Light Rain": 3,
    "Heavy Rain": 4,
    "Thunderstorm": 5,
}

np.random.seed(42)
records = []

dates = pd.date_range("2018-01-01", "2024-12-31", freq="D")

for spot, meta in SPOTS.items():
    for date in dates:
        month = date.month
        is_rain_month = month in meta["rain_months"]

        # Temperature
        seasonal_offset = -2 if is_rain_month else 2
        temp = meta["base_temp"] + seasonal_offset + np.random.normal(0, 1.5)
        temp = round(temp, 1)

        # Humidity
        humidity = np.random.randint(70, 95) if is_rain_month else np.random.randint(45, 72)

        # Wind speed km/h
        wind = round(np.random.uniform(5, 25) if not is_rain_month else np.random.uniform(10, 40), 1)

        # Rainfall mm — zero-inflated:
        # rainy month  → 55 % chance of rain, exponential when it rains
        # dry month    → 10 % chance of rain, light shower only
        if is_rain_month:
            rains_today = np.random.random() < 0.55
            rainfall = round(np.random.exponential(scale=10), 1) if rains_today else 0.0
        else:
            rains_today = np.random.random() < 0.10
            rainfall = round(np.random.uniform(0.5, 5), 1) if rains_today else 0.0

        # Cloud cover %
        if is_rain_month:
            cloud_cover = np.random.randint(50, 100)
        else:
            cloud_cover = np.random.randint(5, 65)   # wider → more sunny & partly-cloudy

        # Condition label — rainfall takes priority, cloud cover breaks ties
        if rainfall > 20:
            condition = "Thunderstorm"
        elif rainfall > 10:
            condition = "Heavy Rain"
        elif rainfall > 1:
            condition = "Light Rain"
        elif cloud_cover > 70:
            condition = "Cloudy"
        elif cloud_cover > 35:
            condition = "Partly Cloudy"
        else:
            condition = "Sunny"

        records.append({
            "date": date.strftime("%Y-%m-%d"),
            "spot": spot,
            "month": month,
            "day_of_year": date.day_of_year,
            "temperature_c": temp,
            "humidity_pct": humidity,
            "wind_speed_kmh": wind,
            "rainfall_mm": rainfall,
            "cloud_cover_pct": cloud_cover,
            "condition": condition,
            "condition_code": CONDITION_MAP[condition],
        })

df = pd.DataFrame(records)
os.makedirs("data", exist_ok=True)
df.to_csv("data/malaysia_weather.csv", index=False)
print(f"Dataset saved: {len(df):,} rows × {df.shape[1]} cols")
print(df["condition"].value_counts())
