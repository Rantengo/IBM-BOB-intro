"""
app.py  –  AI Weather Forecast for Famous Malaysian Tourist Spots
Run: streamlit run app.py
"""

import os
import datetime
import numpy as np
import pandas as pd
import streamlit as st
import joblib
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Malaysia Tourist Spot Weather AI",
    page_icon="🌦️",
    layout="wide",
)

# ── Constants ─────────────────────────────────────────────────────────────────
MODEL_DIR = os.path.join(os.path.dirname(__file__), "models")
DATA_PATH = os.path.join(os.path.dirname(__file__), "data", "malaysia_weather.csv")

SPOTS = [
    "Petronas Twin Towers (Kuala Lumpur)",
    "Langkawi Island",
    "Penang Hill",
    "Mount Kinabalu (Sabah)",
    "Mulu Caves (Sarawak)",
    "Perhentian Islands (Terengganu)",
    "Cameron Highlands",
    "Taman Negara (Pahang)",
    "Redang Island (Terengganu)",
    "Batu Caves (Kuala Lumpur)",
]

SPOT_INFO = {
    "Petronas Twin Towers (Kuala Lumpur)": {
        "desc": "Iconic 88-storey twin skyscrapers in the heart of KL, the tallest twin towers in the world.",
        "best_months": [5, 6, 7, 8],
        "emoji": "🏙️",
    },
    "Langkawi Island": {
        "desc": "UNESCO Geopark archipelago of 99 islands famed for white sand beaches and duty-free shopping.",
        "best_months": [12, 1, 2, 3, 4],
        "emoji": "🏝️",
    },
    "Penang Hill": {
        "desc": "A cool hilltop retreat 830 m above Georgetown, offering panoramic views of the Penang Strait.",
        "best_months": [12, 1, 2, 6, 7],
        "emoji": "⛰️",
    },
    "Mount Kinabalu (Sabah)": {
        "desc": "Southeast Asia's highest peak at 4,095 m — a UNESCO World Heritage Site in Borneo.",
        "best_months": [3, 4, 5, 6, 7],
        "emoji": "🗻",
    },
    "Mulu Caves (Sarawak)": {
        "desc": "Gunung Mulu National Park hosts the world's largest cave passage and massive bat exodus at dusk.",
        "best_months": [4, 5, 6, 7, 8],
        "emoji": "🦇",
    },
    "Perhentian Islands (Terengganu)": {
        "desc": "Crystal-clear waters and vibrant coral reefs — a paradise for divers and snorkellers.",
        "best_months": [4, 5, 6, 7, 8, 9, 10],
        "emoji": "🤿",
    },
    "Cameron Highlands": {
        "desc": "Malaysia's most popular hill resort, famous for tea plantations, strawberry farms and cool air.",
        "best_months": [1, 2, 6, 7],
        "emoji": "🍵",
    },
    "Taman Negara (Pahang)": {
        "desc": "One of the world's oldest tropical rainforests (~130 million years) spanning three Malaysian states.",
        "best_months": [2, 3, 6, 7, 8],
        "emoji": "🌴",
    },
    "Redang Island (Terengganu)": {
        "desc": "Award-winning marine park with pristine coral gardens and sea turtle nesting beaches.",
        "best_months": [4, 5, 6, 7, 8, 9],
        "emoji": "🐢",
    },
    "Batu Caves (Kuala Lumpur)": {
        "desc": "A limestone hill complex housing a series of caves and Hindu temples, topped by a golden statue.",
        "best_months": [5, 6, 7, 8],
        "emoji": "🕌",
    },
}

CONDITION_ICONS = {
    "Sunny":        "☀️",
    "Partly Cloudy":"⛅",
    "Cloudy":       "☁️",
    "Light Rain":   "🌦️",
    "Heavy Rain":   "🌧️",
    "Thunderstorm": "⛈️",
}

CONDITION_COLORS = {
    "Sunny":        "#f5a623",
    "Partly Cloudy":"#7ec8e3",
    "Cloudy":       "#9b9b9b",
    "Light Rain":   "#4a90d9",
    "Heavy Rain":   "#2456ae",
    "Thunderstorm": "#6b2fa0",
}

TRAVEL_TIPS = {
    "Sunny":        ("Great day to visit! 🌞", "Wear sunscreen and stay hydrated."),
    "Partly Cloudy":("Pleasant weather ahead.", "Light jacket recommended for evenings."),
    "Cloudy":       ("Comfortable for outdoor activities.", "Carry an umbrella just in case."),
    "Light Rain":   ("Bring a rain jacket.", "Indoor attractions & cafés are a good fallback."),
    "Heavy Rain":   ("Outdoor activities may be disrupted.", "Consider indoor attractions or reschedule."),
    "Thunderstorm": ("Avoid outdoor activities ⚠️", "Stay indoors — flash floods possible in lowlands."),
}


# ── Helpers ──────────────────────────────────────────────────────────────────
def safe_name(spot: str) -> str:
    return spot.replace("/", "-").replace(" ", "_").replace("(", "").replace(")", "")


@st.cache_resource(show_spinner=False)
def load_models():
    le = joblib.load(os.path.join(MODEL_DIR, "label_encoder.pkl"))
    models = {}
    for spot in SPOTS:
        sn = safe_name(spot)
        clf = joblib.load(os.path.join(MODEL_DIR, f"{sn}_clf.pkl"))
        reg = joblib.load(os.path.join(MODEL_DIR, f"{sn}_reg.pkl"))
        models[spot] = (clf, reg)
    return le, models


@st.cache_data(show_spinner=False)
def load_history():
    return pd.read_csv(DATA_PATH, parse_dates=["date"])


def sin_cos(value, period):
    return np.sin(2 * np.pi * value / period), np.cos(2 * np.pi * value / period)


FEATURE_COLS = [
    "month_sin", "month_cos", "doy_sin", "doy_cos",
    "humidity_pct", "wind_speed_kmh", "cloud_cover_pct", "rainfall_mm",
]

def make_feature(month: int, doy: int, humidity: float, wind: float,
                 cloud: float, rainfall: float) -> pd.DataFrame:
    ms, mc = sin_cos(month, 12)
    ds, dc = sin_cos(doy, 365)
    return pd.DataFrame(
        [[ms, mc, ds, dc, humidity, wind, cloud, rainfall]],
        columns=FEATURE_COLS,
    )


def predict_day(spot: str, date: datetime.date, le, models):
    clf, reg = models[spot]
    month = date.month
    doy   = date.timetuple().tm_yday

    # Seed feature with historical monthly averages for the spot
    hist = load_history()
    h = hist[(hist["spot"] == spot) & (hist["date"].dt.month == month)]
    hum  = h["humidity_pct"].mean()
    wind = h["wind_speed_kmh"].mean()
    cloud= h["cloud_cover_pct"].mean()
    rain = h["rainfall_mm"].mean()

    X = make_feature(month, doy, hum, wind, cloud, rain)

    # Regress weather params
    reg_pred = reg.predict(X)[0]  # [temp, hum, rain, wind]
    temp_pred  = reg_pred[0]
    hum_pred   = reg_pred[1]
    rain_pred  = reg_pred[2]
    wind_pred  = reg_pred[3]

    # Build final feature with predicted weather params for classification
    X2 = make_feature(month, doy, hum_pred, wind_pred, cloud, rain_pred)
    proba  = clf.predict_proba(X2)[0]
    cond   = le.classes_[np.argmax(proba)]
    conf   = float(np.max(proba))

    return {
        "condition":     cond,
        "confidence":    conf,
        "temperature_c": round(temp_pred, 1),
        "humidity_pct":  round(hum_pred, 1),
        "rainfall_mm":   round(max(rain_pred, 0), 1),
        "wind_speed_kmh":round(max(wind_pred, 0), 1),
        "proba":         dict(zip(le.classes_, proba)),
    }


def predict_week(spot: str, start_date: datetime.date, le, models):
    return [predict_day(spot, start_date + datetime.timedelta(days=i), le, models)
            for i in range(7)]


# ── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.image(
        "https://upload.wikimedia.org/wikipedia/commons/thumb/6/66/Flag_of_Malaysia.svg/320px-Flag_of_Malaysia.svg.png",
        use_container_width=True,
    )
    st.title("🌦️ Malaysia Weather AI")
    st.caption("AI-powered forecasts for top tourist destinations")

    selected_spot = st.selectbox(
        "🗺️ Choose a Tourist Spot",
        SPOTS,
        format_func=lambda s: f"{SPOT_INFO[s]['emoji']} {s}",
    )
    forecast_date = st.date_input(
        "📅 Forecast Start Date",
        value=datetime.date.today(),
        min_value=datetime.date(2025, 1, 1),
        max_value=datetime.date(2030, 12, 31),
    )
    view_mode = st.radio("View", ["Single Day", "7-Day Outlook"], horizontal=True)

    st.markdown("---")
    st.markdown("**About**")
    st.caption(
        "Models trained on synthetic climatological data "
        "representative of each location's rainy/dry seasons."
    )

# ── Auto-train if models are missing (e.g. first run on Streamlit Cloud) ─────
models_ready = os.path.exists(os.path.join(MODEL_DIR, "label_encoder.pkl"))

if not models_ready:
    with st.spinner("🤖 First-time setup: generating data and training AI models (~60s)…"):
        import subprocess, sys
        base = os.path.dirname(__file__)
        subprocess.run([sys.executable, os.path.join(base, "generate_data.py")], check=True)
        subprocess.run([sys.executable, os.path.join(base, "train_model.py")],   check=True)
    st.rerun()

le, models = load_models()

# ── Main header ───────────────────────────────────────────────────────────────
info = SPOT_INFO[selected_spot]
st.markdown(
    f"<h1 style='margin-bottom:0'>{info['emoji']} {selected_spot}</h1>",
    unsafe_allow_html=True,
)
st.caption(info["desc"])

best_month_names = [datetime.date(2000, m, 1).strftime("%b") for m in info["best_months"]]
st.info(f"🗓️ **Best months to visit:** {', '.join(best_month_names)}", icon="💡")

st.markdown("---")

# ── Single-day view ───────────────────────────────────────────────────────────
if view_mode == "Single Day":
    result = predict_day(selected_spot, forecast_date, le, models)
    cond   = result["condition"]
    icon   = CONDITION_ICONS[cond]
    color  = CONDITION_COLORS[cond]
    tip    = TRAVEL_TIPS[cond]

    col1, col2, col3 = st.columns([1.2, 1.5, 1.3])

    with col1:
        st.markdown(
            f"<div style='text-align:center; padding:20px; background:{color}22; "
            f"border-radius:16px; border:2px solid {color}'>"
            f"<div style='font-size:72px'>{icon}</div>"
            f"<div style='font-size:22px; font-weight:700; color:{color}'>{cond}</div>"
            f"<div style='font-size:13px; color:#888'>AI Confidence: "
            f"{result['confidence']*100:.0f}%</div>"
            f"</div>",
            unsafe_allow_html=True,
        )

    with col2:
        st.markdown(f"#### 🌡️ Weather Details — {forecast_date.strftime('%d %b %Y')}")
        st.metric("Temperature",   f"{result['temperature_c']} °C")
        st.metric("Humidity",      f"{result['humidity_pct']} %")
        st.metric("Rainfall",      f"{result['rainfall_mm']} mm")
        st.metric("Wind Speed",    f"{result['wind_speed_kmh']} km/h")

    with col3:
        st.markdown("#### ✈️ Travel Advice")
        st.success(tip[0])
        st.warning(tip[1])

        # Probability bar
        st.markdown("#### 📊 Condition Probabilities")
        proba_df = (
            pd.Series(result["proba"])
            .sort_values(ascending=False)
            .reset_index()
        )
        proba_df.columns = ["Condition", "Probability"]
        proba_df["Probability"] = (proba_df["Probability"] * 100).round(1)
        st.dataframe(
            proba_df.style.bar(subset=["Probability"], color="#3b82d4"),
            hide_index=True,
            use_container_width=True,
        )

# ── 7-Day view ────────────────────────────────────────────────────────────────
else:
    week = predict_week(selected_spot, forecast_date, le, models)
    dates = [forecast_date + datetime.timedelta(days=i) for i in range(7)]

    # --- summary row ---
    st.markdown("#### 📅 7-Day Weather Outlook")
    cols = st.columns(7)
    for i, (day, res) in enumerate(zip(dates, week)):
        cond  = res["condition"]
        icon  = CONDITION_ICONS[cond]
        color = CONDITION_COLORS[cond]
        with cols[i]:
            st.markdown(
                f"<div style='text-align:center; padding:10px; background:{color}22; "
                f"border-radius:12px; border:1.5px solid {color}; min-height:120px'>"
                f"<div style='font-size:11px; color:#666'>{day.strftime('%a')}</div>"
                f"<div style='font-size:12px; font-weight:600'>{day.strftime('%d %b')}</div>"
                f"<div style='font-size:36px'>{icon}</div>"
                f"<div style='font-size:11px; color:{color}; font-weight:600'>"
                f"{cond}</div>"
                f"<div style='font-size:12px; margin-top:4px'>"
                f"🌡️ {res['temperature_c']}°C</div>"
                f"<div style='font-size:11px; color:#666'>💧{res['rainfall_mm']} mm</div>"
                f"</div>",
                unsafe_allow_html=True,
            )

    st.markdown("---")

    # --- temperature & rainfall chart ---
    temps  = [r["temperature_c"] for r in week]
    rains  = [r["rainfall_mm"]   for r in week]
    humids = [r["humidity_pct"]  for r in week]
    labels = [d.strftime("%a\n%d %b") for d in dates]

    fig, axes = plt.subplots(1, 3, figsize=(15, 3.5))
    fig.patch.set_facecolor("#f7f8fa")

    # Temperature
    axes[0].plot(labels, temps, marker="o", color="#e05c2a", linewidth=2.5)
    axes[0].fill_between(range(7), temps, alpha=0.15, color="#e05c2a")
    axes[0].set_title("Temperature (°C)", fontsize=12, fontweight="bold")
    axes[0].set_xticks(range(7)); axes[0].set_xticklabels(labels, fontsize=8)
    axes[0].set_facecolor("#f7f8fa")
    for i, v in enumerate(temps):
        axes[0].annotate(f"{v}°", (i, v), textcoords="offset points",
                         xytext=(0, 6), ha="center", fontsize=8)

    # Rainfall
    bar_colors = [CONDITION_COLORS[r["condition"]] for r in week]
    axes[1].bar(labels, rains, color=bar_colors, edgecolor="white", linewidth=0.8)
    axes[1].set_title("Rainfall (mm)", fontsize=12, fontweight="bold")
    axes[1].set_xticks(range(7)); axes[1].set_xticklabels(labels, fontsize=8)
    axes[1].set_facecolor("#f7f8fa")
    for i, v in enumerate(rains):
        if v > 0:
            axes[1].annotate(f"{v}", (i, v), textcoords="offset points",
                             xytext=(0, 3), ha="center", fontsize=8)

    # Humidity
    axes[2].plot(labels, humids, marker="s", color="#3b82d4", linewidth=2.5)
    axes[2].fill_between(range(7), humids, alpha=0.15, color="#3b82d4")
    axes[2].set_title("Humidity (%)", fontsize=12, fontweight="bold")
    axes[2].set_xticks(range(7)); axes[2].set_xticklabels(labels, fontsize=8)
    axes[2].set_facecolor("#f7f8fa")
    axes[2].set_ylim(0, 105)
    for i, v in enumerate(humids):
        axes[2].annotate(f"{v}%", (i, v), textcoords="offset points",
                         xytext=(0, 4), ha="center", fontsize=8)

    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)

    plt.tight_layout(pad=1.5)
    st.pyplot(fig, use_container_width=True)

    # --- data table ---
    with st.expander("📋 Full 7-Day Data Table"):
        rows = []
        for day, res in zip(dates, week):
            rows.append({
                "Date": day.strftime("%d %b %Y (%a)"),
                "Condition": f"{CONDITION_ICONS[res['condition']]} {res['condition']}",
                "Temp (°C)": res["temperature_c"],
                "Humidity (%)": res["humidity_pct"],
                "Rainfall (mm)": res["rainfall_mm"],
                "Wind (km/h)": res["wind_speed_kmh"],
                "Confidence": f"{res['confidence']*100:.0f}%",
            })
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)

    # --- worst/best day ---
    min_rain_idx = int(np.argmin(rains))
    max_rain_idx = int(np.argmax(rains))
    c1, c2 = st.columns(2)
    with c1:
        st.success(
            f"✅ **Best day:** {dates[min_rain_idx].strftime('%A %d %b')} — "
            f"{CONDITION_ICONS[week[min_rain_idx]['condition']]} {week[min_rain_idx]['condition']}, "
            f"{temps[min_rain_idx]}°C"
        )
    with c2:
        st.error(
            f"⚠️ **Wettest day:** {dates[max_rain_idx].strftime('%A %d %b')} — "
            f"{CONDITION_ICONS[week[max_rain_idx]['condition']]} {week[max_rain_idx]['condition']}, "
            f"{rains[max_rain_idx]} mm"
        )

# ── Historical stats ──────────────────────────────────────────────────────────
st.markdown("---")
with st.expander("📈 Historical Climate Profile for this Spot"):
    hist = load_history()
    h = hist[hist["spot"] == selected_spot]

    monthly = (
        h.groupby("month")
        .agg(avg_temp=("temperature_c","mean"),
             avg_rain=("rainfall_mm","mean"),
             avg_hum =("humidity_pct","mean"))
        .reset_index()
    )
    monthly["month_name"] = monthly["month"].apply(
        lambda m: datetime.date(2000, m, 1).strftime("%b")
    )

    fig2, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 3.5))
    fig2.patch.set_facecolor("#f7f8fa")

    ax1.plot(monthly["month_name"], monthly["avg_temp"], marker="o",
             color="#e05c2a", linewidth=2)
    ax1.set_title("Avg Monthly Temperature (°C)", fontsize=11, fontweight="bold")
    ax1.set_facecolor("#f7f8fa")
    ax1.spines[["top","right"]].set_visible(False)

    ax2.bar(monthly["month_name"], monthly["avg_rain"], color="#3b82d4",
            edgecolor="white")
    ax2.set_title("Avg Monthly Rainfall (mm)", fontsize=11, fontweight="bold")
    ax2.set_facecolor("#f7f8fa")
    ax2.spines[["top","right"]].set_visible(False)

    plt.tight_layout(pad=1.5)
    st.pyplot(fig2, use_container_width=True)

    # condition distribution pie
    cond_counts = h["condition"].value_counts()
    fig3, ax3 = plt.subplots(figsize=(5, 3.5))
    fig3.patch.set_facecolor("#f7f8fa")
    ax3.pie(
        cond_counts.values,
        labels=[c for c in cond_counts.index],
        colors=[CONDITION_COLORS[c] for c in cond_counts.index],
        autopct="%1.0f%%", startangle=140,
        textprops={"fontsize": 9},
    )
    ax3.set_title("Historical Condition Distribution", fontsize=11, fontweight="bold")
    st.pyplot(fig3, use_container_width=True)

# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown("---")
st.caption(
    "🤖 Powered by Random Forest AI models | "
    "Data: synthetic climate profiles based on seasonal patterns | "
    "Built with Streamlit · IBM Course Project"
)
