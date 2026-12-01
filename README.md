# 🌦️ AI Weather Forecast — Famous Malaysian Tourist Spots

An AI-powered weather forecasting app for 10 famous tourist destinations in Malaysia, built with **Random Forest** models and **Streamlit**.

## 🗺️ Covered Spots
| | Spot |
|---|---|
| 🏙️ | Petronas Twin Towers (Kuala Lumpur) |
| 🏝️ | Langkawi Island |
| ⛰️ | Penang Hill |
| 🗻 | Mount Kinabalu (Sabah) |
| 🦇 | Mulu Caves (Sarawak) |
| 🤿 | Perhentian Islands (Terengganu) |
| 🍵 | Cameron Highlands |
| 🌴 | Taman Negara (Pahang) |
| 🐢 | Redang Island (Terengganu) |
| 🕌 | Batu Caves (Kuala Lumpur) |

## ✨ Features
- **Single Day Forecast** — condition, temperature, humidity, rainfall, wind + travel advice
- **7-Day Outlook** — visual day cards, trend charts (temperature, rainfall, humidity)
- **Historical Climate Profile** — monthly averages + condition distribution pie chart
- **Auto-trains on first launch** — no manual setup needed on Streamlit Cloud

## 🚀 Free Deployment on Streamlit Community Cloud

### Step 1 — Push to GitHub
```bash
# In your project root (tennis-predictor/)
git init
git add Tourism_spot/
git commit -m "Add Malaysia weather forecaster"
git remote add origin https://github.com/YOUR_USERNAME/malaysia-weather-ai.git
git push -u origin main
```

### Step 2 — Deploy on Streamlit Cloud (free, no credit card)
1. Go to **https://share.streamlit.io** and sign in with GitHub
2. Click **"New app"**
3. Set:
   - **Repository**: `YOUR_USERNAME/malaysia-weather-ai`
   - **Branch**: `main`
   - **Main file path**: `Tourism_spot/app.py`
4. Click **"Deploy!"**

The app will auto-install dependencies from `requirements.txt`, then on first visit it will auto-generate the dataset and train all models (~60 seconds), then reload automatically.

## 🏃 Run Locally
```bash
# Install dependencies
pip install -r Tourism_spot/requirements.txt

# Generate data + train models (one-time)
python Tourism_spot/generate_data.py
python Tourism_spot/train_model.py

# Launch app
streamlit run Tourism_spot/app.py
```

## 🤖 Model Info
- **Algorithm**: Random Forest (scikit-learn)
- **Condition Classifier**: 6 classes (Sunny, Partly Cloudy, Cloudy, Light Rain, Heavy Rain, Thunderstorm)
- **Regressor**: Temperature, Humidity, Rainfall, Wind Speed
- **Accuracy**: ≥99.6% on held-out test set
- **Data**: Synthetic climate profiles (25,570 records, 2018–2024) based on real seasonal patterns

## 📁 Project Structure
```
Tourism_spot/
├── app.py               # Streamlit app (main entry point)
├── generate_data.py     # Synthetic dataset generator
├── train_model.py       # Model training script
├── requirements.txt     # Python dependencies
├── .streamlit/
│   └── config.toml      # App theme
├── data/
│   └── malaysia_weather.csv   # Generated dataset
└── models/
    ├── label_encoder.pkl
    ├── *_clf.pkl          # Condition classifiers (10 spots)
    └── *_reg.pkl          # Weather regressors (10 spots)
```
