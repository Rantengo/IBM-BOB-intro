# 🌐 Deploy Live (Free) — Step-by-Step Guide

No command line or credit card needed. Uses **GitHub Desktop** + **Streamlit Community Cloud**.

---

## Part 1 — Upload to GitHub (using GitHub Desktop)

### 1.1 Install GitHub Desktop
Download from: **https://desktop.github.com** → install → sign in with your GitHub account
(Create a free account at https://github.com if you don't have one)

### 1.2 Create a new repository
1. Open GitHub Desktop
2. Click **File → New repository**
3. Fill in:
   - **Name**: `malaysia-weather-ai`
   - **Local path**: `D:\IBM Course\tennis-predictor\Tourism_spot`
   - Uncheck "Initialize this repository with a README" (we already have one)
4. Click **Create Repository**

### 1.3 Commit all files
1. In GitHub Desktop you'll see all files listed on the left
2. At the bottom-left type a summary: `Initial commit — Malaysia weather AI`
3. Click **Commit to main**

### 1.4 Publish to GitHub
1. Click **Publish repository** (top bar)
2. Uncheck "Keep this code private" (must be public for free Streamlit Cloud)
3. Click **Publish Repository**

Your code is now live at:
`https://github.com/YOUR_USERNAME/malaysia-weather-ai`

---

## Part 2 — Deploy on Streamlit Community Cloud (100% Free)

### 2.1 Go to Streamlit Cloud
Open: **https://share.streamlit.io**
Sign in with the same GitHub account.

### 2.2 Create a new app
1. Click **"New app"**
2. Fill in:
   | Field | Value |
   |---|---|
   | Repository | `YOUR_USERNAME/malaysia-weather-ai` |
   | Branch | `main` |
   | Main file path | `app.py` |
3. Click **"Deploy!"**

### 2.3 Wait ~2 minutes
Streamlit Cloud will:
- Install all packages from `requirements.txt` automatically
- Start your app

On the **very first visit** the app will show a spinner:
> *"First-time setup: generating data and training AI models (~60s)…"*

After that it reloads and works fully. All subsequent visits are instant.

### 2.4 Your live URL
```
https://YOUR_USERNAME-malaysia-weather-ai-app-XXXXX.streamlit.app
```

Share this link with anyone — it works on mobile and desktop!

---

## Summary — Two Ways to Access Your App

| | Local | Live (Cloud) |
|---|---|---|
| **URL** | http://localhost:8501 | https://your-app.streamlit.app |
| **Start** | Double-click `run.bat` | Always on (24/7) |
| **Internet needed** | No | Yes |
| **Cost** | Free | Free |
| **Speed** | Instant | ~2s load |

---

## Keeping the live app updated

Whenever you change `app.py` or other files:
1. Open **GitHub Desktop**
2. Write a commit message → **Commit to main**
3. Click **Push origin**

Streamlit Cloud detects the push and **redeploys automatically** in ~1 minute.
