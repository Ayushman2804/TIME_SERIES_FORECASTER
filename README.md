# ◈ TimeSeries Forecaster

A production-ready time series forecasting web app built with **Plotly Dash**, supporting three models — **ARIMA**, **Prophet**, and **LSTM (PyTorch)** — with confidence intervals, interactive charts, and live metrics.

![Python](https://img.shields.io/badge/Python-3.11-blue?logo=python)
![Dash](https://img.shields.io/badge/Plotly_Dash-2.17-informational?logo=plotly)
![PyTorch](https://img.shields.io/badge/PyTorch-2.2-red?logo=pytorch)
![License](https://img.shields.io/badge/License-MIT-green)

---

## Features

- **Three forecasting models**
  - `ARIMA` — auto order selection via AIC grid search (statsmodels)
  - `Prophet` — trend + seasonality decomposition (Meta Prophet)
  - `LSTM` — sliding window encoder with Monte Carlo Dropout CI (PyTorch)
- **Three demo datasets** — Stock price, Temperature, Energy consumption
- **Configurable** — history window, forecast horizon, confidence level (80/90/95%)
- **Metrics panel** — Last value, Forecast end, Change %, RMSE, MAE
- **Interactive chart** — hover tooltips, zoom/pan, CI toggle
- **Docker-ready** — single `docker-compose up` to run
- **Deploy-ready** — Procfile for Render / Railway / Heroku

---

## Project Structure

```
timeseries-forecaster/
├── app.py                  # Dash app + all callbacks
├── data/
│   └── datasets.py         # Synthetic generators + real data stubs
├── models/
│   ├── arima_model.py      # ARIMA with auto order search
│   ├── prophet_model.py    # Prophet wrapper
│   └── lstm_model.py       # PyTorch LSTM + MC Dropout CI
├── assets/
│   └── style.css           # Custom CSS theme
├── requirements.txt
├── Dockerfile
├── Procfile                # For Render/Heroku deploy
└── .gitignore
```

---

## Quickstart

### 1. Clone

```bash
git clone https://github.com/YOUR_USERNAME/timeseries-forecaster.git
cd timeseries-forecaster
```

### 2. Create virtual environment

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

> **Note:** `prophet` may require additional system packages on some platforms.
> See [Prophet installation docs](https://facebook.github.io/prophet/docs/installation.html) if you hit issues.
>
> PyTorch CPU-only (smaller download):
> ```bash
> pip install torch --index-url https://download.pytorch.org/whl/cpu
> ```

### 4. Run

```bash
python app.py
```

Open **http://localhost:8050** in your browser.

---

## Docker

```bash
docker build -t timeseries-forecaster .
docker run -p 8050:8050 timeseries-forecaster
```

---

## Using Real Data

Edit `data/datasets.py` and uncomment the real data loaders:

**Stock prices** (via `yfinance`):
```python
pip install yfinance
# then uncomment load_stock_real() and wire it into load_dataset()
```

**Weather** (Open-Meteo, free, no API key):
```python
# uncomment load_weather_real() in datasets.py
```

---

## Deploy to Render (free tier)

1. Push to GitHub
2. Go to [render.com](https://render.com) → New Web Service
3. Connect your repo
4. Set:
   - **Build command:** `pip install -r requirements.txt`
   - **Start command:** `gunicorn app:server --bind 0.0.0.0:$PORT --workers 1 --timeout 120`
5. Deploy ✓

---

## Model Notes

| Model | Speed | Accuracy | Confidence Interval method |
|-------|-------|----------|---------------------------|
| ARIMA | Fast | Good for stationary series | Analytical (statsmodels) |
| Prophet | Medium | Great for seasonal data | MC sampling |
| LSTM | Slow (trains fresh) | Best for complex patterns | Monte Carlo Dropout |

---

## Tech Stack

| Layer | Library |
|-------|---------|
| UI / server | Plotly Dash 2.x |
| Charts | Plotly.py |
| ARIMA | statsmodels |
| Prophet | prophet (Meta) |
| LSTM | PyTorch 2.x |
| Data | pandas, numpy |
| Deploy | gunicorn + Docker |

---

## License

MIT — free to use, fork, and build on.
