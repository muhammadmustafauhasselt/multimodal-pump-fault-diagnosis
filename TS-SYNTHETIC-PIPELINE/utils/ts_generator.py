import numpy as np
import random
import numpy as np
from scipy.signal import detrend

def detect_anomalies(series, noise_level="medium"):
    series = np.array(series)

    residuals = detrend(series)

    median = np.median(residuals)
    mad = np.median(np.abs(residuals - median))

    if mad == 0:
        mad = 1e-6

    robust_z = 0.6745 * (residuals - median) / mad

    thresholds = {
        "low": 2.5,
        "medium": 3.5,
        "high": 4.5
    }

    threshold = thresholds.get(noise_level, 3.5)

    anomalies = np.where(np.abs(robust_z) > threshold)[0]

    return anomalies.tolist(), residuals
# -----------------------------
# 1. Sample structured attributes (VERY IMPORTANT in ChatTS)
# -----------------------------
def sample_attributes():
    return {
        "trend": random.choice(["increasing", "decreasing", "stationary"]),
        "shape": random.choice(["linear", "seasonal", "spike", "noisy"]),
        "noise_level": random.choice(["low", "medium", "high"])
    }


# -----------------------------
# 2. Generate base signal (trend)
# -----------------------------
def generate_trend(x, trend):
    if trend == "increasing":
        return 0.05 * x
    elif trend == "decreasing":
        return -0.05 * x
    else:
        return np.zeros_like(x)


# -----------------------------
# 3. Shape functions (ChatTS core idea)
# -----------------------------
def add_shape(x, y, shape):
    if shape == "seasonal":
        return y + np.sin(x / 3)

    elif shape == "spike":
        y[len(x)//2] += 3  # spike in middle
        return y

    elif shape == "noisy":
        return y + np.random.normal(0, 0.5, len(x))

    return y


# -----------------------------
# 4. Noise control (realistic data)
# -----------------------------
def add_noise(y, level):
    scale = {"low": 0.1, "medium": 0.3, "high": 0.7}[level]
    return y + np.random.normal(0, scale, len(y))


# -----------------------------
# 5. FULL ChatTS generator
# -----------------------------
def generate_time_series(length=100):
    attrs = sample_attributes()
    x = np.arange(length)

    y = generate_trend(x, attrs["trend"])
    y = add_shape(x, y, attrs["shape"])
    y = add_noise(y, attrs["noise_level"])

    return {
        "series": y.tolist(),
        "attributes": attrs
    }

def filter_high_noise_anomalies(anomalies, residuals, noise_level):
    if noise_level != "high":
        return anomalies

    std = np.std(residuals)

    return [
        idx for idx in anomalies
        if abs(residuals[idx]) > 2 * std
    ]

def follows_trend(series, idx, window=5):
    start = max(0, idx - window)
    end = min(len(series), idx + window)

    local = series[start:end]

    slope = np.polyfit(range(len(local)), local, 1)[0]

    point = series[idx]
    expected = np.mean(local)

    deviation = abs(point - expected)

    return deviation < np.std(local) * 1.5

def validate_indices(series, anomaly_indices):
    validated = []

    for idx in anomaly_indices:
        if 0 <= idx < len(series):
            validated.append({
                "index": int(idx),
                "value": float(series[idx])
            })

    return validated

from statsmodels.tsa.stattools import acf

def detect_seasonality(series, max_lag=24):
    autocorr = acf(series, nlags=max_lag, fft=True)
    autocorr[0] = 0

    best_lag = int(np.argmax(autocorr))

    if autocorr[best_lag] > 0.5:
        return best_lag, float(autocorr[best_lag])

    return None, None