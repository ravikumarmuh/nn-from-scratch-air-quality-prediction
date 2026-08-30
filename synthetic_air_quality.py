"""
Synthetic Indian air-quality dataset, built on the real CPCB AQI formula.
==========================================================================

WHY THIS EXISTS
----------------
The original tutorial downloads "Air Quality Data in India (2015-2020)"
(city_day.csv) from a GFG media server. This sandbox has no internet access,
so that download is not possible.

Rather than invent an arbitrary synthetic target, this module uses India's
actual published Air Quality Index methodology (Central Pollution Control
Board, National Air Quality Index, 2014): AQI is not a measured quantity, it
is *computed* from pollutant concentrations via a documented piecewise-linear
formula, taking the worst (maximum) sub-index across pollutants:

    AQI_p = (I_HI - I_LO) / (BP_HI - BP_LO) * (C_p - BP_LO) + I_LO
    AQI   = max_p AQI_p

This module (a) simulates physically-plausible, correlated pollutant
concentrations for a set of synthetic cities/days, using magnitude ranges
representative of published Indian urban air-quality reports, and (b)
computes the TRUE regulatory AQI from those concentrations using the exact
CPCB breakpoint table below. The concentration *ranges* are illustrative
(not fitted to the real dataset, which is unavailable offline); the AQI
*formula* is the real one used by CPCB, sourced from:
  - CPCB, "National Air Quality Index" (2014)
  - CPCB, "About National Air Quality Index"
  - cross-checked against https://aqihub.info/indices/india (accessed 2026)

This means the regression target has genuine, documented nonlinear
structure (a max over piecewise-linear pieces) rather than an arbitrary
made-up relationship -- a meaningful difference from a purely synthetic label.
"""

import numpy as np
import pandas as pd

RNG_SEED = 7

# ---------------------------------------------------------------------------
# CPCB sub-index breakpoint tables: {pollutant: [(BP_LO, BP_HI, I_LO, I_HI), ...]}
# Units: PM2.5/PM10/SO2/NO2/O3/NH3 in ug/m3 (24h, except O3/CO 8h); CO in mg/m3.
# ---------------------------------------------------------------------------
BREAKPOINTS = {
    "PM2.5": [(0, 30, 0, 50), (30, 60, 50, 100), (60, 90, 100, 200),
              (90, 120, 200, 300), (120, 250, 300, 400), (250, 380, 400, 500)],
    "PM10":  [(0, 50, 0, 50), (50, 100, 50, 100), (100, 250, 100, 200),
              (250, 350, 200, 300), (350, 430, 300, 400), (430, 510, 400, 500)],
    "SO2":   [(0, 40, 0, 50), (40, 80, 50, 100), (80, 380, 100, 200),
              (380, 800, 200, 300), (800, 1600, 300, 400), (1600, 2100, 400, 500)],
    "NO2":   [(0, 40, 0, 50), (40, 80, 50, 100), (80, 180, 100, 200),
              (180, 280, 200, 300), (280, 400, 300, 400), (400, 500, 400, 500)],
    "CO":    [(0, 1.0, 0, 50), (1.0, 2.0, 50, 100), (2.0, 10.0, 100, 200),
              (10.0, 17.0, 200, 300), (17.0, 34.0, 300, 400), (34.0, 50.0, 400, 500)],
    "O3":    [(0, 50, 0, 50), (50, 100, 50, 100), (100, 168, 100, 200),
              (168, 208, 200, 300), (208, 400, 300, 400), (400, 748, 400, 500)],
    "NH3":   [(0, 200, 0, 50), (200, 400, 50, 100), (400, 800, 100, 200),
              (800, 1200, 200, 300), (1200, 1800, 300, 400), (1800, 2400, 400, 500)],
}
AQI_POLLUTANTS = list(BREAKPOINTS.keys())  # the 7 pollutants that actually drive AQI


def sub_index(pollutant, conc):
    """Piecewise-linear CPCB sub-index for one pollutant, vectorised over conc."""
    conc = np.asarray(conc, dtype=np.float64)
    bps = BREAKPOINTS[pollutant]
    out = np.full_like(conc, np.nan)
    lo_bp, _, lo_i, _ = bps[0]
    hi_bp, _, _, hi_i = bps[-1]
    for bp_lo, bp_hi, i_lo, i_hi in bps:
        mask = (conc >= bp_lo) & (conc <= bp_hi)
        out[mask] = (i_hi - i_lo) / (bp_hi - bp_lo) * (conc[mask] - bp_lo) + i_lo
    out[conc < lo_bp] = lo_i
    out[conc > hi_bp] = hi_i  # clip beyond the top published breakpoint (Severe ceiling)
    return out


def true_aqi(df):
    """Composite AQI = max of the 7 official sub-indices, and which pollutant drove it."""
    sub_idxs = np.column_stack([sub_index(p, df[p].values) for p in AQI_POLLUTANTS])
    aqi = sub_idxs.max(axis=1)
    dominant = np.array(AQI_POLLUTANTS)[sub_idxs.argmax(axis=1)]
    return aqi, dominant


# ---------------------------------------------------------------------------
# Synthetic pollutant concentration simulator
# ---------------------------------------------------------------------------
CITIES = ["Ahmedabad", "Bengaluru", "Chennai", "Delhi", "Hyderabad", "Kolkata",
          "Lucknow", "Mumbai", "Patna", "Pune"]

# (baseline, loading-on-pollution-factor, idiosyncratic noise sd) per pollutant,
# magnitudes loosely representative of published Indian urban air-quality ranges.
POLLUTANT_PARAMS = {
    "PM2.5":  (55, 90, 18),
    "PM10":   (95, 140, 30),
    "NO2":    (25, 30, 8),
    "SO2":    (10, 12, 5),
    "CO":     (0.6, 0.9, 0.25),
    "O3":     (30, 25, 10),
    "NH3":    (15, 15, 6),
    "NO":     (12, 18, 6),      # correlated with NO2 but not used in AQI directly
    "NOx":    (28, 35, 9),      # correlated with NO+NO2, not used directly
    "Benzene":  (1.5, 2.5, 1.0),
    "Toluene":  (6, 9, 3),
    "Xylene":   (2, 3, 1.2),
}
CITY_BASELINE_MULT = {  # some synthetic cities are dirtier than others, on average
    "Delhi": 1.6, "Lucknow": 1.4, "Patna": 1.35, "Kolkata": 1.15,
    "Ahmedabad": 1.1, "Mumbai": 1.0, "Hyderabad": 0.9, "Pune": 0.85,
    "Chennai": 0.8, "Bengaluru": 0.75,
}


def generate_dataset(n_days=300, seed=RNG_SEED):
    rng = np.random.default_rng(seed)
    rows = []
    for city in CITIES:
        city_mult = CITY_BASELINE_MULT[city]
        # seasonal + random-walk "pollution intensity" latent factor for this city
        t = np.arange(n_days)
        seasonal = 0.4 * np.sin(2 * np.pi * t / 365 + rng.uniform(0, 2 * np.pi))
        walk = np.cumsum(rng.normal(0, 0.05, size=n_days))
        walk = walk - walk.mean()
        factor = np.clip(1.0 + seasonal + 0.3 * np.tanh(walk), 0.2, 2.5)

        data = {"City": city, "Date": pd.date_range("2019-01-01", periods=n_days, freq="D")}
        for pollutant, (base, loading, noise_sd) in POLLUTANT_PARAMS.items():
            conc = city_mult * (base + loading * (factor - 1.0)) + rng.normal(0, noise_sd, size=n_days)
            data[pollutant] = np.clip(conc, 0.01, None)
        rows.append(pd.DataFrame(data))

    df = pd.concat(rows, ignore_index=True)
    aqi, dominant = true_aqi(df)
    # small measurement-style noise on the final published AQI figure
    rng2 = np.random.default_rng(seed + 1)
    df["AQI"] = np.clip(aqi + rng2.normal(0, 4.0, size=len(aqi)), 0, 500)
    df["Dominant_Pollutant"] = dominant  # kept for analysis only, not used as a model feature
    return df


def load_real_dataset_instead(csv_path):
    """
    Drop-in replacement for generate_dataset() once internet access is available.
    Expects the GFG/Kaggle city_day.csv schema (City, Date, pollutant columns, AQI).
    """
    df = pd.read_csv(csv_path)
    df["Date"] = pd.to_datetime(df["Date"])
    return df


if __name__ == "__main__":
    df = generate_dataset()
    print(df.shape)
    print(df[["City", "Date", "PM2.5", "PM10", "NO2", "AQI", "Dominant_Pollutant"]].head(8))
    print("\nAQI summary:\n", df["AQI"].describe())
    print("\nDominant pollutant frequency:\n", df["Dominant_Pollutant"].value_counts())
