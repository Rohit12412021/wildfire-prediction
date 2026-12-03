"""
generate_dataset.py
-------------------
Generates a realistic synthetic Fire Weather Dataset with MODIS satellite
data and climate variables, then saves it to data/fire_weather_dataset.csv
"""

import numpy as np
import pandas as pd

np.random.seed(42)
N = 2000  # total samples

# ── Date range ────────────────────────────────────────────────────────────────
dates = pd.date_range(start="2018-01-01", periods=N, freq="6h")

# ── Location (random lat/lon inside a fire-prone region, e.g. western USA) ────
latitude  = np.random.uniform(32.0, 49.0, N)
longitude = np.random.uniform(-124.0, -104.0, N)

# ── MODIS Satellite Features ──────────────────────────────────────────────────
# Land Surface Temperature (LST) in Kelvin  (day)
lst_day   = np.random.normal(305, 15, N)          # ~32 °C mean
# Land Surface Temperature (night)
lst_night = lst_day - np.random.uniform(10, 20, N)
# NDVI – Normalized Difference Vegetation Index (-1 to 1)
ndvi      = np.random.uniform(-0.1, 0.9, N)
# EVI – Enhanced Vegetation Index
evi       = ndvi * np.random.uniform(0.7, 1.0, N)
# Brightness Temperature (fire detection band, Kelvin)
brightness_temp = np.random.normal(300, 20, N)
# Fire Radiative Power (FRP, MW) – nonzero only for fire pixels
frp_base  = np.random.exponential(scale=50, size=N)

# ── Climate / Weather Variables ───────────────────────────────────────────────
temperature_c    = lst_day - 273.15 + np.random.normal(0, 2, N)   # °C
relative_humidity = np.random.uniform(5, 90, N)                    # %
wind_speed        = np.random.exponential(scale=10, size=N)        # km/h
wind_direction    = np.random.uniform(0, 360, N)                   # degrees
precipitation_mm  = np.random.exponential(scale=3, size=N)        # mm/day
drought_index     = np.random.uniform(0, 800, N)                   # KBDI 0-800
soil_moisture     = np.random.uniform(0.05, 0.45, N)               # m³/m³
dew_point_c       = temperature_c - np.random.uniform(5, 30, N)
vapor_pressure_deficit = np.random.uniform(0.5, 5.0, N)            # kPa

# ── Fuel / Terrain Features ───────────────────────────────────────────────────
elevation_m       = np.random.uniform(100, 3000, N)
slope_deg         = np.random.uniform(0, 45, N)
aspect_deg        = np.random.uniform(0, 360, N)
fuel_moisture     = np.random.uniform(2, 25, N)                    # %
canopy_cover      = np.random.uniform(0, 1, N)

# ── Fire Weather Index (Canadian FWI components) ─────────────────────────────
ffmc  = np.random.uniform(60, 100, N)   # Fine Fuel Moisture Code
dmc   = np.random.uniform(1, 200, N)    # Duff Moisture Code
dc    = np.random.uniform(10, 800, N)   # Drought Code
isi   = np.random.uniform(0, 50, N)     # Initial Spread Index
bui   = np.random.uniform(0, 300, N)    # Buildup Index
fwi   = np.random.uniform(0, 100, N)    # Fire Weather Index

# ── Target variable: fire outbreak (1) / no fire (0) ─────────────────────────
# Fire probability increases with: high temp, low humidity, high wind,
# low soil moisture, high drought index, high FWI, low fuel moisture
fire_score = (
    0.03  * temperature_c
  - 0.025 * relative_humidity
  + 0.02  * wind_speed
  - 5.0   * soil_moisture
  + 0.003 * drought_index
  + 0.03  * fwi
  - 0.08  * fuel_moisture
  + 0.005 * slope_deg
  + np.random.normal(0, 0.5, N)   # noise
)
fire_prob = 1 / (1 + np.exp(-0.5 * (fire_score - 2)))  # sigmoid
fire_outbreak = (np.random.uniform(0, 1, N) < fire_prob).astype(int)
# FRP is nonzero only where fire occurred
frp = np.where(fire_outbreak == 1, frp_base, 0.0)

# ── Assemble DataFrame ────────────────────────────────────────────────────────
df = pd.DataFrame({
    "date":               dates.strftime("%Y-%m-%d %H:%M"),
    "latitude":           np.round(latitude, 4),
    "longitude":          np.round(longitude, 4),
    # MODIS features
    "lst_day_kelvin":     np.round(lst_day, 2),
    "lst_night_kelvin":   np.round(lst_night, 2),
    "ndvi":               np.round(ndvi, 4),
    "evi":                np.round(evi, 4),
    "brightness_temp_k":  np.round(brightness_temp, 2),
    "frp_mw":             np.round(frp, 2),
    # Climate / weather
    "temperature_c":      np.round(temperature_c, 2),
    "relative_humidity":  np.round(relative_humidity, 2),
    "wind_speed_kmh":     np.round(wind_speed, 2),
    "wind_direction_deg": np.round(wind_direction, 2),
    "precipitation_mm":   np.round(precipitation_mm, 2),
    "drought_index_kbdi": np.round(drought_index, 2),
    "soil_moisture":      np.round(soil_moisture, 4),
    "dew_point_c":        np.round(dew_point_c, 2),
    "vapor_pressure_deficit_kpa": np.round(vapor_pressure_deficit, 4),
    # Fuel / terrain
    "elevation_m":        np.round(elevation_m, 1),
    "slope_deg":          np.round(slope_deg, 2),
    "aspect_deg":         np.round(aspect_deg, 2),
    "fuel_moisture_pct":  np.round(fuel_moisture, 2),
    "canopy_cover":       np.round(canopy_cover, 4),
    # FWI components
    "ffmc": np.round(ffmc, 2),
    "dmc":  np.round(dmc, 2),
    "dc":   np.round(dc, 2),
    "isi":  np.round(isi, 2),
    "bui":  np.round(bui, 2),
    "fwi":  np.round(fwi, 2),
    # Target
    "fire_outbreak": fire_outbreak,
})

out_path = "data/fire_weather_dataset.csv"
df.to_csv(out_path, index=False)

print(f"Dataset saved to {out_path}")
print(f"Shape: {df.shape}")
print(f"Fire cases : {fire_outbreak.sum()} ({fire_outbreak.mean()*100:.1f}%)")
print(f"No-fire    : {(fire_outbreak==0).sum()} ({(1-fire_outbreak.mean())*100:.1f}%)")
print("\nFirst 3 rows:")
print(df.head(3).to_string())
