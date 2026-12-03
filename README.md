# 🔥 Wildfire Outbreak Prediction from Satellite Imagery & Weather Data

**Project Goal:** Predict wildfire outbreaks using MODIS satellite data and climate variables to enhance evacuation planning.

**Dataset:** Fire Weather Dataset — historical fire incidents with MODIS satellite data and climate variables (Kaggle-style).

---

## 📁 Project Structure

```
wildfire_prediction/
│
├── data/
│   └── fire_weather_dataset.csv    ← Generated dataset (2000 records, 29 features)
│
├── models/
│   └── best_model.pkl              ← Best trained model (saved)
│
├── plots/
│   ├── 01_class_distribution.png
│   ├── 02_correlation_heatmap.png
│   ├── 03_feature_distributions.png
│   ├── 04_target_correlation.png
│   ├── 05_confusion_matrix.png
│   ├── 06_roc_curve.png
│   ├── 07_precision_recall_curve.png
│   ├── 08_feature_importances.png
│   └── 09_model_comparison.png
│
├── scripts/
│   ├── generate_dataset.py         ← Step 1: Create dataset
│   ├── explore_data.py             ← Step 2: EDA & visualization
│   ├── train_model.py              ← Step 3: Train & compare 6 models
│   └── evaluate_model.py           ← Step 4: Evaluate best model
│
├── run_project.py                  ← ★ Run everything at once
└── README.md
```

---

## 📊 Dataset Features

| Category | Features |
|----------|----------|
| **MODIS Satellite** | LST Day/Night (Kelvin), NDVI, EVI, Brightness Temperature, Fire Radiative Power |
| **Climate/Weather** | Temperature (°C), Relative Humidity, Wind Speed & Direction, Precipitation, Drought Index (KBDI), Soil Moisture, Dew Point, Vapor Pressure Deficit |
| **Fuel / Terrain** | Elevation, Slope, Aspect, Fuel Moisture, Canopy Cover |
| **Fire Weather Index** | FFMC, DMC, DC, ISI, BUI, FWI |
| **Target** | `fire_outbreak` — 1 (Fire) / 0 (No Fire) |

---

## 🤖 Machine Learning Models Compared

| Model | Type |
|-------|------|
| Logistic Regression | Linear |
| K-Nearest Neighbors | Instance-based |
| Decision Tree | Tree |
| **Random Forest** | Ensemble (usually best) |
| Gradient Boosting | Ensemble |
| Support Vector Machine | Kernel-based |

---

## 🚀 How to Run

### Option 1 — Run everything at once (recommended)
```bash
cd wildfire_prediction
python run_project.py
```

### Option 2 — Run steps individually
```bash
python scripts/generate_dataset.py   # Creates dataset
python scripts/explore_data.py       # EDA + plots
python scripts/train_model.py        # Trains 6 models
python scripts/evaluate_model.py     # Evaluation plots
```

---

## 📦 Requirements

Install with:
```bash
pip install numpy pandas matplotlib seaborn scikit-learn
```

---

## 🎯 Key Results (Expected)

- **Best Model:** Random Forest or Gradient Boosting
- **Accuracy:** ~85–92%
- **ROC-AUC:** ~0.90–0.97
- **Top Predictors:** FWI, drought_index_kbdi, temperature_c, fuel_moisture_pct, soil_moisture

---

## 🌍 Real-World Application

This model can be integrated with live MODIS satellite feeds and weather APIs to:
- Issue early wildfire warnings
- Prioritize evacuation zones
- Help fire departments allocate resources before outbreaks escalate
