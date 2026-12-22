# AI-Based Optimization of Injection Molding

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://injection-molding-optimizer.streamlit.app/)

**Live Application:** https://injection-molding-optimizer.streamlit.app/

## 1. Project Introduction
**AI-Based Optimization of Injection Molding** is a B.Tech college Artificial Intelligence and Machine Learning prototype designed to predict common plastic injection molding defects—**Warping**, **Shrinkage**, and **Incomplete Filling**—from five key manufacturing process parameters and recommend improved operating settings using bounded mathematical optimization.

> **Academic & Prototype Disclaimer:** This application is a prototype and decision-support demonstration built on a physically informed synthetic dataset. Recommended parameters must not be treated as validated industrial operating settings.

---

## 2. Objectives
- **Defect Prediction:** Build and serve trained binary classification models that predict the probability of Warping, Shrinkage, and Incomplete Filling from process parameters.
- **Algorithm Comparison:** Train and evaluate **Random Forest** and **XGBoost** classifiers on a leak-free stratified train-test split using Accuracy, Precision, Recall, F1-score, and confusion matrices, selecting the better-performing model per defect.
- **Parameter Optimization:** Apply **SciPy** bounded global optimization (`differential_evolution`) within documented operating constraints to minimize combined defect risk.
- **Interactive Visualization:** Provide a clean, multi-section **Streamlit** dashboard for data exploration, real-time prediction, parameter optimization, and model evaluation.

---

## 3. Technologies Used
- **Language:** Python 3
- **Web Framework:** Streamlit
- **Data Processing:** Pandas, NumPy
- **Machine Learning:** Scikit-learn (`RandomForestClassifier`, `StandardScaler`, `train_test_split`, evaluation metrics), XGBoost (`XGBClassifier`)
- **Optimization:** SciPy (`scipy.optimize.differential_evolution`)
- **Visualization:** Plotly
- **Model Serialization:** Joblib

---

## 4. Project Structure
```text
project/
  app.py                  # Streamlit web application (5 sections)
  preprocessing.py        # Data loading, parameter validation, bounds, train/test split
  train.py                # Model training, evaluation, comparison, and artifact saving
  predict.py              # Loads trained models/scalers and computes defect risk predictions
  optimize.py             # SciPy bounded optimization to minimize combined defect risk
  requirements.txt        # Python package dependencies
  README.md               # Academic project documentation
  dataset/
    injection_molding.csv # 2,000-row physically informed synthetic dataset
  models/
    best_warping_model.joblib
    best_shrinkage_model.joblib
    best_incomplete_filling_model.joblib
    scaler_warping.joblib
    scaler_shrinkage.joblib
    scaler_incomplete_filling.joblib
    evaluation_results.json
```

---

## 5. Dataset Information
Because a standardized public dataset containing all five required process parameters and all three defect labels was unavailable, `dataset/injection_molding.csv` is a **synthetic demonstration dataset** of **2,000 simulation records** generated with physically informed relationships:

| Feature / Target | Type | Range / Values | Physical Role |
|---|---|---|---|
| `melt_temperature` | Input (`float`) | `190.0 – 280.0 °C` | Controls polymer viscosity and thermal contraction |
| `mold_temperature` | Input (`float`) | `20.0 – 90.0 °C` | Affects cooling rate, thermal gradient, and premature freezing |
| `injection_pressure` | Input (`float`) | `40.0 – 140.0 MPa` | Drives cavity filling and packing density |
| `injection_speed` | Input (`float`) | `20.0 – 100.0 mm/s` | Controls fill time before gate freeze |
| `cooling_time` | Input (`float`) | `5.0 – 40.0 s` | Governs part solidification prior to ejection |
| `warping` | Target (`0`/`1`) | `709 / 2000` (`35.4%`) | High melt–mold gradient, short cooling time, excessive pressure |
| `shrinkage` | Target (`0`/`1`) | `690 / 2000` (`34.5%`) | Low packing pressure, high melt/mold temp, short cooling time |
| `incomplete_filling` | Target (`0`/`1`) | `609 / 2000` (`30.4%`) | Low melt/mold temp, low injection pressure, low injection speed |

![Defect Occurrence Overview](assets/defect_overview.png)

---

## 6. ML Model Information
Each defect is modeled as an independent binary classification task using an **80/20 stratified train-test split** (1,600 training samples, 400 test samples). `StandardScaler` is fit exclusively on the training split to prevent data leakage.

Both **Random Forest** and **XGBoost** are trained and compared per defect, with the higher F1-score model selected for inference:

| Defect | Selected Model | Random Forest (Acc / F1) | XGBoost (Acc / F1) |
|---|---|---|---|
| **Warping** | Random Forest | `0.7425` / `0.5896` | `0.7375` / `0.5850` |
| **Shrinkage** | Random Forest | `0.7425` / `0.5654` | `0.7325` / `0.5633` |
| **Incomplete Filling** | Random Forest | `0.7525` / `0.4530` | `0.7225` / `0.4000` |

All evaluation metrics, confusion matrices, and feature importances are stored in `models/evaluation_results.json` and rendered dynamically in the **Model Evaluation** section of the app.

![Model Comparison and Feature Importance](assets/model_evaluation.png)

---

## 7. Installation Instructions
1. Ensure **Python 3.10+** is installed.
2. Open a terminal in the `project/` directory and install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

---

## 8. Execution Instructions
1. **(Optional) Retrain the ML models and regenerate evaluation metrics:**
   ```bash
   python train.py
   ```
   *(Pre-trained models and evaluation metrics are already included in `models/`.)*

2. **Launch the Streamlit web application:**
   ```bash
   streamlit run app.py
   ```
3. Open the local URL shown in the terminal (typically `http://localhost:8501`) and use the sidebar to navigate between **Dashboard**, **Prediction**, **Optimization**, **Model Evaluation**, and **About Project**.
