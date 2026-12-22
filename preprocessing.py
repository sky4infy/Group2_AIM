"""
Preprocessing utilities, parameter bounds, and train/test splitting
for the injection molding defect prediction project.
"""

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

ROOT_DIR = Path(__file__).resolve().parent
DATA_FILE = ROOT_DIR / "dataset" / "injection_molding.csv"

INPUT_COLS = [
    "melt_temperature",
    "mold_temperature",
    "injection_pressure",
    "injection_speed",
    "cooling_time",
]

DEFECT_COLS = [
    "warping",
    "shrinkage",
    "incomplete_filling",
]

PARAM_LIMITS = {
    "melt_temperature": {
        "label": "Melt Temperature (°C)",
        "unit": "°C",
        "min": 190.0,
        "max": 280.0,
        "default": 230.0,
        "step": 1.0,
    },
    "mold_temperature": {
        "label": "Mold Temperature (°C)",
        "unit": "°C",
        "min": 20.0,
        "max": 90.0,
        "default": 50.0,
        "step": 1.0,
    },
    "injection_pressure": {
        "label": "Injection Pressure (MPa)",
        "unit": "MPa",
        "min": 40.0,
        "max": 140.0,
        "default": 85.0,
        "step": 1.0,
    },
    "injection_speed": {
        "label": "Injection Speed (mm/s)",
        "unit": "mm/s",
        "min": 20.0,
        "max": 100.0,
        "default": 55.0,
        "step": 1.0,
    },
    "cooling_time": {
        "label": "Cooling Time (s)",
        "unit": "s",
        "min": 5.0,
        "max": 40.0,
        "default": 20.0,
        "step": 0.5,
    },
}

DEFECT_NAMES = {
    "warping": "Warping",
    "shrinkage": "Shrinkage",
    "incomplete_filling": "Incomplete Filling",
}


def read_molding_data(csv_file=DATA_FILE):
    """Load the CSV dataset and verify required columns."""
    path = Path(csv_file)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found at: {path}")

    df = pd.read_csv(path)
    needed = INPUT_COLS + DEFECT_COLS
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise ValueError(f"Dataset missing columns: {missing}")

    df = df.dropna(subset=needed).reset_index(drop=True)
    for col in INPUT_COLS:
        df[col] = pd.to_numeric(df[col], errors="raise").astype(float)
    for col in DEFECT_COLS:
        df[col] = pd.to_numeric(df[col], errors="raise").astype(int)

    return df


def check_inputs(params):
    """Validate that all five molding parameters are numeric and within bounds."""
    if not isinstance(params, dict):
        raise TypeError("Parameters must be passed as a dictionary.")

    cleaned = {}
    for col in INPUT_COLS:
        if col not in params:
            raise ValueError(f"Missing parameter: '{col}'.")

        try:
            val = float(params[col])
        except (TypeError, ValueError) as err:
            raise ValueError(f"Parameter '{col}' must be a number, got {params[col]!r}.") from err

        if not np.isfinite(val):
            raise ValueError(f"Parameter '{col}' must be finite.")

        bounds = PARAM_LIMITS[col]
        lo, hi = float(bounds["min"]), float(bounds["max"])
        if val < lo or val > hi:
            raise ValueError(
                f"{bounds['label']} ({val}) must be within {lo} to {hi} {bounds['unit']}."
            )

        cleaned[col] = val

    return cleaned


def prepare_splits(df, target_name, test_ratio=0.2, seed=17):
    """
    Create a stratified train/test split and fit StandardScaler only on
    the training data to avoid data leakage.
    """
    if target_name not in DEFECT_COLS:
        raise ValueError(f"Unknown target column: '{target_name}'.")

    X = df[INPUT_COLS].copy()
    y = df[target_name].copy()

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=test_ratio, random_state=seed, stratify=y
    )

    sc = StandardScaler()
    X_tr_scaled = sc.fit_transform(X_tr)
    X_te_scaled = sc.transform(X_te)

    return X_tr_scaled, X_te_scaled, y_tr.to_numpy(), y_te.to_numpy(), sc
