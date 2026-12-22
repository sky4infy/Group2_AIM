"""
Inference module for predicting injection molding defect probabilities
and part quality using the saved models and scalers.
"""

import json
import joblib
import numpy as np
import pandas as pd

from preprocessing import (
    DEFECT_COLS,
    DEFECT_NAMES,
    INPUT_COLS,
    ROOT_DIR,
    check_inputs,
)

MODEL_DIR = ROOT_DIR / "models"


def _load_artifacts(model_dir):
    """Load classifiers, scalers, and evaluation summary from disk."""
    clfs = {}
    scalers = {}

    for defect in DEFECT_COLS:
        clf_file = model_dir / f"best_{defect}_model.joblib"
        sc_file = model_dir / f"scaler_{defect}.joblib"

        if not clf_file.exists() or not sc_file.exists():
            raise FileNotFoundError(
                f"Missing saved artifacts for '{defect}' in '{model_dir}'."
            )

        clfs[defect] = joblib.load(clf_file)
        scalers[defect] = joblib.load(sc_file)

    eval_file = model_dir / "evaluation_results.json"
    eval_summary = {}
    if eval_file.exists():
        with open(eval_file, "r", encoding="utf-8") as f:
            eval_summary = json.load(f)

    return clfs, scalers, eval_summary


def load_saved_models(model_dir=MODEL_DIR):
    """Load trained classifiers, scalers, and evaluation metrics, retraining if incompatible."""
    try:
        return _load_artifacts(model_dir)
    except (FileNotFoundError, TypeError, ValueError, AttributeError, ModuleNotFoundError, EOFError):
        # Retrain in the current environment if pre-saved joblib artifacts are missing
        # or incompatible with the host Python / scikit-learn version.
        from train import run_training

        run_training()
        return _load_artifacts(model_dir)


def get_risk_tier(prob):
    """Map defect probability to Low, Moderate, or High risk."""
    if prob < 0.30:
        return "Low"
    if prob < 0.60:
        return "Moderate"
    return "High"


def get_quality_label(probs, total_risk):
    """Assign overall part quality classification."""
    peak = max(probs.values())
    if peak >= 0.60 or total_risk >= 0.75:
        return "High Defect Risk (Reject)"
    if peak >= 0.30 or total_risk >= 0.45:
        return "Moderate Risk (Inspect)"
    return "Good Quality (Pass)"


def score_vector(vec, clfs, scalers):
    """Compute defect probabilities from a 1D NumPy feature vector."""
    row_df = pd.DataFrame([vec], columns=INPUT_COLS)
    probs = {}
    for defect in DEFECT_COLS:
        x_sc = scalers[defect].transform(row_df)
        probs[defect] = float(clfs[defect].predict_proba(x_sc)[0][1])
    return probs


def calc_combined_risk(probs):
    """Calculate probability of at least one defect: 1 - prod(1 - p_i)."""
    pass_prob = 1.0
    for p in probs.values():
        pass_prob *= max(0.0, 1.0 - p)
    return float(1.0 - pass_prob)


def predict_part_quality(params, bundle=None):
    """Validate parameters and return defect predictions and quality class."""
    valid_params = check_inputs(params)
    clfs, scalers, eval_summary = bundle if bundle is not None else load_saved_models()

    vec = np.array([valid_params[c] for c in INPUT_COLS], dtype=float)
    probs = score_vector(vec, clfs, scalers)
    total_risk = calc_combined_risk(probs)

    defect_details = {}
    for defect in DEFECT_COLS:
        p = probs[defect]
        algo = (
            eval_summary.get("targets", {})
            .get(defect, {})
            .get("selected_model", type(clfs[defect]).__name__)
        )
        defect_details[defect] = {
            "label": DEFECT_NAMES[defect],
            "probability": round(p, 4),
            "risk_level": get_risk_tier(p),
            "predicted_class": int(p >= 0.5),
            "model_used": algo,
        }

    return {
        "parameters": valid_params,
        "defects": defect_details,
        "probabilities": probs,
        "combined_risk": round(total_risk, 4),
        "average_risk": round(float(np.mean(list(probs.values()))), 4),
        "overall_quality": get_quality_label(probs, total_risk),
    }
