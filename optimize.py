"""
Bounded parameter optimization using SciPy differential_evolution
to minimize the predicted combined defect risk.
"""

import numpy as np
from scipy.optimize import differential_evolution

from predict import (
    calc_combined_risk,
    load_saved_models,
    predict_part_quality,
    score_vector,
)
from preprocessing import INPUT_COLS, PARAM_LIMITS, check_inputs


def fetch_bounds():
    """Return (min, max) operating bounds for each process parameter."""
    return [
        (float(PARAM_LIMITS[c]["min"]), float(PARAM_LIMITS[c]["max"]))
        for c in INPUT_COLS
    ]


def find_optimal_settings(start_params, bundle=None, seed=19):
    """
    Search within documented operating constraints for parameter settings
    that minimize combined defect risk.
    """
    initial = check_inputs(start_params)
    loaded = bundle if bundle is not None else load_saved_models()
    clfs, scalers, _ = loaded

    before_out = predict_part_quality(initial, bundle=loaded)
    bounds = fetch_bounds()

    def loss_fn(vec):
        probs = score_vector(vec, clfs, scalers)
        combined = calc_combined_risk(probs)
        mean_p = float(np.mean(list(probs.values())))
        return combined + 0.01 * mean_p

    search = differential_evolution(
        loss_fn,
        bounds=bounds,
        seed=seed,
        maxiter=40,
        popsize=9,
        tol=1e-4,
        polish=False,
    )

    best_params = {
        c: round(float(v), 2) for c, v in zip(INPUT_COLS, search.x)
    }
    best_params = check_inputs(best_params)
    after_out = predict_part_quality(best_params, bundle=loaded)

    if after_out["combined_risk"] > before_out["combined_risk"]:
        best_params = initial
        after_out = before_out

    r_before = before_out["combined_risk"]
    r_after = after_out["combined_risk"]
    diff_abs = round(r_before - r_after, 4)
    diff_pct = round(((r_before - r_after) / r_before) * 100.0, 2) if r_before > 0 else 0.0

    return {
        "original_parameters": initial,
        "optimized_parameters": best_params,
        "before": before_out,
        "after": after_out,
        "risk_reduction_abs": diff_abs,
        "risk_reduction_pct": diff_pct,
        "optimizer_success": bool(search.success),
        "optimizer_evaluations": int(search.nfev),
    }
