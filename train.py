"""
Trains Random Forest and XGBoost classifiers for each injection molding defect,
compares their test-set performance, and saves the best model per defect.
"""

import json
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from xgboost import XGBClassifier

from preprocessing import (
    DEFECT_COLS,
    DEFECT_NAMES,
    INPUT_COLS,
    ROOT_DIR,
    prepare_splits,
    read_molding_data,
)

MODEL_DIR = ROOT_DIR / "models"


def create_candidates(seed=17):
    """Return fresh Random Forest and XGBoost classifiers."""
    rf_clf = RandomForestClassifier(
        n_estimators=150,
        max_depth=8,
        min_samples_split=6,
        random_state=seed,
        n_jobs=-1,
    )
    xgb_clf = XGBClassifier(
        n_estimators=160,
        max_depth=4,
        learning_rate=0.07,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="logloss",
        random_state=seed,
        n_jobs=-1,
    )
    return {"Random Forest": rf_clf, "XGBoost": xgb_clf}


def score_model(clf, X_te, y_te):
    """Evaluate a fitted classifier on the test split."""
    preds = clf.predict(X_te)
    cm = confusion_matrix(y_te, preds).tolist()

    feat_imp = {}
    if hasattr(clf, "feature_importances_"):
        for col, score in zip(INPUT_COLS, clf.feature_importances_):
            feat_imp[col] = round(float(score), 6)

    return {
        "accuracy": round(float(accuracy_score(y_te, preds)), 4),
        "precision": round(float(precision_score(y_te, preds, zero_division=0)), 4),
        "recall": round(float(recall_score(y_te, preds, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_te, preds, zero_division=0)), 4),
        "confusion_matrix": cm,
        "feature_importance": feat_imp,
    }


def run_training(seed=17):
    """Train both algorithms for each defect and save the winning models."""
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    molding_df = read_molding_data()

    report = {
        "dataset_rows": int(len(molding_df)),
        "features": INPUT_COLS,
        "targets": {},
    }

    for defect in DEFECT_COLS:
        X_tr, X_te, y_tr, y_te, sc = prepare_splits(
            molding_df, target_name=defect, test_ratio=0.2, seed=seed
        )

        candidates = create_candidates(seed=seed)
        metrics_by_algo = {}
        fitted_models = {}

        for algo_name, clf in candidates.items():
            clf.fit(X_tr, y_tr)
            fitted_models[algo_name] = clf
            metrics_by_algo[algo_name] = score_model(clf, X_te, y_te)

        winner_name = max(
            metrics_by_algo.keys(),
            key=lambda k: (metrics_by_algo[k]["f1_score"], metrics_by_algo[k]["accuracy"]),
        )

        joblib.dump(fitted_models[winner_name], MODEL_DIR / f"best_{defect}_model.joblib")
        joblib.dump(sc, MODEL_DIR / f"scaler_{defect}.joblib")

        report["targets"][defect] = {
            "label": DEFECT_NAMES[defect],
            "selected_model": winner_name,
            "train_samples": int(len(y_tr)),
            "test_samples": int(len(y_te)),
            "models": metrics_by_algo,
        }

    with open(MODEL_DIR / "evaluation_results.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    return report


if __name__ == "__main__":
    results = run_training()
    print(f"Trained models on {results['dataset_rows']} rows.")
    for defect, info in results["targets"].items():
        print(f"\n[{info['label']}] Selected: {info['selected_model']}")
        for algo, m in info["models"].items():
            print(
                f"  {algo:14s} | Acc={m['accuracy']:.4f} "
                f"Prec={m['precision']:.4f} Rec={m['recall']:.4f} F1={m['f1_score']:.4f}"
            )
