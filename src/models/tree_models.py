# Training wrappers for the Random Forest and XGBoost baselines.

import time
import joblib
import numpy as np
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.utils.class_weight import compute_sample_weight, compute_class_weight
import xgboost as xgb


# Random Forest with balanced class weights. Returns (model, train_seconds).
# max_depth is capped because unbounded trees on 14M rows make TreeSHAP
# intractable (its cost scales with the square of tree depth).
def train_random_forest(X_train, y_train, seed=42, n_estimators=100, max_weight=None, **kwargs):
    # Default is balanced weighting. When max_weight is set, the per-class balanced
    # weights are capped at that value, so the rarest classes do not dominate the
    # loss and push the model to flood the majority class with their label.
    class_weight = "balanced_subsample"
    if max_weight is not None:
        present = np.unique(y_train)
        balanced = compute_class_weight("balanced", classes=present, y=y_train)
        class_weight = {int(c): float(min(w, max_weight)) for c, w in zip(present, balanced)}

    defaults = {
        "n_estimators": n_estimators,
        "max_depth": 20,
        "class_weight": class_weight,
        "random_state": seed,
        "n_jobs": -1,
        "verbose": 1,
    }
    defaults.update(kwargs)

    model = RandomForestClassifier(**defaults)
    print(f"Training Random Forest (n_estimators={n_estimators})")
    print(f"  Data: {X_train.shape[0]:,} samples x {X_train.shape[1]} features")
    start = time.time()
    model.fit(X_train, y_train)
    elapsed = time.time() - start
    print(f"  Training time: {elapsed:.1f}s")
    return model, elapsed


# XGBoost with class balancing. Returns (model, train_seconds).
# Binary uses scale_pos_weight; multi-class uses per-sample balanced weights.
# A validation set, if given, is used for eval monitoring during training.
def train_xgboost(X_train, y_train, X_val=None, y_val=None,
                  task="binary", seed=42, n_estimators=200, max_weight=None, **kwargs):
    if task == "binary":
        n_neg = int((y_train == 0).sum())
        n_pos = int((y_train == 1).sum())
        defaults = {
            "n_estimators": n_estimators,
            "max_depth": 6,
            "learning_rate": 0.1,
            "scale_pos_weight": n_neg / n_pos,
            "tree_method": "hist",
            "random_state": seed,
            "verbosity": 1,
            "eval_metric": "logloss",
        }
    else:
        defaults = {
            "n_estimators": n_estimators,
            "max_depth": 6,
            "learning_rate": 0.1,
            "tree_method": "hist",
            "random_state": seed,
            "verbosity": 1,
            "eval_metric": "mlogloss",
        }

    defaults.update(kwargs)
    model = xgb.XGBClassifier(**defaults)

    fit_kwargs = {}
    if task == "multiclass":
        # Per-sample balanced weights, capped at max_weight when set so the rarest
        # classes do not flood the majority class.
        sample_weight = compute_sample_weight("balanced", y_train)
        if max_weight is not None:
            sample_weight = np.minimum(sample_weight, max_weight)
        fit_kwargs["sample_weight"] = sample_weight
    if X_val is not None and y_val is not None:
        fit_kwargs["eval_set"] = [(X_val, y_val)]
        fit_kwargs["verbose"] = 50

    print(f"Training XGBoost ({task}, n_estimators={n_estimators})")
    print(f"  Data: {X_train.shape[0]:,} samples x {X_train.shape[1]} features")
    start = time.time()
    model.fit(X_train, y_train, **fit_kwargs)
    elapsed = time.time() - start
    print(f"  Training time: {elapsed:.1f}s")
    return model, elapsed


# Predict on the full test set and save labels and probabilities.
# Returns (y_pred, y_proba, predict_seconds).
def predict_and_save(model, X_test, filepath):
    path = Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)

    print(f"  Predicting on {X_test.shape[0]:,} samples")
    start = time.time()
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)
    elapsed = time.time() - start
    print(f"  Prediction time: {elapsed:.1f}s")

    np.savez(path, y_pred=y_pred, y_proba=y_proba)
    print(f"  Saved predictions to {path}")
    return y_pred, y_proba, elapsed


def save_model(model, filepath):
    path = Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)
    size_mb = path.stat().st_size / 1e6
    print(f"  Saved model to {path} ({size_mb:.1f} MB)")


def load_model(filepath):
    return joblib.load(filepath)
