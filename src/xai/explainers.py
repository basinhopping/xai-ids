# TreeSHAP and LIME wrappers with per-sample timing.
# Both run on a stratified subsample of the test set so the timing comparison
# is fair and the cost stays manageable.

import time
import json
import numpy as np
from pathlib import Path
import shap
from lime import lime_tabular


# Draw a stratified random subsample from the test set.
# Returns (X_sample, y_sample, sample_indices).
def sample_test_data(X_test, y_test, n_samples, seed=42):
    rng = np.random.RandomState(seed)
    classes, counts = np.unique(y_test, return_counts=True)

    indices = []
    for cls, count in zip(classes, counts):
        cls_indices = np.where(y_test == cls)[0]
        n_cls = max(1, int(round(n_samples * count / len(y_test))))
        n_cls = min(n_cls, len(cls_indices))
        indices.append(rng.choice(cls_indices, size=n_cls, replace=False))

    indices = np.concatenate(indices)
    rng.shuffle(indices)
    indices = indices[:n_samples]
    return X_test[indices], y_test[indices], indices


# TreeSHAP is exact for tree models and scales polynomially with tree size.
# Returns (shap_values, base_value, ms_per_sample). For binary the values have
# shape (n, features); for multi-class they have shape (n, features, classes).
def compute_tree_shap(model, X_sample):
    n_samples = X_sample.shape[0]
    print(f"  Computing TreeSHAP on {n_samples:,} samples")

    explainer = shap.TreeExplainer(model, feature_perturbation="tree_path_dependent")

    start = time.perf_counter()
    explanation = explainer(X_sample)
    elapsed = time.perf_counter() - start

    ms_per_sample = (elapsed / n_samples) * 1000
    print(f"  TreeSHAP done: {elapsed:.2f}s total, {ms_per_sample:.2f} ms/sample")
    print(f"  SHAP values shape: {explanation.values.shape}")
    return explanation.values, explanation.base_values, ms_per_sample


# LIME is model-agnostic and perturbation-based, so it is much slower.
# X_train_bg is a subsample of training data used to learn feature
# distributions for the perturbations. Returns (lime_weights, ms_per_sample),
# where weights have shape (n_samples, n_features).
def compute_lime(model, X_train_bg, X_sample, feature_names, class_names,
                 num_features=10):
    n_samples = X_sample.shape[0]
    n_features_total = X_sample.shape[1]
    print(f"  Computing LIME on {n_samples:,} samples")

    explainer = lime_tabular.LimeTabularExplainer(
        training_data=X_train_bg,
        feature_names=feature_names,
        class_names=class_names,
        mode="classification",
        discretize_continuous=True,
        random_state=42,
    )

    # Each explanation returns top-N features; fill zeros for the rest.
    lime_weights = np.zeros((n_samples, n_features_total))
    feature_to_idx = {name: i for i, name in enumerate(feature_names)}

    start = time.perf_counter()
    for i in range(n_samples):
        exp = explainer.explain_instance(
            X_sample[i],
            model.predict_proba,
            num_features=num_features,
            top_labels=1,
        )
        pred_label = int(model.predict(X_sample[i].reshape(1, -1))[0])
        try:
            feature_weights = exp.as_list(label=pred_label)
        except KeyError:
            available = list(exp.local_exp.keys())
            feature_weights = exp.as_list(label=available[0])

        # LIME descriptions look like "feature > 0.5", so match by feature name.
        for feat_desc, weight in feature_weights:
            for fname, fidx in feature_to_idx.items():
                if feat_desc.startswith(fname) or fname in feat_desc:
                    lime_weights[i, fidx] = weight
                    break

        if (i + 1) % 50 == 0 or i == 0:
            elapsed_so_far = time.perf_counter() - start
            rate = elapsed_so_far / (i + 1)
            remaining = rate * (n_samples - i - 1)
            print(f"    LIME {i+1}/{n_samples}: {elapsed_so_far:.1f}s elapsed, ~{remaining:.0f}s remaining")

    elapsed = time.perf_counter() - start
    ms_per_sample = (elapsed / n_samples) * 1000
    print(f"  LIME done: {elapsed:.2f}s total, {ms_per_sample:.2f} ms/sample")
    return lime_weights, ms_per_sample


# Save SHAP values and LIME weights (npz) plus a timing summary (json).
def save_xai_artifacts(shap_values, shap_base_value, shap_sample_indices,
                       lime_weights, lime_sample_indices,
                       shap_ms, lime_ms, train_time_s, predict_time_s,
                       output_dir, model_name, task):
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    prefix = f"{model_name}_{task}"

    np.savez(
        out / f"{prefix}_shap.npz",
        values=shap_values,
        base_value=shap_base_value,
        sample_indices=shap_sample_indices,
    )
    np.savez(
        out / f"{prefix}_lime.npz",
        weights=lime_weights,
        sample_indices=lime_sample_indices,
    )

    timing = {
        "model": model_name,
        "task": task,
        "train_time_s": train_time_s,
        "predict_time_s": predict_time_s,
        "shap_ms_per_sample": shap_ms,
        "lime_ms_per_sample": lime_ms,
        "shap_n_samples": len(shap_sample_indices),
        "lime_n_samples": len(lime_sample_indices),
    }
    with open(out / f"{prefix}_timing.json", "w") as f:
        json.dump(timing, f, indent=2)

    print(f"  Saved XAI artifacts to {out}/{prefix}_*")


def load_xai_artifacts(xai_dir, model_name, task):
    out = Path(xai_dir)
    prefix = f"{model_name}_{task}"

    shap_data = np.load(out / f"{prefix}_shap.npz", allow_pickle=True)
    lime_data = np.load(out / f"{prefix}_lime.npz", allow_pickle=True)
    with open(out / f"{prefix}_timing.json") as f:
        timing = json.load(f)

    return {
        "shap_values": shap_data["values"],
        "shap_base_value": shap_data["base_value"],
        "shap_sample_indices": shap_data["sample_indices"],
        "lime_weights": lime_data["weights"],
        "lime_sample_indices": lime_data["sample_indices"],
        "timing": timing,
    }
