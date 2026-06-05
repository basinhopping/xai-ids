# Detection performance metrics shared by all model notebooks.
# Results are saved as JSON for the results notebooks to load.

import json
from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
)


# Compute accuracy, precision, recall, F1, AUC-ROC, the confusion matrix, and
# (for multi-class) a per-class report. y_proba is the positive-class
# probability for binary or the full probability matrix for multi-class.
def compute_metrics(y_true, y_pred, y_proba=None, task="binary", class_names=None) -> dict:
    average = "binary" if task == "binary" else "weighted"

    results = {
        "task": task,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, average=average, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, average=average, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, average=average, zero_division=0)),
    }

    if y_proba is not None:
        try:
            if task == "binary":
                results["auc_roc"] = float(roc_auc_score(y_true, y_proba))
            else:
                results["auc_roc"] = float(
                    roc_auc_score(y_true, y_proba, multi_class="ovr", average="weighted")
                )
        except ValueError as e:
            results["auc_roc"] = None
            results["auc_roc_error"] = str(e)

    results["confusion_matrix"] = confusion_matrix(y_true, y_pred).tolist()

    if task == "multiclass" and class_names:
        results["per_class"] = classification_report(
            y_true, y_pred,
            target_names=class_names,
            output_dict=True,
            zero_division=0,
        )

    return results


def save_metrics(metrics: dict, filepath: str):
    path = Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"  Saved metrics to {path}")


def load_metrics(filepath: str) -> dict:
    with open(filepath, "r") as f:
        return json.load(f)
