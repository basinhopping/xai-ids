# Save all Phase 1 figures as PNGs to figures/.
# Useful for sharing results without rerunning the notebooks.

import os
import sys
from pathlib import Path

project_root = Path(os.getcwd())
if project_root.name == "scripts":
    project_root = project_root.parent
    os.chdir(project_root)
sys.path.insert(0, str(project_root))

import yaml
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

with open("configs/default.yaml") as f:
    cfg = yaml.safe_load(f)

from src.data.loader import load_splits
from src.evaluation.metrics import load_metrics
from src.xai.explainers import load_xai_artifacts
from src.visualization.plots import (
    plot_confusion_matrix, plot_roc_binary, plot_roc_multiclass,
    plot_feature_importance_comparison, plot_timing_comparison,
)

os.makedirs("figures", exist_ok=True)

data = load_splits()
feature_names = data["feature_names"]
class_names = list(data["class_mapping"].values())

for model in ["rf", "xgb"]:
    label = "Random Forest" if model == "rf" else "XGBoost"
    metrics_dir = cfg["paths"]["metrics_dir"]
    pred_dir = cfg["paths"]["predictions_dir"]
    xai_dir = cfg["paths"]["xai_dir"]

    pb = np.load(f"{pred_dir}/{model}_binary_predictions.npz")
    pm = np.load(f"{pred_dir}/{model}_multiclass_predictions.npz")
    xb = load_xai_artifacts(xai_dir, model, "binary")
    xm = load_xai_artifacts(xai_dir, model, "multiclass")

    plot_confusion_matrix(data["y_test_bin"], pb["y_pred"], ["Benign", "Attack"],
                          f"{label} - Binary Confusion Matrix")
    plt.savefig(f"figures/{model}_cm_binary.png", dpi=150, bbox_inches="tight")
    plt.close()

    plot_confusion_matrix(data["y_test_mc"], pm["y_pred"], class_names,
                          f"{label} - Multi-class Confusion Matrix")
    plt.savefig(f"figures/{model}_cm_multiclass.png", dpi=150, bbox_inches="tight")
    plt.close()

    plot_roc_binary(data["y_test_bin"], pb["y_proba"][:, 1], f"{label} - Binary ROC")
    plt.savefig(f"figures/{model}_roc_binary.png", dpi=150, bbox_inches="tight")
    plt.close()

    plot_roc_multiclass(data["y_test_mc"], pm["y_proba"], class_names,
                        f"{label} - Multi-class ROC (OvR)")
    plt.savefig(f"figures/{model}_roc_multiclass.png", dpi=150, bbox_inches="tight")
    plt.close()

    sv = xb["shap_values"]
    sd = sv[:, :, 1] if sv.ndim == 3 else sv
    plot_feature_importance_comparison(
        np.abs(sd).mean(axis=0), np.abs(xb["lime_weights"]).mean(axis=0),
        feature_names, top_n=15,
    )
    plt.suptitle(f"{label} Binary - SHAP vs LIME", fontsize=13)
    plt.savefig(f"figures/{model}_shap_vs_lime_binary.png", dpi=150, bbox_inches="tight")
    plt.close()

    svm = xm["shap_values"]
    sim = np.abs(svm).mean(axis=(0, 2)) if svm.ndim == 3 else np.abs(svm).mean(axis=0)
    plot_feature_importance_comparison(
        sim, np.abs(xm["lime_weights"]).mean(axis=0), feature_names, top_n=15,
    )
    plt.suptitle(f"{label} Multi-class - SHAP vs LIME", fontsize=13)
    plt.savefig(f"figures/{model}_shap_vs_lime_multiclass.png", dpi=150, bbox_inches="tight")
    plt.close()

    plot_timing_comparison({
        "TreeSHAP\n(binary)": xb["timing"]["shap_ms_per_sample"],
        "LIME\n(binary)": xb["timing"]["lime_ms_per_sample"],
        "TreeSHAP\n(multiclass)": xm["timing"]["shap_ms_per_sample"],
        "LIME\n(multiclass)": xm["timing"]["lime_ms_per_sample"],
    }, title=f"{label} - XAI Computational Cost")
    plt.savefig(f"figures/{model}_timing.png", dpi=150, bbox_inches="tight")
    plt.close()

    print(f"{label} figures saved.")

print("\nAll figures written to figures/")
for f in sorted(os.listdir("figures")):
    print(f"  {f}")
