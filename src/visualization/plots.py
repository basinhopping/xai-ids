# Shared plotting functions for the results notebooks.
# SHAP and LIME ship their own plots, so this module covers detection metrics
# and the SHAP-vs-LIME and timing comparisons.

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import ConfusionMatrixDisplay, RocCurveDisplay, roc_curve, auc
from sklearn.preprocessing import label_binarize


def plot_confusion_matrix(y_true, y_pred, class_names, title="Confusion Matrix", normalize=True):
    fig, ax = plt.subplots(figsize=(max(6, len(class_names)), max(5, len(class_names) * 0.8)))
    ConfusionMatrixDisplay.from_predictions(
        y_true, y_pred,
        display_labels=class_names,
        normalize="true" if normalize else None,
        cmap="Blues",
        ax=ax,
        values_format=".2f" if normalize else "d",
    )
    ax.set_title(title)
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    return fig


def plot_roc_binary(y_true, y_proba_pos, title="ROC Curve"):
    fig, ax = plt.subplots(figsize=(7, 6))
    RocCurveDisplay.from_predictions(y_true, y_proba_pos, ax=ax, name="Model")
    ax.plot([0, 1], [0, 1], "k--", alpha=0.3, label="Random")
    ax.set_title(title)
    ax.legend()
    plt.tight_layout()
    return fig


# One-vs-rest ROC curve per class. Classes absent from y_true are skipped.
def plot_roc_multiclass(y_true, y_proba, class_names, title="ROC Curves (One-vs-Rest)"):
    n_classes = len(class_names)
    y_bin = label_binarize(y_true, classes=list(range(n_classes)))

    fig, ax = plt.subplots(figsize=(8, 7))
    for i, name in enumerate(class_names):
        if y_bin[:, i].sum() == 0:
            continue
        fpr, tpr, _ = roc_curve(y_bin[:, i], y_proba[:, i])
        ax.plot(fpr, tpr, label=f"{name} (AUC={auc(fpr, tpr):.3f})")

    ax.plot([0, 1], [0, 1], "k--", alpha=0.3)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(title)
    ax.legend(loc="lower right", fontsize=8)
    plt.tight_layout()
    return fig


def print_metrics_summary(metrics, title="Detection Metrics"):
    print(f"\n{title}")
    print(f"  Accuracy:  {metrics['accuracy']:.4f}")
    print(f"  Precision: {metrics['precision']:.4f}")
    print(f"  Recall:    {metrics['recall']:.4f}")
    print(f"  F1 Score:  {metrics['f1']:.4f}")
    if metrics.get("auc_roc") is not None:
        print(f"  AUC-ROC:   {metrics['auc_roc']:.4f}")


# Log-scale bar chart of milliseconds per explanation across methods.
def plot_timing_comparison(timing_dict, title="XAI Computational Cost"):
    methods = list(timing_dict.keys())
    times = list(timing_dict.values())

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(methods, times, color=sns.color_palette("husl", len(methods)))
    ax.set_ylabel("Milliseconds per sample")
    ax.set_title(title)
    ax.set_yscale("log")
    for bar, t in zip(bars, times):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                f"{t:.2f} ms", ha="center", va="bottom", fontsize=10)
    plt.tight_layout()
    return fig


# Side-by-side ranking of the top features from two attribution methods. Inputs
# are the mean absolute attribution per feature for each method. Labels default
# to the tree-phase methods but can be set for other method pairs (e.g. IG).
def plot_feature_importance_comparison(left_importance, right_importance, feature_names, top_n=15,
                                       left_label="TreeSHAP Feature Importance",
                                       right_label="LIME Feature Importance",
                                       left_xlabel="Mean |SHAP value|",
                                       right_xlabel="Mean |LIME weight|"):
    left_top_idx = np.argsort(left_importance)[-top_n:][::-1]
    right_top_idx = np.argsort(right_importance)[-top_n:][::-1]

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    axes[0].barh(range(top_n), left_importance[left_top_idx][::-1], color="#1f77b4")
    axes[0].set_yticks(range(top_n))
    axes[0].set_yticklabels([feature_names[i] for i in left_top_idx][::-1], fontsize=9)
    axes[0].set_xlabel(left_xlabel)
    axes[0].set_title(left_label)

    axes[1].barh(range(top_n), right_importance[right_top_idx][::-1], color="#ff7f0e")
    axes[1].set_yticks(range(top_n))
    axes[1].set_yticklabels([feature_names[i] for i in right_top_idx][::-1], fontsize=9)
    axes[1].set_xlabel(right_xlabel)
    axes[1].set_title(right_label)

    plt.tight_layout(rect=[0, 0, 1, 0.93])  # leave room for a suptitle
    return fig
