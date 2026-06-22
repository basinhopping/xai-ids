# Selection of the multi-class class-weight cap. Rather than asserting a cap, the
# notebook trains the model at a few caps and shows the resulting table, so the
# choice is visible: the uncapped row over-predicts the rarest class onto the
# majority class, and the cap that fixes the flooding is the row where the rare
# class precision recovers and its F1 rises. The fitted models are returned so the
# chosen cap is saved without a second training.

import time
import numpy as np
from src.evaluation.metrics import compute_metrics


# fit_one(cap) trains and returns a model. For tree models the model exposes
# predict and predict_proba and predict can stay None; for the neural models pass
# predict=neural_models.predict, which returns (y_pred, y_proba, seconds).
def sweep_weight_caps(fit_one, X_test, y_test, caps, class_names,
                      predict=None, target_class="Infiltration"):
    rows, models = [], {}
    for cap in caps:
        print(f"  weight cap {cap}: training")
        start = time.time()
        model = fit_one(cap)
        fit_seconds = time.time() - start
        if predict is None:
            y_pred = model.predict(X_test)
            y_proba = model.predict_proba(X_test)
        else:
            y_pred, y_proba, _ = predict(model, X_test)
        m = compute_metrics(y_test, y_pred, y_proba=y_proba, task="multiclass", class_names=class_names)
        per = m["per_class"]
        tgt = per.get(target_class, {})
        rows.append({
            "cap": cap,
            "macro_f1": round(per["macro avg"]["f1-score"], 4),
            "weighted_f1": round(m["f1"], 4),
            "target_precision": round(float(tgt.get("precision", float("nan"))), 4),
            "target_recall": round(float(tgt.get("recall", float("nan"))), 4),
            "target_f1": round(float(tgt.get("f1-score", float("nan"))), 4),
            "fit_seconds": round(fit_seconds, 2),
        })
        models[cap] = model
    return rows, models


def print_cap_table(rows, target_class="Infiltration"):
    tag = target_class[:5]
    print(f"\n  weight-cap comparison (multi-class; {target_class} shown as the rare class)")
    print(f"  {'cap':<6} {'macroF1':<9} {'weightedF1':<11} {tag+'-P':<8} {tag+'-R':<8} {tag+'-F1'}")
    for r in rows:
        print(f"  {str(r['cap']):<6} {r['macro_f1']:<9} {r['weighted_f1']:<11} "
              f"{r['target_precision']:<8} {r['target_recall']:<8} {r['target_f1']}")
