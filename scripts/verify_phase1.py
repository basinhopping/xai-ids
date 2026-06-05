# Check that all Phase 1 artifacts exist and print a comparison table.
# Run after both model run notebooks (01a, 02a) have completed.

import os
import sys
from pathlib import Path

project_root = Path(os.getcwd())
if project_root.name == "scripts":
    project_root = project_root.parent
    os.chdir(project_root)
sys.path.insert(0, str(project_root))

import json
import yaml

with open("configs/default.yaml") as f:
    cfg = yaml.safe_load(f)


def check_file(path, label):
    p = Path(path)
    if p.exists():
        print(f"  ok       {label} ({p.stat().st_size / 1e6:.1f} MB)")
        return True
    print(f"  missing  {label}")
    return False


print("Phase 1 artifact verification\n")
all_ok = True

for model in ["rf", "xgb"]:
    print(f"{model.upper()}:")
    for task in ["binary", "multiclass"]:
        prefix = f"{model}_{task}"
        all_ok &= check_file(f"{cfg['paths']['models_dir']}/{prefix}.joblib", f"{prefix} model")
        all_ok &= check_file(f"{cfg['paths']['predictions_dir']}/{prefix}_predictions.npz", f"{prefix} predictions")
        all_ok &= check_file(f"{cfg['paths']['metrics_dir']}/{prefix}_metrics.json", f"{prefix} metrics")
        all_ok &= check_file(f"{cfg['paths']['xai_dir']}/{prefix}_shap.npz", f"{prefix} SHAP")
        all_ok &= check_file(f"{cfg['paths']['xai_dir']}/{prefix}_lime.npz", f"{prefix} LIME")
        all_ok &= check_file(f"{cfg['paths']['xai_dir']}/{prefix}_timing.json", f"{prefix} timing")
    print()

if all_ok:
    print("Detection metrics:")
    print(f"  {'Model':<16}{'F1':>10}{'AUC-ROC':>10}{'Train(s)':>10}")
    for model in ["rf", "xgb"]:
        for task in ["binary", "multiclass"]:
            with open(f"{cfg['paths']['metrics_dir']}/{model}_{task}_metrics.json") as f:
                m = json.load(f)
            auc = f"{m['auc_roc']:.4f}" if m.get("auc_roc") else "N/A"
            print(f"  {model.upper() + ' ' + task:<16}{m['f1']:>10.4f}{auc:>10}{m['train_time_s']:>10.1f}")

    print("\nXAI timing (ms/sample):")
    print(f"  {'Model':<16}{'TreeSHAP':>10}{'LIME':>10}")
    for model in ["rf", "xgb"]:
        for task in ["binary", "multiclass"]:
            with open(f"{cfg['paths']['xai_dir']}/{model}_{task}_timing.json") as f:
                t = json.load(f)
            print(f"  {model.upper() + ' ' + task:<16}{t['shap_ms_per_sample']:>10.2f}{t['lime_ms_per_sample']:>10.2f}")

    print("\nPhase 1 complete. Ready for the results notebooks (01b, 02b).")
else:
    print("Some artifacts are missing. Check the run notebook output for errors.")
