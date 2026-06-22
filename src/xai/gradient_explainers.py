# Integrated Gradients attribution via Captum, with timing.
# IG is the gradient-based attribution method for the neural models, the third
# XAI method in the study alongside the post-hoc SHAP and LIME used on the tree
# baselines. Each sample is attributed toward its predicted class with a zero
# baseline and 50 steps, matching the standardized XAI settings. Because the
# model takes the raw feature vector and reshapes it internally, IG attributes
# directly at the per-feature level, which is what the comparison needs.

import time
import json
import numpy as np
import torch
from pathlib import Path
from captum.attr import IntegratedGradients


# Compute IG attributions for a sample of flows. Returns (ig_values, ms_per_sample),
# where ig_values has shape (n_samples, n_features). Samples are processed in
# batches because IG expands each input by n_steps internally.
def compute_integrated_gradients(model, X_sample, n_steps=50, batch_size=200, device=None):
    device = device or next(model.parameters()).device
    model.eval()
    ig = IntegratedGradients(model)

    n = X_sample.shape[0]
    attributions = np.zeros_like(np.asarray(X_sample), dtype=np.float32)
    print(f"  Computing Integrated Gradients on {n:,} samples")

    # cuDNN's optimized LSTM backward only runs in training mode, but IG needs
    # gradients through the LSTM while the model stays in eval mode (dropout
    # off). Disabling cuDNN here falls back to the native RNN kernel, whose
    # backward works in eval mode. It is restored afterward. This also means the
    # IG timing reflects the native kernel, which is the real cost of attributing
    # this architecture.
    cudnn_was_enabled = torch.backends.cudnn.enabled
    torch.backends.cudnn.enabled = False
    try:
        start = time.perf_counter()
        for s in range(0, n, batch_size):
            xb = torch.tensor(X_sample[s:s + batch_size], dtype=torch.float32, device=device)
            with torch.no_grad():
                targets = model(xb).argmax(dim=1)
            xb.requires_grad_()
            attr = ig.attribute(xb, baselines=torch.zeros_like(xb), target=targets, n_steps=n_steps)
            attributions[s:s + batch_size] = attr.detach().cpu().numpy()
        elapsed = time.perf_counter() - start
    finally:
        torch.backends.cudnn.enabled = cudnn_was_enabled

    ms_per_sample = (elapsed / n) * 1000
    print(f"  Integrated Gradients done: {elapsed:.2f}s total, {ms_per_sample:.2f} ms/sample")
    return attributions, ms_per_sample


# Save IG and LIME artifacts (npz) plus a timing summary (json), mirroring the
# tree-phase artifact layout so the results notebook reads them the same way.
def save_gradient_artifacts(ig_values, ig_sample_indices,
                            lime_weights, lime_sample_indices,
                            ig_ms, lime_ms, train_time_s, predict_time_s,
                            output_dir, model_name, task):
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    prefix = f"{model_name}_{task}"

    np.savez(out / f"{prefix}_ig.npz", values=ig_values, sample_indices=ig_sample_indices)
    np.savez(out / f"{prefix}_lime.npz", weights=lime_weights, sample_indices=lime_sample_indices)

    timing = {
        "model": model_name,
        "task": task,
        "train_time_s": train_time_s,
        "predict_time_s": predict_time_s,
        "ig_ms_per_sample": ig_ms,
        "lime_ms_per_sample": lime_ms,
        "ig_n_samples": len(ig_sample_indices),
        "lime_n_samples": len(lime_sample_indices),
    }
    with open(out / f"{prefix}_timing.json", "w") as f:
        json.dump(timing, f, indent=2)

    print(f"  Saved gradient XAI artifacts to {out}/{prefix}_*")


def load_gradient_artifacts(xai_dir, model_name, task):
    out = Path(xai_dir)
    prefix = f"{model_name}_{task}"

    ig_data = np.load(out / f"{prefix}_ig.npz", allow_pickle=True)
    lime_data = np.load(out / f"{prefix}_lime.npz", allow_pickle=True)
    with open(out / f"{prefix}_timing.json") as f:
        timing = json.load(f)

    return {
        "ig_values": ig_data["values"],
        "ig_sample_indices": ig_data["sample_indices"],
        "lime_weights": lime_data["weights"],
        "lime_sample_indices": lime_data["sample_indices"],
        "timing": timing,
    }
