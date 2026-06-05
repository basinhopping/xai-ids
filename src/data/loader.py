# Loads preprocessed splits saved by preprocessing.py.
# Every model notebook starts here, so no notebook touches the raw CSV.

import yaml
import joblib
import numpy as np
import pandas as pd
from pathlib import Path


# Returns a dict with feature matrices, binary and multi-class labels, the
# fitted scaler and label encoder, feature names, and the class mapping.
# Set as_dataframe=True to get X splits as DataFrames instead of arrays.
def load_splits(processed_dir: str = "data/processed", as_dataframe: bool = False) -> dict:
    out = Path(processed_dir)
    if not out.exists():
        raise FileNotFoundError(
            f"Processed data not found at {out}. Run notebook 00 first."
        )

    with open(out / "metadata.yaml", "r") as f:
        metadata = yaml.safe_load(f)

    data = {}
    for key in ["X_train", "X_val", "X_test"]:
        df = pd.read_parquet(out / f"{key}.parquet")
        data[key] = df if as_dataframe else df.values

    for key in ["y_train_bin", "y_val_bin", "y_test_bin",
                "y_train_mc", "y_val_mc", "y_test_mc"]:
        data[key] = np.load(out / f"{key}.npy")

    data["scaler"] = joblib.load(out / "scaler.joblib")
    data["label_encoder"] = joblib.load(out / "label_encoder.joblib")
    data["feature_names"] = metadata["feature_names"]
    data["class_mapping"] = metadata["class_mapping"]
    data["n_classes"] = metadata["n_classes"]

    print(f"Loaded preprocessed data from {out}/")
    print(f"  Train: {data['X_train'].shape[0]:,} x {data['X_train'].shape[1]}")
    print(f"  Val:   {data['X_val'].shape[0]:,} x {data['X_val'].shape[1]}")
    print(f"  Test:  {data['X_test'].shape[0]:,} x {data['X_test'].shape[1]}")
    print(f"  Classes: {data['n_classes']} {list(data['class_mapping'].values())}")
    return data
