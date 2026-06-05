# Preprocessing pipeline for NF-CSE-CIC-IDS2018-v3.
# Loads the raw CSV, drops leaky columns, encodes labels, splits, normalizes,
# and saves parquet splits for fast loading by the model notebooks.

import time
import yaml
import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, MinMaxScaler, LabelEncoder


def load_config(config_path: str) -> dict:
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


# Load the raw CSV. Roughly 20M rows by 55 columns.
def load_raw_data(csv_path: str) -> pd.DataFrame:
    print(f"Loading raw CSV: {csv_path}")
    start = time.time()
    df = pd.read_csv(csv_path, low_memory=False)
    elapsed = time.time() - start
    print(f"  Loaded {len(df):,} rows x {len(df.columns)} columns in {elapsed:.1f}s")
    print(f"  Memory usage: {df.memory_usage(deep=True).sum() / 1e9:.2f} GB")
    return df


# Drop identifier and timestamp columns. Leaving them in lets the model key on
# specific IPs, ports, or collection times instead of learning attack behavior.
def drop_leaky_columns(df: pd.DataFrame, drop_cols: list) -> pd.DataFrame:
    present = [c for c in drop_cols if c in df.columns]
    missing = [c for c in drop_cols if c not in df.columns]
    if missing:
        print(f"  Warning: columns not found in data: {missing}")
    df = df.drop(columns=present)
    print(f"  Dropped {len(present)} columns: {present}")
    print(f"  Remaining: {len(df.columns)} columns")
    return df


# Drop rows with NaN or infinity. Duplicates are reported but kept, since
# repeated flows can be legitimate at this scale.
def check_data_quality(df: pd.DataFrame) -> pd.DataFrame:
    n_original = len(df)

    nan_counts = df.isna().sum()
    total_nan = nan_counts.sum()
    if total_nan > 0:
        print(f"  Found {total_nan:,} NaN values across {(nan_counts > 0).sum()} columns")
        df = df.dropna()
        print(f"  Dropped {n_original - len(df):,} rows with NaN")
    else:
        print("  No NaN values found")

    numeric_cols = df.select_dtypes(include=[np.number]).columns
    inf_mask = np.isinf(df[numeric_cols]).any(axis=1)
    n_inf = int(inf_mask.sum())
    if n_inf > 0:
        print(f"  Found {n_inf:,} rows with infinity values")
        df = df[~inf_mask]
    else:
        print("  No infinity values found")

    n_dupes = int(df.duplicated().sum())
    if n_dupes > 0:
        print(f"  Found {n_dupes:,} duplicate rows (kept)")
    else:
        print("  No duplicate rows")

    print(f"  Final row count: {len(df):,}")
    return df


# Build the two label columns.
# Binary (Label) stays 0/1. Multi-class (Attack) is grouped into consolidated
# categories if a mapping is provided, then integer-encoded.
def encode_labels(df, binary_col, multiclass_col, attack_grouping):
    df["label_binary"] = df[binary_col].astype(int)

    if attack_grouping:
        df["attack_grouped"] = df[multiclass_col].map(attack_grouping)
        unmapped = df["attack_grouped"].isna()
        if unmapped.any():
            unmapped_vals = df.loc[unmapped, multiclass_col].unique()
            print(f"  Warning: {int(unmapped.sum()):,} rows have unmapped attack types: {unmapped_vals}")
            df.loc[unmapped, "attack_grouped"] = df.loc[unmapped, multiclass_col]
        multiclass_source = "attack_grouped"
    else:
        multiclass_source = multiclass_col

    le = LabelEncoder()
    df["label_multiclass"] = le.fit_transform(df[multiclass_source])

    class_mapping = {i: name for i, name in enumerate(le.classes_)}
    print(f"  Multi-class labels ({len(class_mapping)} classes):")
    for idx, name in sorted(class_mapping.items()):
        count = int((df["label_multiclass"] == idx).sum())
        pct = count / len(df) * 100
        print(f"    {idx}: {name} - {count:,} ({pct:.2f}%)")

    return df, le, class_mapping


# Stratified train/val/test split on the multi-class label, which preserves
# both the binary and multi-class distributions across all splits.
def split_data(df, feature_cols, split_ratios, seed):
    X = df[feature_cols].values
    y_binary = df["label_binary"].values
    y_multiclass = df["label_multiclass"].values

    val_ratio = split_ratios["val"]
    test_ratio = split_ratios["test"]
    val_test_ratio = val_ratio + test_ratio

    X_train, X_temp, y_bin_train, y_bin_temp, y_mc_train, y_mc_temp = train_test_split(
        X, y_binary, y_multiclass,
        test_size=val_test_ratio,
        random_state=seed,
        stratify=y_multiclass,
    )

    test_fraction_of_temp = test_ratio / val_test_ratio
    X_val, X_test, y_bin_val, y_bin_test, y_mc_val, y_mc_test = train_test_split(
        X_temp, y_bin_temp, y_mc_temp,
        test_size=test_fraction_of_temp,
        random_state=seed,
        stratify=y_mc_temp,
    )

    print(f"  Train: {X_train.shape[0]:,} rows ({X_train.shape[0]/len(df)*100:.1f}%)")
    print(f"  Val:   {X_val.shape[0]:,} rows ({X_val.shape[0]/len(df)*100:.1f}%)")
    print(f"  Test:  {X_test.shape[0]:,} rows ({X_test.shape[0]/len(df)*100:.1f}%)")

    return {
        "X_train": X_train, "X_val": X_val, "X_test": X_test,
        "y_train_bin": y_bin_train, "y_val_bin": y_bin_val, "y_test_bin": y_bin_test,
        "y_train_mc": y_mc_train, "y_val_mc": y_mc_val, "y_test_mc": y_mc_test,
    }


# Fit the scaler on training data only, then transform every split.
def normalize_features(splits, scaler_type):
    if scaler_type == "standard":
        scaler = StandardScaler()
    elif scaler_type == "minmax":
        scaler = MinMaxScaler()
    else:
        raise ValueError(f"Unknown scaler type: {scaler_type}")

    scaler.fit(splits["X_train"])
    splits["X_train"] = scaler.transform(splits["X_train"])
    splits["X_val"] = scaler.transform(splits["X_val"])
    splits["X_test"] = scaler.transform(splits["X_test"])

    print(f"  Applied {scaler_type} normalization (fit on train only)")
    return splits, scaler


# Save feature matrices as parquet, labels as npy, transformers as joblib,
# and feature/class metadata as yaml.
def save_processed(splits, feature_names, scaler, label_encoder, class_mapping, output_dir):
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    for key in ["X_train", "X_val", "X_test"]:
        df_split = pd.DataFrame(splits[key], columns=feature_names)
        df_split.to_parquet(out / f"{key}.parquet", index=False)

    for key in ["y_train_bin", "y_val_bin", "y_test_bin",
                "y_train_mc", "y_val_mc", "y_test_mc"]:
        np.save(out / f"{key}.npy", splits[key])

    joblib.dump(scaler, out / "scaler.joblib")
    joblib.dump(label_encoder, out / "label_encoder.joblib")

    metadata = {
        "feature_names": feature_names,
        "class_mapping": class_mapping,
        "n_features": len(feature_names),
        "n_classes": len(class_mapping),
        "split_sizes": {
            "train": splits["X_train"].shape[0],
            "val": splits["X_val"].shape[0],
            "test": splits["X_test"].shape[0],
        },
    }
    with open(out / "metadata.yaml", "w") as f:
        yaml.dump(metadata, f, default_flow_style=False)

    total_size = sum(f.stat().st_size for f in out.iterdir() if f.is_file())
    print(f"  Saved processed data to {out}/ ({total_size / 1e9:.2f} GB)")


# End-to-end pipeline. Returns the in-memory splits, feature names, and class map.
def run_preprocessing(config_path: str = "configs/default.yaml"):
    print("Starting preprocessing pipeline...")
    cfg = load_config(config_path)
    seed = cfg["project"]["seed"]

    print("\n[1/6] Loading raw data")
    df = load_raw_data(cfg["paths"]["raw_csv"])

    print("\n[2/6] Dropping leaky columns")
    df = drop_leaky_columns(df, cfg["dataset"]["drop_columns"])

    print("\n[3/6] Checking data quality")
    df = check_data_quality(df)

    print("\n[4/6] Encoding labels")
    df, label_encoder, class_mapping = encode_labels(
        df,
        binary_col=cfg["dataset"]["label_binary"],
        multiclass_col=cfg["dataset"]["label_multiclass"],
        attack_grouping=cfg.get("attack_grouping"),
    )

    # Features are everything except the label and intermediate columns.
    non_feature_cols = [
        cfg["dataset"]["label_binary"],
        cfg["dataset"]["label_multiclass"],
        "label_binary",
        "label_multiclass",
        "attack_grouped",
    ]
    feature_cols = [c for c in df.columns if c not in non_feature_cols]
    print(f"  Feature columns: {len(feature_cols)}")

    print("\n[5/6] Splitting data (stratified on multi-class)")
    splits = split_data(df, feature_cols, cfg["dataset"]["split_ratios"], seed)

    print("\n[6/6] Normalizing features")
    splits, scaler = normalize_features(splits, cfg["dataset"]["scaler"])

    print("\nSaving processed data")
    save_processed(splits, feature_cols, scaler, label_encoder,
                   class_mapping, cfg["paths"]["processed_dir"])

    print("Preprocessing complete.")
    return splits, feature_cols, class_mapping


if __name__ == "__main__":
    run_preprocessing()
