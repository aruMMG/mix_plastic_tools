#!/usr/bin/env python
"""
Train ML models to predict HDPE percentage from FTIR spectra.

Example:
    python train_ftir_hdpe.py \
        --train_csv train.csv \
        --val_csv val.csv \
        --model plsr \
        --preprocess snv scale \
        --metrics_out metrics_plsr.json \
        --save_model plsr_model.joblib
"""

import argparse
import json
import os

import numpy as np
import pandas as pd

from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import r2_score, mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

import joblib


# =========================
# Data loading
# =========================

def load_dataset(csv_path):
    """Load CSV, return X (features) and y (target hdpe)."""
    df = pd.read_csv(csv_path)

    if "hdpe" not in df.columns:
        raise ValueError(f"'hdpe' column not found in {csv_path}")

    y = df["hdpe"].astype(float).values

    # ✅ NEW: use only columns that start with "wn_" as intensity features
    feature_cols = [c for c in df.columns if c.startswith("wn_")]
    if not feature_cols:
        raise ValueError(
            f"No feature columns starting with 'wn_' found in {csv_path}."
        )

    feature_df = df[feature_cols]
    feature_df = feature_df.select_dtypes(include=[np.number])

    if feature_df.shape[1] == 0:
        raise ValueError(
            "No numeric feature columns found among 'wn_' columns."
        )

    X = feature_df.values
    return X, y



# =========================
# Preprocessing components
# =========================

class BasePreprocessor:
    """Simple base class for preprocessing steps."""
    def fit(self, X):
        return self

    def transform(self, X):
        raise NotImplementedError

    def fit_transform(self, X):
        self.fit(X)
        return self.transform(X)


class SNVPreprocessor(BasePreprocessor):
    """
    Standard Normal Variate (SNV) per spectrum (row-wise):
    For each sample: (x - mean(x)) / std(x)
    """
    def transform(self, X):
        X = np.asarray(X, dtype=float)
        means = X.mean(axis=1, keepdims=True)
        stds = X.std(axis=1, keepdims=True)
        stds[stds == 0] = 1.0  # avoid division by zero
        return (X - means) / stds


class MeanCenterPreprocessor(BasePreprocessor):
    """Mean-centering per feature (column-wise)."""
    def __init__(self):
        self.mean_ = None

    def fit(self, X):
        X = np.asarray(X, dtype=float)
        self.mean_ = X.mean(axis=0, keepdims=True)
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float)
        return X - self.mean_


class StandardScalerPreprocessor(BasePreprocessor):
    """Wrapper around sklearn StandardScaler (feature-wise)."""
    def __init__(self):
        self.scaler = StandardScaler()

    def fit(self, X):
        self.scaler.fit(X)
        return self

    def transform(self, X):
        return self.scaler.transform(X)


AVAILABLE_PREPROCESSING = {
    "snv": SNVPreprocessor,
    "center": MeanCenterPreprocessor,
    "scale": StandardScalerPreprocessor,
}


def build_preprocessors(preprocess_names):
    """Create a list of preprocessor instances from names."""
    preprocessors = []
    for name in preprocess_names:
        if name not in AVAILABLE_PREPROCESSING:
            raise ValueError(
                f"Unknown preprocessing step '{name}'. "
                f"Available: {list(AVAILABLE_PREPROCESSING.keys())}"
            )
        preprocessors.append(AVAILABLE_PREPROCESSING[name]())
    return preprocessors


def apply_preprocessing(X_train, X_val, preprocess_names):
    """Fit preprocessors on X_train and apply to both X_train and X_val."""
    preprocessors = build_preprocessors(preprocess_names)

    X_train_proc = np.asarray(X_train, dtype=float)
    X_val_proc = np.asarray(X_val, dtype=float)

    for preproc in preprocessors:
        preproc.fit(X_train_proc)
        X_train_proc = preproc.transform(X_train_proc)
        X_val_proc = preproc.transform(X_val_proc)

    return X_train_proc, X_val_proc


# =========================
# Models
# =========================

def build_model(model_name, X_train, y_train):
    """
    Return an initialized sklearn model (or Pipeline) based on model_name.

    model_name options:
        - plsr        : Partial Least Squares Regression
        - pcr         : Principal Component Regression (PCA + LinearRegression)
        - svr         : Support Vector Regression (RBF kernel)
        - ridge       : Ridge Regression
        - lasso       : Lasso Regression
        - rf          : Random Forest Regressor
        - gbrt        : Gradient Boosting Regressor
    """
    n_samples, n_features = X_train.shape

    if model_name == "plsr":
        # Limit number of components to be safe
        n_components = min(10, n_features, n_samples - 1)
        if n_components < 1:
            n_components = 1
        model = PLSRegression(n_components=n_components)

    elif model_name == "pcr":
        n_components = min(10, n_features, n_samples - 1)
        if n_components < 1:
            n_components = 1
        model = Pipeline([
            ("pca", PCA(n_components=n_components)),
            ("reg", LinearRegression())
        ])

    elif model_name == "svr":
        # You typically want scaled data for SVR – either use
        # --preprocess scale, or we could wrap a scaler here.
        model = SVR(kernel="rbf", C=10.0, epsilon=0.1)

    elif model_name == "ridge":
        model = Ridge(alpha=1.0, random_state=42)

    elif model_name == "lasso":
        model = Lasso(alpha=0.001, max_iter=10000, random_state=42)

    elif model_name == "rf":
        model = RandomForestRegressor(
            n_estimators=300,
            max_depth=None,
            random_state=42,
            n_jobs=-1
        )

    elif model_name == "gbrt":
        model = GradientBoostingRegressor(random_state=42)

    else:
        raise ValueError(
            f"Unknown model '{model_name}'. "
            "Expected one of: plsr, pcr, svr, ridge, lasso, rf, gbrt."
        )

    return model


# =========================
# Training & evaluation
# =========================

def train_and_evaluate(model, X_train, y_train, X_val, y_val):
    """
    Fit the model and compute metrics on train & validation.

    "Accuracy" for regression here is R² (coefficient of determination).
    """
    model.fit(X_train, y_train)

    y_pred_train = model.predict(X_train)
    y_pred_val = model.predict(X_val)

    # In case model.predict returns shape (n_samples, 1)
    y_pred_train = np.ravel(y_pred_train)
    y_pred_val = np.ravel(y_pred_val)

    metrics = {
        "train": {
            "r2": float(r2_score(y_train, y_pred_train)),
            "rmse": float(np.sqrt(mean_squared_error(y_train, y_pred_train))),
        },
        "val": {
            "r2": float(r2_score(y_val, y_pred_val)),
            "rmse": float(np.sqrt(mean_squared_error(y_val, y_pred_val))),
        }
    }

    return model, metrics


def save_metrics(metrics, path):
    with open(path, "w") as f:
        json.dump(metrics, f, indent=4)


# =========================
# Argument parsing & main
# =========================

def parse_args():
    parser = argparse.ArgumentParser(
        description="Train ML models to predict HDPE% from FTIR spectra."
    )

    parser.add_argument(
        "--train_csv",
        # default="results/processed_spectra.csv",
        required=True,
        help="Path to CSV file with training data."
    )
    parser.add_argument(
        "--val_csv",
        # default="results/processed_spectra.csv",
        required=True,
        help="Path to CSV file with validation data."
    )
    parser.add_argument(
        "--model",
        # default="svr",
        required=True,
        choices=["plsr", "pcr", "svr", "ridge", "lasso", "rf", "gbrt"],
        help="Model name to train."
    )
    parser.add_argument(
        "--preprocess",
        nargs="*",
        default=[],
        help=(
            "List of preprocessing steps to apply in order. "
            f"Available: {list(AVAILABLE_PREPROCESSING.keys())}. "
            "Example: --preprocess snv scale"
        )
    )
    parser.add_argument(
        "--metrics_out",
        default="metrics.json",
        help="Path to JSON file where metrics will be stored."
    )
    parser.add_argument(
        "--save_model",
        default=None,
        help="Optional path to save trained model as a joblib file."
    )

    return parser.parse_args()

# core_hdpe.py

def run_experiment(train_csv, val_csv, model_name, preprocess_list):
    X_train, y_train = load_dataset(train_csv)
    X_val, y_val = load_dataset(val_csv)

    if preprocess_list:
        X_train, X_val = apply_preprocessing(X_train, X_val, preprocess_list)

    model = build_model(model_name, X_train, y_train)
    model, metrics = train_and_evaluate(model, X_train, y_train, X_val, y_val)
    return metrics

def main():
    args = parse_args()

    print("Loading data...")
    X_train, y_train = load_dataset(args.train_csv)
    X_val, y_val = load_dataset(args.val_csv)

    print(f"Train shape: X={X_train.shape}, y={y_train.shape}")
    print(f"Val shape:   X={X_val.shape}, y={y_val.shape}")

    if args.preprocess:
        print(f"Applying preprocessing steps: {args.preprocess}")
        X_train, X_val = apply_preprocessing(X_train, X_val, args.preprocess)
        print("Preprocessing done.")
    else:
        print("No preprocessing applied.")

    print(f"Building model: {args.model}")
    model = build_model(args.model, X_train, y_train)

    print("Training and evaluating...")
    model, metrics = train_and_evaluate(model, X_train, y_train, X_val, y_val)

    # "Accuracy" = R², plus RMSE – both stored for train and val.
    print("Results:")
    print(json.dumps(metrics, indent=4))

    # Save metrics
    metrics_path = args.metrics_out
    save_metrics(metrics, metrics_path)
    print(f"Metrics saved to: {os.path.abspath(metrics_path)}")

    # Optionally save the trained model
    if args.save_model is not None:
        joblib.dump(model, args.save_model)
        print(f"Model saved to: {os.path.abspath(args.save_model)}")


if __name__ == "__main__":
    main()
