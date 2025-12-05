#!/usr/bin/env python
"""
Train ML models to predict HDPE percentage from FTIR spectra.

Examples
========

Train + evaluate on both train and validation, and save model bundle
(includes model + preprocessing fitted on training data):

    python train_ftir_hdpe.py \
        --train_csv train.csv \
        --val_csv val.csv \
        --model plsr \
        --preprocess snv scale \
        --metrics_out metrics_train_val.json \
        --save_model plsr_bundle.joblib \
        --eval_on both

Train & evaluate on TRAINING DATA ONLY (no validation CSV needed):

    python train_ftir_hdpe.py \
        --train_csv train.csv \
        --model plsr \
        --preprocess snv scale \
        --metrics_out metrics_train_only.json \
        --save_model plsr_bundle.joblib \
        --eval_on train

Validation-only on VALIDATION DATA ONLY using a saved bundle
(no training CSV needed; training-based preprocessing stats come from bundle):

    python train_ftir_hdpe.py \
        --val_csv val.csv \
        --model plsr \
        --metrics_out metrics_val_only.json \
        --validate_only \
        --load_model plsr_bundle.joblib \
        --eval_on val
"""

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import r2_score, mean_squared_error
import joblib

from parser import parse_args
from model import build_model
from dataset import load_dataset, load_features_and_names
from preprocessing import *
from utils import prepare_experiment_dir


# =========================
# Model bundle (model + preprocessing)
# =========================

class ModelBundle:
    """
    Container for model + preprocessing + metadata.

    This is what is saved to disk instead of just the raw sklearn model, so
    that validation can use *only* validation data while still applying the
    same training-derived preprocessing.
    """
    def __init__(
        self,
        model,
        preprocessors,
        wn_start=None,
        wn_end=None,
        model_name=None,
        preprocess_names=None,
        feature_len=None,
    ):
        self.model = model
        self.preprocessors = preprocessors or []
        self.wn_start = wn_start
        self.wn_end = wn_end
        self.model_name = model_name
        self.preprocess_names = preprocess_names or []
        self.feature_len = feature_len

# =========================
# Training & evaluation
# =========================

def validate_model(
    model,
    X_train=None,
    y_train=None,
    X_val=None,
    y_val=None,
):
    """
    Compute metrics for whichever splits are provided.

    You can provide:
        - train only (X_train, y_train)
        - val only   (X_val, y_val)
        - both

    Returns a dict with optional 'train' and 'val' keys.
    """
    metrics = {}

    if X_train is not None and y_train is not None:
        y_pred_train = np.ravel(model.predict(X_train))
        metrics["train"] = {
            "r2": float(r2_score(y_train, y_pred_train)),
            "rmse": float(np.sqrt(mean_squared_error(y_train, y_pred_train))),
        }

    if X_val is not None and y_val is not None:
        y_pred_val = np.ravel(model.predict(X_val))
        metrics["val"] = {
            "r2": float(r2_score(y_val, y_pred_val)),
            "rmse": float(np.sqrt(mean_squared_error(y_val, y_pred_val))),
        }

    if not metrics:
        raise ValueError(
            "No data provided to validate_model. "
            "Pass (X_train, y_train) and/or (X_val, y_val)."
        )

    return metrics


def train_and_evaluate(
    model,
    X_train,
    y_train,
    X_val=None,
    y_val=None,
    do_validation=True,
    eval_on="both",
):
    """
    Fit the model on training data and optionally compute metrics.

    eval_on:
        - "both"  : compute train and validation metrics
        - "train" : compute metrics on training data only
        - "val"   : compute metrics on validation data only
    """
    model.fit(X_train, y_train)

    if not do_validation:
        return model, None

    eval_on = (eval_on or "both").lower()
    kwargs = {}

    if eval_on in ("both", "train"):
        kwargs["X_train"] = X_train
        kwargs["y_train"] = y_train

    if eval_on in ("both", "val"):
        if X_val is None or y_val is None:
            raise ValueError(
                "X_val and y_val must be provided to evaluate on validation data."
            )
        kwargs["X_val"] = X_val
        kwargs["y_val"] = y_val

    metrics = validate_model(model, **kwargs)
    return model, metrics


def validate_saved_model(
    model_path,
    train_csv=None,
    val_csv=None,
    wn_start=None,
    wn_end=None,
    eval_on="both",
):
    """
    Load a previously saved model bundle and run validation only.

    This function can:
        - eval_on="train": use only training data (requires train_csv)
        - eval_on="val"  : use only validation data (requires val_csv)
        - eval_on="both" : use both (requires both CSVs)

    Training statistics used in preprocessing are loaded from the saved
    bundle, so validation can run with ONLY validation data if desired.
    """
    eval_on = (eval_on or "both").lower()
    if eval_on not in ("train", "val", "both"):
        raise ValueError("eval_on must be one of: 'train', 'val', 'both'.")

    print(f"Loading model bundle from {model_path}")
    bundle = joblib.load(model_path)

    # Support both new-style bundle and older bare-model joblibs.
    if isinstance(bundle, ModelBundle):
        model = bundle.model
        preprocessors = bundle.preprocessors
        bundle_wn_start = bundle.wn_start
        bundle_wn_end = bundle.wn_end

        # If user didn't pass wn_start/wn_end, fall back to training-time values.
        if wn_start is None:
            wn_start = bundle_wn_start
        if wn_end is None:
            wn_end = bundle_wn_end
    else:
        # Backwards-compatible: plain sklearn model without preprocessing
        model = bundle
        preprocessors = []

    X_train = y_train = X_val = y_val = None

    if eval_on in ("both", "train"):
        if train_csv is None:
            raise ValueError(
                "train_csv must be provided when eval_on includes 'train'."
            )
        print("Loading training data for validation...")
        X_train, y_train = load_dataset(
            train_csv,
            wn_start=wn_start,
            wn_end=wn_end,
        )
        if preprocessors:
            X_train = transform_with_preprocessors(X_train, preprocessors)

    if eval_on in ("both", "val"):
        if val_csv is None:
            raise ValueError(
                "val_csv must be provided when eval_on includes 'val'."
            )
        print("Loading validation data for validation...")
        X_val, y_val = load_dataset(
            val_csv,
            wn_start=wn_start,
            wn_end=wn_end,
        )
        if preprocessors:
            X_val = transform_with_preprocessors(X_val, preprocessors)

    print(f"Running validation on split(s): {eval_on}")
    metrics = validate_model(
        model,
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
    )
    return metrics


def save_metrics(metrics, path):
    with open(path, "w") as f:
        json.dump(metrics, f, indent=4)


def predict_and_save_csv(
    model_or_path,
    csv_path,
    out_csv_path,
    wn_start=None,
    wn_end=None,
    file_col="file",
    pred_col="predicted_hdpe",
):
    """
    Load features + names from `csv_path`, run prediction, and save a CSV:

        file,<pred_col>

    Parameters
    ----------
    model_or_path : str or ModelBundle or sklearn model
        - If str: treated as a path to joblib file to load.
        - If ModelBundle: uses bundle.model and bundle.preprocessors.
        - Otherwise: assumed to be a fitted sklearn model.
    csv_path : str
        Input CSV with 'file' and wn_* columns.
    out_csv_path : str
        Where to save the predictions CSV.
    wn_start, wn_end : float, optional
        Wavenumber range. If model_or_path is a ModelBundle and these
        are None, the bundle's wn_start/wn_end are used.
    file_col : str
        Name of the column containing filenames/ids (default "file").
    pred_col : str
        Name of the prediction column in the output CSV.

    Returns
    -------
    df_out : pandas.DataFrame
        DataFrame containing the saved predictions.
    """
    # Load model or bundle
    if isinstance(model_or_path, (str, Path)):
        bundle = joblib.load(model_or_path)
    else:
        bundle = model_or_path

    preprocessors = []
    # If you're using ModelBundle from training time
    if isinstance(bundle, ModelBundle):
        model = bundle.model
        preprocessors = bundle.preprocessors or []
        feature_len = bundle.feature_len
        # Use training-time wn range if not explicitly provided
        if wn_start is None:
            wn_start = bundle.wn_start
        if wn_end is None:
            wn_end = bundle.wn_end
    else:
        # Plain sklearn model
        model = bundle

    # Load X and names
    X, names = load_features_and_names(
        csv_path,
        wn_start=wn_start,
        wn_end=wn_end,
        file_col=file_col,
    )

    # Apply stored preprocessing if available
    if preprocessors:
        X = transform_with_preprocessors(X, preprocessors, feature_len)

    # Predict
    y_pred = np.ravel(model.predict(X))

    # Build and save output DataFrame
    df_out = pd.DataFrame({
        file_col: names,
        pred_col: y_pred,
    })
    df_out.to_csv(out_csv_path, index=False)

    return df_out



# core_hdpe.py convenience

def run_experiment(
    train_csv,
    val_csv=None,
    model_name="svr",
    preprocess_list=None,
    wn_start=None,
    wn_end=None,
    do_validation=True,
    eval_on="both",
):
    """
    Convenience function for programmatic use.

    Train a model and optionally run validation, returning the metrics dict
    (or None if validation is skipped).

    eval_on:
        - "both"  : train+val metrics (requires val_csv)
        - "train" : training metrics only
        - "val"   : validation metrics only (requires val_csv)
    """
    if preprocess_list is None:
        preprocess_list = []

    print("Loading training data...")
    X_train, y_train = load_dataset(
        train_csv,
        wn_start=wn_start,
        wn_end=wn_end,
    )

    eval_on = (eval_on or "both").lower()
    X_val = y_val = None
    if eval_on in ("both", "val"):
        if val_csv is None:
            raise ValueError(
                "val_csv must be provided when eval_on is 'val' or 'both' "
                "in run_experiment."
            )
        print("Loading validation data...")
        X_val, y_val = load_dataset(
            val_csv,
            wn_start=wn_start,
            wn_end=wn_end,
        )

    if preprocess_list:
        print(f"Applying preprocessing steps: {preprocess_list}")
        X_train, X_val, _ = apply_preprocessing(
            X_train,
            X_val,
            preprocess_list,
            return_preprocessors=True,
        )
        print("Preprocessing done.")

    model = build_model(model_name, X_train, y_train)
    model, metrics = train_and_evaluate(
        model,
        X_train,
        y_train,
        X_val=X_val,
        y_val=y_val,
        do_validation=do_validation,
        eval_on=eval_on,
    )
    return metrics


def main():
    args = parse_args()
    # -------------------------
    # Prediction-only mode
    # -------------------------
    
    if args.predict:
        model_path = Path(args.load_model)
        out_csv_path = os.path.join(model_path.parent, os.path.basename(args.val_csv))
        predict_and_save_csv(model_or_path=model_path,
                                      csv_path=args.val_csv,
                                      out_csv_path=out_csv_path,
                                      file_col="file",
                                      pred_col="predicted_hdpe",
                                      )
        return
  
    # -------------------------
    # Validation-only mode
    # -------------------------
    args.exp_name, exp_dir = prepare_experiment_dir("./runs", args.exp_name)
    

    if args.validate_only:
        if args.load_model is None:
            raise ValueError(
                "--validate_only was set but no --load_model path was provided."
            )

        metrics = validate_saved_model(
            model_path=args.load_model,
            train_csv=args.train_csv,
            val_csv=args.val_csv,
            wn_start=args.wn_start,
            wn_end=args.wn_end,
            eval_on=args.eval_on,
        )

        print("Validation-only results:")
        print(json.dumps(metrics, indent=4))

        metrics_path = args.metrics_out
        save_metrics(metrics, metrics_path)
        print(f"Metrics saved to: {os.path.abspath(metrics_path)}")
        return

    # -------------------------
    # Normal training mode
    # -------------------------
    if args.train_csv is None:
        raise ValueError(
            "Training mode requires --train_csv. "
            "Use --validate_only for validation-only runs."
        )

    print("Loading training data...")
    X_train, y_train = load_dataset(
        args.train_csv,
        wn_start=args.wn_start,
        wn_end=args.wn_end,
    )

    eval_on = (args.eval_on or "both").lower()

    X_val = y_val = None
    if eval_on in ("both", "val"):
        if args.val_csv is None:
            raise ValueError(
                "--val_csv is required when eval_on is 'val' or 'both' "
                "in training mode."
            )
        print("Loading validation data...")
        X_val, y_val = load_dataset(
            args.val_csv,
            wn_start=args.wn_start,
            wn_end=args.wn_end,
        )
        print(f"Train shape: X={X_train.shape}, y={y_train.shape}")
        print(f"Val shape:   X={X_val.shape}, y={y_val.shape}")
    else:
        print(f"Train shape: X={X_train.shape}, y={y_train.shape}")
        print("No validation data used during training (eval_on='train').")

    preprocessors = []

    if args.preprocess:
        if X_val is not None:
            print(f"Applying preprocessing steps: {args.preprocess} "
                  "(fit on train, apply to train & val)")
        else:
            print(f"Applying preprocessing steps: {args.preprocess} "
                  "(fit on train, apply to train only)")

        X_train, X_val, preprocessors = apply_preprocessing(
            X_train,
            X_val,
            args.preprocess,
            return_preprocessors=True,
        )
        print("Preprocessing done.")
    else:
        print("No preprocessing applied.")

    print(f"Building model: {args.model}")
    model = build_model(args.model, X_train, y_train)

    do_validation = not args.no_validation
    if do_validation:
        print(f"Training and evaluating (eval_on='{eval_on}')...")
    else:
        print("Training (validation skipped)...")

    model, metrics = train_and_evaluate(
        model,
        X_train,
        y_train,
        X_val=X_val,
        y_val=y_val,
        do_validation=do_validation,
        eval_on=eval_on,
    )


    metrics_path = os.path.join("./runs", args.exp_name, args.metrics_out)
    if metrics is not None:
        print("Results:")
        print(json.dumps(metrics, indent=4))
        save_metrics(metrics, metrics_path)
        print(f"Metrics saved to: {os.path.abspath(metrics_path)}")
    else:
        print("No metrics computed because validation was skipped.")

    # Optionally save the trained model bundle
    if args.save_model is not None:
        bundle = ModelBundle(
            model=model,
            preprocessors=preprocessors,
            wn_start=args.wn_start,
            wn_end=args.wn_end,
            model_name=args.model,
            preprocess_names=args.preprocess,
            feature_len=X_train.shape[1]
        )
        joblib.dump(bundle, os.path.join("./runs", args.exp_name, args.save_model))
        save_path = os.path.abspath(os.path.join("./runs", args.exp_name, args.save_model))
        print(f"Model bundle saved to: {save_path}")


if __name__ == "__main__":
    main()
