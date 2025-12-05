# =========================
# Preprocessing components
# =========================

import numpy as np
from sklearn.preprocessing import StandardScaler
from utils import pad_or_chop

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


def apply_preprocessing(X_train, X_val=None, preprocess_names=None,
                        return_preprocessors=False):
    """
    Fit preprocessors on X_train and apply to X_train (and X_val if provided).

    If return_preprocessors is True, also returns the fitted preprocessors list
    so that they can be saved and reused later (e.g. for validation-only runs).
    """
    if preprocess_names is None:
        preprocess_names = []
    preprocessors = build_preprocessors(preprocess_names)

    X_train_proc = np.asarray(X_train, dtype=float)
    X_val_proc = None if X_val is None else np.asarray(X_val, dtype=float)

    for preproc in preprocessors:
        preproc.fit(X_train_proc)
        X_train_proc = preproc.transform(X_train_proc)
        if X_val_proc is not None:
            X_val_proc = preproc.transform(X_val_proc)

    if return_preprocessors:
        return X_train_proc, X_val_proc, preprocessors
    return X_train_proc, X_val_proc


def transform_with_preprocessors(X, preprocessors, feature_len=None):
    """
    Apply an already-fitted list of preprocessors to X.

    This is what lets us run validation later using ONLY validation data:
    all training-derived parameters (means, std, scaler params) live inside
    the saved preprocessors.
    """
    X_proc = np.asarray(X, dtype=float)
    if feature_len:
        X_proc = pad_or_chop(X_proc, feature_len)
    for preproc in preprocessors:
        X_proc = preproc.transform(X_proc)


    return X_proc
