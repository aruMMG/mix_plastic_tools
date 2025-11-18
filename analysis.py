
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error, confusion_matrix, classification_report
from sklearn.linear_model import LogisticRegression

import re
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import pandas as pd

def save_pca_scatter(grid, X, meta, out_path, n_components=5):
    pipe = Pipeline([
        ("scaler", StandardScaler(with_mean=True, with_std=True)),
        ("pca", PCA(n_components=n_components, random_state=0)),
    ])
    Z = pipe.fit_transform(X)
    pc1, pc2 = Z[:, 0], Z[:, 1]

    plt.figure(figsize=(6, 5))
    sc = plt.scatter(pc1, pc2, c=meta["ldpe"], s=28)
    cb = plt.colorbar(sc)
    cb.set_label("LDPE (%)")
    plt.xlabel("PC1")
    plt.ylabel("PC2")
    plt.title("PCA: PC1 vs PC2 (colored by LDPE%)")
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close()


# -----------------------------
# Modeling
# -----------------------------
def cv_groups(meta, mode="replicate"):
    """
    mode: 'replicate' -> group by replicate index (tests across repeats)
          'composition' -> group by composition (tests on unseen % mix)
    """
    if mode == "replicate":
        return meta["replicate"].astype(int).to_numpy()
    elif mode == "composition":
        return (meta["ldpe"].astype(int)).to_numpy()
    else:
        raise ValueError("grouping mode must be 'replicate' or 'composition'")


def run_pls_regression(X, y, groups, out_txt, out_fig, seed=0):
    # Choose components by grouped CV
    gkf = GroupKFold(n_splits=min(5, len(np.unique(groups))))
    best = dict(score=-np.inf, ncomp=None)
    report_lines = []

    for ncomp in range(2, min(25, X.shape[1] - 1)):
        y_pred_all = np.zeros_like(y, dtype=float)
        for (train_idx, test_idx) in gkf.split(X, y, groups):
            model = Pipeline([
                ("scaler", StandardScaler()),
                ("pls", PLSRegression(n_components=ncomp)),
            ])
            model.fit(X[train_idx], y[train_idx])
            y_pred_all[test_idx] = model.predict(X[test_idx]).ravel()
        r2 = r2_score(y, y_pred_all)
        mae = mean_absolute_error(y, y_pred_all)
        rmse = mean_squared_error(y, y_pred_all)
        report_lines.append(f"ncomp={ncomp:2d} | R2={r2:0.4f}  MAE={mae:0.3f}  RMSE={rmse:0.3f}")
        if r2 > best["score"]:
            best.update(score=r2, ncomp=ncomp, mae=mae, rmse=rmse, y_pred=y_pred_all)

    with open(out_txt, "w") as f:
        f.write("PLS Regression (grouped CV)\n")
        f.write("\n".join(report_lines))
        f.write("\n\nBest:\n")
        f.write(f"n_components={best['ncomp']} | R2={best['score']:.4f} | MAE={best['mae']:.3f} | RMSE={best['rmse']:.3f}\n")

    # Scatter: measured vs predicted
    plt.figure(figsize=(5, 5))
    plt.scatter(y, best["y_pred"], s=20, alpha=0.9)
    lims = [min(y.min(), best["y_pred"].min()), max(y.max(), best["y_pred"].max())]
    plt.plot(lims, lims, ls="--")
    plt.xlabel("Measured LDPE (%)")
    plt.ylabel("Predicted LDPE (%)")
    plt.title(f"PLS (CV, best n={best['ncomp']})")
    plt.tight_layout()
    plt.savefig(out_fig, bbox_inches="tight")
    plt.close()

    return best


def run_classifier(X, y_cls, groups, out_txt, out_fig, seed=0):
    # Multinomial logistic with standardization
    sgkf = StratifiedGroupKFold(n_splits=min(5, len(np.unique(groups))))
    y_true_all, y_pred_all = [], []
    labels = np.unique(y_cls)

    for train_idx, test_idx in sgkf.split(X, y_cls, groups):
        pipe = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=2000, multi_class="multinomial", C=1.0)),
        ])
        pipe.fit(X[train_idx], y_cls[train_idx])
        y_pred = pipe.predict(X[test_idx])
        y_true_all.append(y_cls[test_idx])
        y_pred_all.append(y_pred)

    y_true_all = np.concatenate(y_true_all)
    y_pred_all = np.concatenate(y_pred_all)

    cm = confusion_matrix(y_true_all, y_pred_all, labels=labels)
    report = classification_report(y_true_all, y_pred_all, labels=labels, digits=3, zero_division=0)

    with open(out_txt, "w") as f:
        f.write("Multiclass classification (10% bins of LDPE)\n")
        f.write(report)

    # Plot confusion matrix
    plt.figure(figsize=(6, 5))
    im = plt.imshow(cm, interpolation="nearest", aspect="auto")
    plt.colorbar(im, fraction=0.046)
    plt.xticks(ticks=np.arange(len(labels)), labels=labels, rotation=45)
    plt.yticks(ticks=np.arange(len(labels)), labels=labels)
    plt.xlabel("Predicted LDPE bin (%)")
    plt.ylabel("True LDPE bin (%)")
    plt.title("Confusion Matrix")
    plt.tight_layout()
    plt.savefig(out_fig, bbox_inches="tight")
    plt.close()

    return cm, report

def read_data(
    csv_path: str,
    out_dir: str = "ftir_plots",
    invert_x: bool = False,  # Set True if you prefer FTIR-style decreasing wavenumber (high→low)
    img_ext: str = "png",
):
    """
    Reads a CSV where:
      - column 'file' holds the datapoint name
      - columns named like 'wn_<num>' hold intensities at that wavenumber
    Creates one spectrum image per row and saves it using the 'file' value.
    """
    csv_path = Path(csv_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(csv_path)

    if "file" not in df.columns:
        raise ValueError("CSV must contain a 'file' column.")

    # Find and parse wavenumber columns
    wn_cols = [c for c in df.columns if c.startswith("wn_")]
    if not wn_cols:
        raise ValueError("No wavenumber columns found (expected columns starting with 'wn_').")

    parsed = []
    for c in wn_cols:
        # Prefer strict pattern 'wn_<number>'
        m = re.fullmatch(r"wn_(-?\d+(?:\.\d+)?)", c)
        if m:
            parsed.append((c, float(m.group(1))))
        else:
            # Fallback: try to coerce whatever comes after 'wn_' to a float
            try:
                v = float(c[3:])
                parsed.append((c, v))
            except ValueError:
                # Skip unparseable columns
                pass

    if not parsed:
        raise ValueError("Could not parse any wavenumbers from 'wn_' columns.")

    # Sort columns by numeric wavenumber
    parsed.sort(key=lambda t: t[1])
    cols_sorted = [name for name, _ in parsed]
    x_wn = np.array([wn for _, wn in parsed], dtype=float)

    # Ensure numeric intensities
    df[cols_sorted] = df[cols_sorted].apply(pd.to_numeric, errors="coerce")

    data = None
    for _, row in df.iterrows():
        fname_raw = str(row["file"])
        # Sanitize filename
        base = re.sub(r'[\\/*?:"<>|]+', "_", Path(fname_raw).stem).strip() or "unnamed"

        y = row[cols_sorted].to_numpy(dtype=float)

        # Skip rows that are entirely NaN
        if not np.isfinite(y).any():
            continue

        # Mask missing values to avoid breaks
        mask = np.isfinite(y)
        x_plot = x_wn[mask]
        x_plot = x_plot[416:]
        y_plot = y[mask]
        y_plot = y_plot[416:]
        if data is None:
            data = y_plot
        else:
            np.vstack(data, y_plot)

if __name__=="__main__":

    save_pca_scatter(grid, X, meta, out_dir / "pca_scatter.png")
    # # 7) Modeling
    # rng = np.random.default_rng(args.seed)
    # y_reg = meta["ldpe"].astype(float).to_numpy()
    # y_cls = (np.round(y_reg / 10) * 10).astype(int)  # 0,10,...,100
    # groups = cv_groups(meta, args.grouping)

    # # Regression (PLS)
    # pls_best = run_pls_regression(
    #     X=X, y=y_reg, groups=groups,
    #     out_txt=out_dir / "pls_cv_report.txt",
    #     out_fig=out_dir / "pls_pred_scatter.png",
    #     seed=args.seed
    # )

    # # Classification (multinomial logistic)
    # cm, clf_rep = run_classifier(
    #     X=X, y_cls=y_cls, groups=groups,
    #     out_txt=out_dir / "clf_cv_report.txt",
    #     out_fig=out_dir / "clf_confusion_matrix.png",
    #     seed=args.seed
    # )
    print("  - pca_scatter.png")
    print("  - pls_cv_report.txt, pls_pred_scatter.png")
    print("  - clf_cv_report.txt, clf_confusion_matrix.png")