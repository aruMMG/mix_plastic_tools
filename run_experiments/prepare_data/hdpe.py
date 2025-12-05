#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
FTIR batch pre-processing GUI tool for mixed HDPE/LDPE spectra.

Technician workflow:
--------------------
1. Start program (or double-click EXE).
2. Click "Browse..." to choose INPUT folder (CSV spectra).
3. (Optional) Click "Browse..." to choose OUTPUT folder
   (otherwise '<input>/results' is used).
4. Adjust options (smoothing, baseline, etc.) if needed.
5. Click "Run processing".

Outputs in the output folder:
-----------------------------
- spectra_raw.csv
- processed_spectra.csv
- spectra_overview.png
- spectra_overview_raw.png
- (optional extra plots if 'plots.plot_ftir_rows' is available)
"""

import os
import re
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.linalg import spsolve
from scipy.signal import savgol_filter
import matplotlib.pyplot as plt

# ----- Optional custom plotting module -----
try:
    from plots import plot_ftir_rows  # type: ignore
except ImportError:
    plot_ftir_rows = None

# ----- Tkinter GUI imports -----
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from tkinter.scrolledtext import ScrolledText

warnings.filterwarnings("ignore", category=UserWarning)
plt.rcParams["figure.dpi"] = 140


# -----------------------------
# File name parsing
# -----------------------------
FN_PATTERNS = [
    # exp04_70%HDPE_30%LDPE01.CSV
    re.compile(
        r'(?i)exp(?P<exp>\d+).*?_(?P<hdpe>\d+)\s*%?\s*HDPE[_-](?P<ldpe>\d+)\s*%?\s*LDPE(?P<rep>\d+)\.csv$'
    ),
    # exp01_100%HDPE01.CSV   (inferred LDPE = 0)
    re.compile(
        r'(?i)exp(?P<exp>\d+).*?_(?P<hdpe>\d+)\s*%?\s*HDPE(?P<rep>\d+)\.csv$'
    ),
    # exp02_100%LDPE01.CSV   (inferred HDPE = 0)
    re.compile(
        r'(?i)exp(?P<exp>\d+).*?_(?P<ldpe>\d+)\s*%?\s*LDPE(?P<rep>\d+)\.csv$'
    ),
]

def parse_filename_no_label(path: Path):
    """
    Extract file name.

    Expected patterns include (case-insensitive):
        exp04_70%HDPE_30%LDPE01.csv
        exp01_100%HDPE01.csv        (LDPE inferred as 0%)
        exp02_100%LDPE01.csv        (HDPE inferred as 0%)
    """
    name = path.name
    for pat in FN_PATTERNS:
        m = pat.search(name)
        if m:
            gd = m.groupdict()
            exp = int(gd.get("exp"))
            hdpe = gd.get("hdpe")
            ldpe = gd.get("ldpe")
            rep = int(gd.get("rep"))

            if hdpe is None and ldpe is None:
                raise ValueError(f"Could not infer HDPE/LDPE from {name}")

            if hdpe is None:
                ldpe = int(ldpe)
                hdpe = 100 - ldpe
            elif ldpe is None:
                hdpe = int(hdpe)
                ldpe = 100 - hdpe
            else:
                hdpe = int(hdpe)
                ldpe = int(ldpe)

            if hdpe + ldpe != 100:
                raise ValueError(f"HDPE% + LDPE% != 100 in file name: {name}")

            return dict(exp=exp, hdpe=hdpe, ldpe=ldpe, replicate=rep)

    raise ValueError(f"Could not parse composition from filename: {name}")



def parse_filename(path: Path):
    """
    Extract experiment, HDPE%, LDPE%, and replicate number from a file name.

    Expected patterns include (case-insensitive):
        exp04_70%HDPE_30%LDPE01.csv
        exp01_100%HDPE01.csv        (LDPE inferred as 0%)
        exp02_100%LDPE01.csv        (HDPE inferred as 0%)
    """
    name = path.name
    for pat in FN_PATTERNS:
        m = pat.search(name)
        if m:
            gd = m.groupdict()
            exp = int(gd.get("exp"))
            hdpe = gd.get("hdpe")
            ldpe = gd.get("ldpe")
            rep = int(gd.get("rep"))

            if hdpe is None and ldpe is None:
                raise ValueError(f"Could not infer HDPE/LDPE from {name}")

            if hdpe is None:
                ldpe = int(ldpe)
                hdpe = 100 - ldpe
            elif ldpe is None:
                hdpe = int(hdpe)
                ldpe = 100 - hdpe
            else:
                hdpe = int(hdpe)
                ldpe = int(ldpe)

            if hdpe + ldpe != 100:
                raise ValueError(f"HDPE% + LDPE% != 100 in file name: {name}")

            return dict(exp=exp, hdpe=hdpe, ldpe=ldpe, replicate=rep)

    raise ValueError(f"Could not parse composition from filename: {name}")


# -----------------------------
# Robust CSV reader
# -----------------------------
def read_spectrum_csv(path: Path):
    """
    Read a two-column CSV spectrum file (wavenumber, intensity).

    - Ignores comment lines starting with '#'.
    - Converts first two columns to numeric.
    - Drops non-numeric rows.
    - Sorts by wavenumber and removes duplicate wavenumbers.
    """
    try:
        df = pd.read_csv(
            path,
            header=None,
            comment="#",
            engine="python",
            on_bad_lines="skip",
        )
    except Exception as e:
        raise ValueError(f"pandas could not read CSV: {e}")

    if df.shape[1] < 2:
        raise ValueError("Expected at least 2 columns (wavenumber, intensity).")

    wn = pd.to_numeric(df.iloc[:, 0], errors="coerce").to_numpy(dtype=float)
    y = pd.to_numeric(df.iloc[:, 1], errors="coerce").to_numpy(dtype=float)

    mask = np.isfinite(wn) & np.isfinite(y)
    wn = wn[mask]
    y = y[mask]

    if wn.size == 0:
        raise ValueError("No valid numeric data found in first two columns.")

    # Sort by wavenumber ascending
    order = np.argsort(wn)
    wn = wn[order]
    y = y[order]

    # Remove duplicate wavenumbers
    unique_mask = np.ones_like(wn, dtype=bool)
    unique_mask[1:] = wn[1:] != wn[:-1]
    wn = wn[unique_mask]
    y = y[unique_mask]

    return wn, y


# -----------------------------
# Baseline & preprocessing
# -----------------------------
def asls_baseline(y, lam=1e5, p=0.001, niter=50):
    """
    Asymmetric Least Squares (AsLS) baseline correction.
    """
    y = np.asarray(y, dtype=float)
    L = y.size
    if L < 3:
        return np.zeros_like(y)

    D = sparse.diags([1, -2, 1], [0, 1, 2], shape=(L - 2, L))
    DT_D = D.T @ D

    w = np.ones(L)
    z = np.zeros(L)
    for _ in range(niter):
        W = sparse.diags(w, 0, shape=(L, L))
        Z = W + lam * DT_D
        z = spsolve(Z, w * y)
        w = p * (y > z) + (1 - p) * (y < z)

    return z


def preprocess(
    y,
    smooth=True,
    sw=15,
    sp=3,
    baseline=True,
    lam=1e6,
    p=0.001,
    norm="vector",
):
    """
    Pre-process a single 1D spectrum.
    """
    y_proc = np.asarray(y, dtype=float).copy()

    # Smoothing
    if smooth and y_proc.size >= 3:
        sw = int(sw)
        sp = int(sp)
        if sw % 2 == 0:
            sw += 1
        if sw >= y_proc.size:
            sw = max(3, min(y_proc.size - (1 - y_proc.size % 2), 101))  # odd and < len
        if 3 <= sw < y_proc.size and sp < sw:
            y_proc = savgol_filter(
                y_proc, window_length=sw, polyorder=sp, mode="interp"
            )

    # Baseline
    if baseline and y_proc.size >= 3:
        b = asls_baseline(y_proc, lam=lam, p=p)
        y_proc = y_proc - b

    # Normalization (optional at this stage; we'll usually normalize after interpolation)
    if norm == "vector":
        denom = np.linalg.norm(y_proc)
        if denom > 0:
            y_proc = y_proc / denom
    elif norm == "snv":
        y_proc = (y_proc - np.mean(y_proc)) / (np.std(y_proc) + 1e-12)

    return y_proc


# -----------------------------
# Grid building & interpolation
# -----------------------------
def estimate_common_grid(wn_list):
    """
    Estimate a common wavenumber grid overlapping all spectra.
    """
    min_wn = max(wn.min() for wn in wn_list)
    max_wn = min(wn.max() for wn in wn_list)
    if min_wn >= max_wn:
        # Fallback: just use first file's grid
        return wn_list[0].copy()

    steps = []
    for wn in wn_list:
        d = np.diff(wn)
        d = d[np.isfinite(d) & (d > 1e-9)]
        if d.size:
            steps.append(np.median(d))
    step = np.median(steps) if steps else 1.0

    npts = int(np.floor((max_wn - min_wn) / step)) + 1
    grid = np.linspace(min_wn, max_wn, npts)
    return grid


def interp_to_grid(wn, y, grid):
    """
    Interpolate spectrum y(wn) onto a common grid.
    """
    return np.interp(grid, wn, y)


# -----------------------------
# Visualization helpers
# -----------------------------
def save_mean_spectra_plot(grid, X, meta, out_path, title_suffix=""):
    """
    Save a plot of mean spectra grouped by LDPE%.
    """
    plt.figure(figsize=(8, 5))
    for ldpe in sorted(meta["ldpe"].unique()):
        idx = meta["ldpe"] == ldpe
        if idx.sum() == 0:
            continue
        mean_spec = X[idx].mean(axis=0)
        plt.plot(grid, mean_spec, label=f"{ldpe}% LDPE")

    plt.gca().invert_xaxis()  # FTIR convention: high -> low wavenumber
    plt.xlabel("Wavenumber (cm⁻¹)")
    plt.ylabel("Intensity (a.u.)")
    title = "Mean spectra by composition"
    if title_suffix:
        title += f" ({title_suffix})"
    plt.title(title)
    plt.legend(ncols=3, fontsize=8)
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close()


# -----------------------------
# Core processing pipeline
# -----------------------------
def run_pipeline(
    data_dir: Path,
    out_dir: Path,
    smooth: bool = True,
    sw: int = 15,
    sp: int = 3,
    baseline: bool = True,
    lam: float = 1e5,
    p: float = 0.001,
    norm: str = "vector",
    log=None,
):
    """
    Main processing routine.

    log: callable that takes a string. If None, prints to stdout.
    """
    if log is None:
        log = print

    if not data_dir.is_dir():
        raise FileNotFoundError(f"Data directory does not exist: {data_dir}")

    out_dir.mkdir(parents=True, exist_ok=True)

    files = sorted(list(data_dir.glob("*.csv")) + list(data_dir.glob("*.CSV")))
    if not files:
        raise FileNotFoundError(f"No CSV files found in {data_dir}")

    log(f"Found {len(files)} CSV files in {data_dir}")

    records = []
    wn_list = []
    y_list = []
    meta = {}
    for i, fp in enumerate(files, start=1):
        log(f"[{i}/{len(files)}] Reading {fp.name} ...")
        
        if args.label:
            try:
                meta = parse_filename(fp)
            except Exception as e:
                log(f"  [WARN] Skipping file (name not recognised): {e}")
                continue
        try:
            wn, y = read_spectrum_csv(fp)
        except Exception as e:
            log(f"  [WARN] Skipping file (read error): {fp.name}: {e}")
            continue

        records.append({**meta, "file": fp.name})
        wn_list.append(wn)
        y_list.append(y)

    if not records:
        raise RuntimeError(
            "No valid spectra after parsing/reading. Check file names and format."
        )

    meta = pd.DataFrame.from_records(records)

    # Common grid
    grid = estimate_common_grid(wn_list)
    log(
        f"Common grid: {grid.size} points from {grid.min():.2f} to {grid.max():.2f} cm⁻¹"
    )

    # Preprocess + interpolate
    X_raw_on_grid = []
    X_proc_on_grid = []
    for wn, y in zip(wn_list, y_list):
        y_proc = preprocess(
            y=y,
            smooth=smooth,
            sw=sw,
            sp=sp,
            baseline=baseline,
            lam=lam,
            p=p,
            norm="none",  # normalize AFTER interpolation
        )
        y_proc_interp = interp_to_grid(wn, y_proc, grid)
        y_raw_interp = interp_to_grid(wn, y, grid)

        # Final normalization (if requested)
        if norm == "vector":
            denom = np.linalg.norm(y_proc_interp)
            if denom > 0:
                y_proc_interp = y_proc_interp / denom
        elif norm == "snv":
            y_proc_interp = (y_proc_interp - y_proc_interp.mean()) / (
                y_proc_interp.std() + 1e-12
            )

        X_raw_on_grid.append(y_raw_interp)
        X_proc_on_grid.append(y_proc_interp)

    X_raw_on_grid = np.vstack(X_raw_on_grid)
    X_proc_on_grid = np.vstack(X_proc_on_grid)
    meta = meta.reset_index(drop=True)

    col_names = [f"wn_{w:.2f}" for w in grid]
    df_raw = pd.DataFrame(X_raw_on_grid, columns=col_names)
    df_proc = pd.DataFrame(X_proc_on_grid, columns=col_names)
    df_meta = meta.copy()
    df_meta["path"] = meta["file"]

    out_raw = pd.concat([df_meta, df_raw], axis=1)
    out_proc = pd.concat([df_meta, df_proc], axis=1)

    raw_path = out_dir / "spectra_raw.csv"
    proc_path = out_dir / "processed_spectra.csv"
    out_raw.to_csv(raw_path, index=False)
    out_proc.to_csv(proc_path, index=False)

    log(f"Saved raw spectra to:      {raw_path}")
    log(f"Saved processed spectra to:{proc_path}")

    # Overview plots
    if args.label:
        save_mean_spectra_plot(
            grid, X_proc_on_grid, meta, out_dir / "spectra_overview.png", "processed"
        )
        save_mean_spectra_plot(
            grid, X_raw_on_grid, meta, out_dir / "spectra_overview_raw.png", "raw"
        )

        log(f"Saved overview plots to:   {out_dir}")

    # Optional extra plotting
    if plot_ftir_rows is not None:
        try:
            extra_out = out_dir / "processed_plots"
            extra_out.mkdir(exist_ok=True)
            plot_ftir_rows(
                csv_path=str(proc_path),
                out_dir=str(extra_out),
            )
            log(f"Additional plots saved to:{extra_out}")
        except Exception as e:
            log(f"[WARN] plot_ftir_rows failed: {e}")
    else:
        log("Note: 'plots.plot_ftir_rows' not available; skipping extra plots.")

    return len(records)




 
def main(args):
    n = run_pipeline(
        data_dir=Path(args.data_dir),
        out_dir=Path(args.out_dir),
        smooth=args.smooth,
        baseline=args.baseline,
        norm=args.norm,
    )


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(
        description="Train ML models to predict HDPE% from FTIR spectra."
    )

    parser.add_argument(
        "--data_dir",
        default="/home/singh_a_WMGDS.WMG.WARWICK.AC.UK/wmg/mix_plastic/data/03Nov2025/",
        # required=True,
        help=(
            "Path to CSV files. "
        )
    )
    parser.add_argument(
        "--label",
        default=True,
        # action="store_true",
        help=(
            "Path to CSV files. "
        )
    )
    parser.add_argument(
        "--out_dir",
        default="/home/singh_a_WMGDS.WMG.WARWICK.AC.UK/wmg/mix_plastic/data/03Nov2025/",
        # required=True,
        help=(
            "Path to save the CSV files. "
        )
    )
    parser.add_argument(
        "--norm",
        default="vector",
        help=(
            "values can be on of [vector, snv, none]. "
        )
    )
    parser.add_argument(
        "--smooth",
        action="store_true",
        help=(
            "smooth the data using sg"
        )
    )
    parser.add_argument(
        "--baseline",
        action="store_true",
        help=(
            "apply baseline correction"
        )
    )

    args = parser.parse_args()
    main(args)
