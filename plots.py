import re
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def plot_ftir_rows(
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

        plt.figure(figsize=(9, 4.5))
        plt.plot(x_plot, y_plot, linewidth=1.0)
        plt.xlabel("Wavenumber (cm⁻¹)")
        plt.ylabel("Intensity")
        plt.title(base)
        if invert_x:
            plt.gca().invert_xaxis()
        plt.tight_layout()

        out_path = out_dir / f"{base}.{img_ext.lstrip('.')}"
        plt.savefig(out_path, dpi=200)
        plt.close()


if __name__ == "__main__":
    # Example usage:
    plot_ftir_rows("results/processed_spectra.csv", out_dir="results/processed_plots_650", invert_x=False)
