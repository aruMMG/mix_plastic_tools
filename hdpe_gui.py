# hdpe_gui.py
import tkinter as tk
from tkinter import filedialog, ttk, messagebox

from core_hdpe import run_experiment, AVAILABLE_PREPROCESSING


def main():
    root = tk.Tk()
    root.title("HDPE/LDPE FTIR Model Tester")
    root.geometry("600x300")

    # --- State variables ---
    train_path_var = tk.StringVar()
    val_path_var = tk.StringVar()
    model_var = tk.StringVar(value="plsr")
    preprocess_vars = {
        name: tk.BooleanVar(value=False) for name in AVAILABLE_PREPROCESSING.keys()
    }

    # --- Callbacks ---

    def browse_train():
        path = filedialog.askopenfilename(
            title="Select training CSV",
            filetypes=[("CSV files", "*.csv"), ("All files", "*.*")]
        )
        if path:
            train_path_var.set(path)

    def browse_val():
        path = filedialog.askopenfilename(
            title="Select validation CSV",
            filetypes=[("CSV files", "*.csv"), ("All files", "*.*")]
        )
        if path:
            val_path_var.set(path)

    def on_run():
        train_path = train_path_var.get()
        val_path = val_path_var.get()
        model_name = model_var.get()
        preprocess_list = [
            name for name, var in preprocess_vars.items() if var.get()
        ]

        if not train_path or not val_path:
            messagebox.showerror(
                "Missing files",
                "Please select both training and validation CSV files."
            )
            return

        try:
            metrics = run_experiment(
                train_csv=train_path,
                val_csv=val_path,
                model_name=model_name,
                preprocess_list=preprocess_list,
            )
        except Exception as e:
            messagebox.showerror(
                "Error during experiment",
                f"Something went wrong:\n\n{e}"
            )
            return

        msg = (
            "Training:\n"
            f"  R²   = {metrics['train']['r2']:.3f}\n"
            f"  RMSE = {metrics['train']['rmse']:.2f}\n\n"
            "Validation:\n"
            f"  R²   = {metrics['val']['r2']:.3f}\n"
            f"  RMSE = {metrics['val']['rmse']:.2f}\n"
        )

        messagebox.showinfo("Results", msg)

    # --- Layout ---

    # Top frame for file selection
    file_frame = ttk.Frame(root, padding=10)
    file_frame.pack(fill="x")

    # Training file
    ttk.Label(file_frame, text="Training CSV:").grid(row=0, column=0, sticky="w")
    ttk.Entry(file_frame, textvariable=train_path_var, width=50).grid(
        row=0, column=1, sticky="we", padx=5
    )
    ttk.Button(file_frame, text="Browse...", command=browse_train).grid(
        row=0, column=2, padx=5
    )

    # Validation file
    ttk.Label(file_frame, text="Validation CSV:").grid(row=1, column=0, sticky="w")
    ttk.Entry(file_frame, textvariable=val_path_var, width=50).grid(
        row=1, column=1, sticky="we", padx=5
    )
    ttk.Button(file_frame, text="Browse...", command=browse_val).grid(
        row=1, column=2, padx=5
    )

    file_frame.columnconfigure(1, weight=1)

    # Middle frame for model + preprocessing
    mid_frame = ttk.Frame(root, padding=10)
    mid_frame.pack(fill="x")

    # Model selection
    ttk.Label(mid_frame, text="Model:").grid(row=0, column=0, sticky="w")
    model_box = ttk.Combobox(
        mid_frame,
        textvariable=model_var,
        values=["plsr", "pcr", "svr", "ridge", "lasso", "rf", "gbrt"],
        state="readonly",
        width=15,
    )
    model_box.grid(row=0, column=1, sticky="w", padx=5)

    # Preprocessing checkboxes
    ttk.Label(mid_frame, text="Preprocessing:").grid(row=1, column=0, sticky="nw")
    pp_frame = ttk.Frame(mid_frame)
    pp_frame.grid(row=1, column=1, sticky="w", padx=5)

    col = 0
    row = 0
    for name, var in preprocess_vars.items():
        cb = ttk.Checkbutton(pp_frame, text=name, variable=var)
        cb.grid(row=row, column=col, sticky="w", padx=2, pady=2)
        col += 1

    # Bottom frame for Run button
    bottom_frame = ttk.Frame(root, padding=10)
    bottom_frame.pack(fill="x")

    run_button = ttk.Button(bottom_frame, text="Run experiment", command=on_run)
    run_button.pack(side="right")

    root.mainloop()


if __name__ == "__main__":
    main()
