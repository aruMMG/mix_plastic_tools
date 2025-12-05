# =========================
# Argument parsing & main
# =========================


import argparse
from preprocessing import AVAILABLE_PREPROCESSING

def parse_args():
    parser = argparse.ArgumentParser(
        description="Train ML models to predict HDPE% from FTIR spectra."
    )

    parser.add_argument(
        "--train_csv",
        required=False,
        help=(
            "Path to CSV file with training data. "
            "Required for training, and for validation when eval_on includes 'train'."
        )
    )
    parser.add_argument(
        "--val_csv",
        # default="./../results/spectra_raw.csv",
        required=False,
        help=(
            "Path to CSV file with validation data. "
            "Required when eval_on includes 'val'."
        )
    )
    parser.add_argument(
        "--exp_name",
        required=False,
        help=(
            "Experiment name, used to save files in the run directory"
        )
    )
    parser.add_argument(
        "--model",
        # default="plsr",
        required=True,
        choices=["plsr", "pcr", "svr", "ridge", "lasso", "rf", "gbrt"],
        help="Model name to train or to reference when validating."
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
        help=(
            "Optional path to save trained model bundle as a joblib file. "
            "Bundle includes model + preprocessing + metadata."
        )
    )
    parser.add_argument(
        "--wn_start",
        type=float,
        default=None,
        help="Optional lower wavenumber limit (inclusive), e.g. 600."
    )
    parser.add_argument(
        "--wn_end",
        type=float,
        default=None,
        help="Optional upper wavenumber limit (inclusive), e.g. 3000."
    )
    parser.add_argument(
        "--no_validation",
        action="store_true",
        help="Train the model but skip metric computation entirely."
    )
    parser.add_argument(
        "--validate_only",
        action="store_true",
        help=(
            "If set, do not train a model; instead load an existing model "
            "bundle from --load_model and run validation only."
        )
    )
    parser.add_argument(
        "--predict",
        # default=True,
        action="store_true",
        help=(
            "If set, predict y raw value no metrix calculation "
            "bundle from --load_model and run validation only."
        )
    )
    parser.add_argument(
        "--load_model",
        # default="./runs/plsr_snv_scale1/plsr_bundle.joblib",
        default=None,
        help="Path to a saved model bundle (.joblib) to load when using --validate_only."
    )
    parser.add_argument(
        "--eval_on",
        choices=["train", "val", "both"],
        default="both",
        help=(
            "Which split(s) to evaluate on when computing metrics:\n"
            "  train : training data only\n"
            "  val   : validation data only\n"
            "  both  : train and validation (default)"
        )
    )

    return parser.parse_args()