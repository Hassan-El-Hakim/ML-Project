"""Linear Regression: baseline, initial alternatives, and expanded preprocessing grid.

Place this file in notebooks/models/regression/.
Run from the project root:
    python -m notebooks.models.regression.train_linear_regression
"""

import argparse
from itertools import product
from pathlib import Path

from sklearn.linear_model import LinearRegression

from notebooks.regression_training import run_experiments, evaluate_final_test


# One preprocessing change (or one dependent group of settings) per trial.
# The default configuration is automatically evaluated first.
TRIALS = [
    ("duplicates_drop", {"duplicate_strategy": "drop"}),
    ("duplicates_weighted", {"duplicate_strategy": "weighted"}),
    ("remove_zero_nights", {"remove_zero_nights": True}),
    ("outliers_iqr", {"outlier_strategy": "iqr"}),
    ("outliers_percentile", {"outlier_strategy": "percentile"}),
    ("outliers_manual_500", {"outlier_strategy": "manual", "manual_limits": {"ADR": (0, 500)}}),
    ("target_log", {"target_transform": "log"}),
    ("dates_original", {"date_strategy": "original"}),
    ("dates_combined", {"date_strategy": "combined"}),
    ("dates_both", {"date_strategy": "both"}),
    ("guests_combined", {"guest_strategy": "combined"}),
    ("nights_combined", {"stay_strategy": "combined"}),
    ("with_history", {"history_strategy": "with_history"}),
    ("lead_time_log", {"lead_time_strategy": "log"}),
    ("lead_time_bins", {"lead_time_strategy": "binning"}),
    ("top6_categories", {"country_threshold": 6, "agent_threshold": 6}),
    ("encoding_frequency", {"default_encoding": "frequency"}),
    ("encoding_target", {"default_encoding": "target"}),
    ("no_scaling", {"scaling_strategy": "none"}),
]


# The five pairwise combinations from our completed initial experiment.
# We keep them explicitly so expanding the grid does not change that earlier search.
INITIAL_COMBINATIONS = [
    ("dates_original + duplicates_weighted", {
        "date_strategy": "original", "duplicate_strategy": "weighted"
    }),
    ("dates_original + no_scaling", {
        "date_strategy": "original", "scaling_strategy": "none"
    }),
    ("dates_both + duplicates_weighted", {
        "date_strategy": "both", "duplicate_strategy": "weighted"
    }),
    ("dates_both + no_scaling", {
        "date_strategy": "both", "scaling_strategy": "none"
    }),
    ("duplicates_weighted + no_scaling", {
        "duplicate_strategy": "weighted", "scaling_strategy": "none"
    }),
]

# Start the expanded search from the best configuration we found on H2.
FEATURE_GRID_BASE = {
    "date_strategy": "original",
    "duplicate_strategy": "weighted",
}

# Try every possible combination of these six feature-engineering parameters.
FEATURE_SEARCH_SPACE = {
    "keep_company": [False, True],
    "keep_distribution_channel": [True, False],
    "deposit_strategy": ["categorical", "binary", "drop"],
    "waiting_list_strategy": ["drop", "numerical", "binary"],
    "parking_strategy": ["binary", "numerical", "drop"],
    "special_requests_strategy": ["numerical", "binary", "drop"],
}


def build_trials(include_expanded=True):
    # Copy the initial lists so we do not modify the original configuration lists.
    trials = TRIALS + INITIAL_COMBINATIONS

    if include_expanded:
        for number, values in enumerate(product(*FEATURE_SEARCH_SPACE.values()), start=1):
            # Connect parameter names with the selected values.
            config = FEATURE_GRID_BASE.copy()
            config.update(dict(zip(FEATURE_SEARCH_SPACE.keys(), values)))
            trials.append((f"feature_grid_{number:03d}", config))

    return trials


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-only", action="store_true",
                        help="Run only default Linear Regression to check the framework.")
    parser.add_argument("--initial-only", action="store_true",
                        help="Run only the original 25 experiments.")
    parser.add_argument("--data-path", type=Path,
                        help="Optional alternative H2.csv path.")
    parser.add_argument("--final-test", type=Path, metavar="BUNDLE",
                        help="Only after selection is complete: evaluate this winning bundle.")
    args = parser.parse_args()

    if args.final_test:
        evaluate_final_test(args.final_test)
        return

    base_config = {
        "split_strategy": "grouped",
        "train_size": 0.70,
        "validation_size": 0.15,
        "test_size": 0.15,
        "random_state": 42,
    }
    if args.data_path:
        base_config["data_path"] = args.data_path

    if args.baseline_only:
        trials = []
    else:
        trials = build_trials(include_expanded=not args.initial_only)

    # Output path is independent of PyCharm's current working directory.
    output_dir = Path(__file__).resolve().parent / "Results" / "Linear_Regression"
    run_experiments(
        estimator=LinearRegression(),
        trials=trials,
        output_dir=output_dir,
        base_config=base_config,
        combine_top=0,  # All desired combinations are explicitly included above.
    )


if __name__ == "__main__":
    main()
