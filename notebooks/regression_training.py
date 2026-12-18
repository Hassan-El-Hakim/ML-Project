"""Reusable ADR regression experiment runner.

Run configurations on a fixed split, rank on validation RMSE (MAE tie-break),
and retain the winning model plus fitted preprocessing. Final testing is a
separate, explicit operation. Place this file in notebooks/.
"""

import hashlib
import inspect
import itertools
import json
import traceback
from datetime import datetime
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.utils.validation import has_fit_parameter

from . import regression_data_preparation as prep


SPLIT_KEYS = (
    "split_strategy", "train_size", "validation_size", "test_size",
    "random_state", "stratify_bins",
)
DATA_KEYS = {"X_train", "X_validation", "X_test", "y_train",
             "y_train_original", "y_validation", "y_test", "sample_weights"}


def calculate_metrics(y_true, y_pred):
    """Calculate all four project metrics on the original ADR scale."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    if not np.isfinite(y_true).all() or not np.isfinite(y_pred).all():
        raise ValueError("Targets and predictions must be finite.")
    mse = float(mean_squared_error(y_true, y_pred))
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "MSE": mse,
        "RMSE": float(np.sqrt(mse)),
        "R2": float(r2_score(y_true, y_pred)),
    }


def fit_model(estimator, data):
    """Clone a model and use frequency weights when required."""
    model = clone(estimator)
    weights = np.asarray(data["sample_weights"], dtype=float)
    if not np.isfinite(weights).all() or np.any(weights <= 0):
        raise ValueError("Sample weights must be finite and positive.")
    if has_fit_parameter(model, "sample_weight"):
        model.fit(data["X_train"], data["y_train"], sample_weight=weights)
    elif np.all(weights == 1):
        model.fit(data["X_train"], data["y_train"])
    else:
        raise ValueError(
            f"{type(model).__name__} cannot use non-unit sample weights. "
            "Use duplicate_strategy='keep' or 'drop' for this estimator."
        )
    return model


def predict_original_adr(model, X, target_transform):
    """Predict and reverse any training-target transformation."""
    return prep.inverse_transform_target(model.predict(X), target_transform)


def _effective_config(overrides):
    """Resolve every preprocessing default so each experiment is reproducible."""
    bound = inspect.signature(prep.prepare_data).bind(**overrides)
    bound.apply_defaults()
    config = dict(bound.arguments)
    config["data_path"] = str(Path(config["data_path"]).resolve())
    return config


def _sha256(path):
    """Hash a file to detect changes between model selection and final testing."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _json(value):
    return json.dumps(value, sort_keys=True, default=str)


def _write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, default=str), encoding="utf-8")


def _write_results(path, records):
    frame = pd.DataFrame(records)
    frame.to_csv(path, index=False)
    return frame


def _fit_and_score(estimator, config):
    """Train once and score validation only; never evaluate test predictions."""
    start = perf_counter()
    data = prep.prepare_data(**config)
    prep_seconds = perf_counter() - start

    start = perf_counter()
    model = fit_model(estimator, data)
    train_seconds = perf_counter() - start

    start = perf_counter()
    predictions = predict_original_adr(
        model, data["X_validation"], data["target_transform"]
    )
    metrics = calculate_metrics(data["y_validation"], predictions)
    validation_seconds = perf_counter() - start

    # Keep only fitted objects and configuration, not full datasets.
    preprocessing = {key: value for key, value in data.items() if key not in DATA_KEYS}
    info = {
        **metrics,
        "preprocess_seconds": prep_seconds,
        "train_seconds": train_seconds,
        "validation_seconds": validation_seconds,
        "total_seconds": prep_seconds + train_seconds + validation_seconds,
        "train_rows": len(data["X_train"]),
        "validation_rows": len(data["X_validation"]),
        "features": data["X_train"].shape[1],
        "weight_sum": float(np.sum(data["sample_weights"])),
    }
    return model, preprocessing, info


def run_experiments(
    estimator,                 # Unfitted sklearn-compatible regressor.
    trials,                    # Sequence of (name, preprocessing override dict).
    output_dir,                # Parent directory for a fresh run.
    base_config=None,          # Shared preprocessing settings for all trials.
    combine_top=0,             # Top individual alternatives to combine pairwise.
):
    """Evaluate baseline, alternatives, and optional compatible pairwise trials.

    All trials use the same dataset and split settings. Non-baseline failures
    are logged and excluded from selection. The baseline must succeed.
    """
    if combine_top < 0:
        raise ValueError("combine_top must be non-negative.")
    base_config = dict(base_config or {})
    baseline = _effective_config(base_config)
    fixed_keys = ("data_path", *SPLIT_KEYS)
    dataset_hash = _sha256(baseline["data_path"])
    prep_hash = _sha256(prep.__file__)
    run_dir = Path(output_dir) / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    run_dir.mkdir(parents=True, exist_ok=False)
    results_path = run_dir / "validation_results.csv"
    bundle_path = run_dir / "best_model.joblib"
    records, seen, alternatives = [], set(), []
    best_score = None

    _write_json(run_dir / "run_config.json", {
        "model": type(estimator).__name__,
        "model_params": estimator.get_params(deep=True),
        "baseline_config": baseline,
        "selection_metric": "RMSE (MAE tie-break)",
        "dataset_sha256": dataset_hash,
        "preprocessing_sha256": prep_hash,
    })

    def execute(name, overrides, phase):
        nonlocal best_score
        config = _effective_config({**base_config, **overrides})
        if any(config[key] != baseline[key] for key in fixed_keys):
            raise ValueError("Dataset and split settings must remain fixed across trials.")
        key = _json(config)
        if key in seen:
            return None
        seen.add(key)
        row = {
            "trial": len(records) + 1, "name": name, "phase": phase,
            "status": "ok", "config": key, "overrides": _json(overrides),
        }
        start = perf_counter()
        try:
            model, preprocessing, info = _fit_and_score(estimator, config)
            row.update(info)
            score = (info["RMSE"], info["MAE"])
            if best_score is None or score < best_score:
                bundle = {
                    "model": model,
                    "preprocessing": preprocessing,
                    "config": config,
                    "validation_metrics": {k: info[k] for k in ("MAE", "MSE", "RMSE", "R2")},
                    "trial_name": name,
                    "dataset_sha256": dataset_hash,
                    "preprocessing_sha256": prep_hash,
                }
                # Atomic replacement protects the previous winner if saving fails.
                temporary = bundle_path.with_suffix(".tmp")
                joblib.dump(bundle, temporary, compress=3)
                temporary.replace(bundle_path)
                best_score = score
            print(f"[{row['trial']:02d}] {name}: RMSE={info['RMSE']:.4f}, "
                  f"MAE={info['MAE']:.4f}, R2={info['R2']:.4f}, "
                  f"{info['total_seconds']:.2f}s", flush=True)
        except Exception as exc:
            row.update(status="failed", error=str(exc), total_seconds=perf_counter() - start)
            with (run_dir / "errors.log").open("a", encoding="utf-8") as file:
                file.write(f"\n{name}\n{traceback.format_exc()}\n")
            print(f"[{row['trial']:02d}] {name}: FAILED — {exc}", flush=True)
            if phase == "baseline":
                records.append(row)
                _write_results(results_path, records)
                raise
        records.append(row)
        _write_results(results_path, records)
        return row

    execute("baseline", {}, "baseline")
    for name, overrides in trials:
        row = execute(name, dict(overrides), "individual")
        if row is not None and row["status"] == "ok":
            alternatives.append((row["RMSE"], row["MAE"], name, dict(overrides)))

    # Combine the strongest individual alternatives only if their options
    # can coexist. The best single trial remains eligible to win.
    if combine_top >= 2:
        strongest = sorted(alternatives, key=lambda x: (x[0], x[1]))[:combine_top]
        for left, right in itertools.combinations(strongest, 2):
            a, b = left[3], right[3]
            if any(a[key] != b[key] for key in a.keys() & b.keys()):
                continue
            execute(f"{left[2]} + {right[2]}", {**a, **b}, "combined")

    if _sha256(baseline["data_path"]) != dataset_hash or _sha256(prep.__file__) != prep_hash:
        raise RuntimeError("Dataset or preprocessing changed during the run. Discard these results.")

    results = pd.DataFrame(records)
    ranked = results.loc[results["status"] == "ok"].sort_values(["RMSE", "MAE"])
    ranked.to_csv(run_dir / "validation_ranked.csv", index=False)
    print("\nTop validation results:")
    print(ranked[["name", "MAE", "MSE", "RMSE", "R2", "total_seconds"]].head(10).to_string(index=False))
    print(f"\nWinning bundle: {bundle_path.resolve()}")
    return ranked, bundle_path


def predict_adr(raw_bookings, bundle):
    """Use a trusted, loaded winning model bundle on new raw hotel bookings."""
    X = prep.transform_new_data(raw_bookings, bundle["preprocessing"])
    return predict_original_adr(
        bundle["model"], X, bundle["preprocessing"]["target_transform"]
    )


def evaluate_final_test(bundle_path):
    """Evaluate a locked winner once, without re-fitting or tuning.

    Call only after model selection is finished. Load only your own joblib files.
    """
    bundle_path = Path(bundle_path)
    report_path = bundle_path.parent / "final_test_metrics.json"
    if report_path.exists():
        raise FileExistsError(f"Final test already evaluated: {report_path}")
    bundle = joblib.load(bundle_path)
    config = bundle["config"]
    if _sha256(config["data_path"]) != bundle["dataset_sha256"]:
        raise ValueError("The dataset has changed since model selection.")
    if _sha256(prep.__file__) != bundle["preprocessing_sha256"]:
        raise ValueError("The preprocessing code has changed since model selection.")

    # Reproduce the original split; apply fitted preprocessing to test only.
    raw = prep.load_data(config["data_path"])
    _, _, test = prep.split_data(raw, **{key: config[key] for key in SPLIT_KEYS})
    y_test = test["ADR"].to_numpy()
    predictions = predict_adr(test.drop(columns="ADR"), bundle)
    metrics = calculate_metrics(y_test, predictions)
    _write_json(report_path, {
        "selected_trial": bundle["trial_name"],
        "validation": bundle["validation_metrics"],
        "test": metrics,
        "test_rows": len(test),
    })
    print("Final test metrics:", metrics)
    return metrics


# ==========================================================
# Shared XGBoost and SVR preprocessing configuration
# ==========================================================

RANDOM_STATE = 42  # Reproducibility


FIXED_DATA_CONFIG = {

    # Keep identical records within the same dataset partition.
    "split_strategy": "grouped",

    # Dataset partition proportions.
    "train_size": 0.70,
    "validation_size": 0.15,
    "test_size": 0.15,

    # Ensure reproducible dataset splitting.
    "random_state": RANDOM_STATE,

    # Scaling is handled separately for models that require it.
    "scaling_strategy": "none",

    # Remove training bookings containing no adults or children.
    "remove_zero_guests": True,
}


DEFAULT_PREPROCESSING_CONFIG = {

    # Keep all duplicate records instead of removing or weighting them.
    "duplicate_strategy": "keep",

    # Keep bookings with zero total nights.
    "remove_zero_nights": False,

    # Keep all outliers without removing extreme ADR values.
    "outlier_strategy": "keep",

    # Represent arrival month and week using sine and cosine features
    # to preserve their cyclical nature.
    "date_strategy": "cyclical",

    # Keep Adults and Children as separate features.
    "guest_strategy": "separate",

    # Keep weekend nights and weekday nights as separate features.
    "stay_strategy": "separate",

    # Keep only IsRepeatedGuest from the booking history features.
    "history_strategy": "repeated_only",

    # Exclude the Company feature.
    "keep_company": False,

    # Include DistributionChannel as an input feature.
    "keep_distribution_channel": True,

    # Preserve DepositType as a categorical feature.
    "deposit_strategy": "categorical",

    # Remove DaysInWaitingList from the dataset.
    "waiting_list_strategy": "drop",

    # Convert RequiredCarParkingSpaces into a binary feature:
    # 0 = no parking required, 1 = parking required.
    "parking_strategy": "binary",

    # Keep the actual number of special requests.
    "special_requests_strategy": "numerical",

    # Group countries based on their frequency in the training dataset.
    "country_grouping": "top_n",

    # Keep the 9 most frequent countries and group the rest into Other.
    "country_threshold": 9,

    # Group agents based on their frequency in the training dataset.
    "agent_grouping": "top_n",

    # Keep the 9 most frequent agents and group the rest into Other.
    "agent_threshold": 9,

    # Group companies based on their frequency in the training dataset.
    # Only relevant when keep_company is True.
    "company_grouping": "top_n",

    # Keep the 9 most frequent companies and group the rest into Other.
    # Only relevant when keep_company is True.
    "company_threshold": 9,

    # Limit the number of categories where category grouping is applied.
    "max_categories": 10,

    # Convert categorical features into separate binary columns.
    "default_encoding": "onehot",

    # Keep LeadTime as its original numerical value in days.
    "lead_time_strategy": "original",

    # Divide LeadTime into 5 bins when binning is selected.
    "lead_time_bins": 5,

    # Preserve previous booking counts as numerical values.
    # Only relevant when booking history features are included.
    "previous_bookings_strategy": "original",

    # Train the model using original ADR values.
    "target_transform": "none",
}


INDIVIDUAL_EXPERIMENTS = [

    ("duplicates_drop", {
        "duplicate_strategy": "drop"
    }),

    ("duplicates_weighted", {
        "duplicate_strategy": "weighted"
    }),

    ("remove_zero_nights", {
        "remove_zero_nights": True
    }),

    ("outliers_iqr", {
        "outlier_strategy": "iqr"
    }),

    ("outliers_percentile", {
        "outlier_strategy": "percentile"
    }),

    ("outliers_zscore", {
        "outlier_strategy": "zscore"
    }),

    ("outliers_manual_500", {
        "outlier_strategy": "manual",
        "manual_limits": {"ADR": (0, 500)}
    }),

    ("target_log", {
        "target_transform": "log"
    }),

    ("dates_original", {
        "date_strategy": "original"
    }),

    ("dates_combined", {
        "date_strategy": "combined"
    }),

    ("dates_both", {
        "date_strategy": "both"
    }),

    ("guests_combined", {
        "guest_strategy": "combined"
    }),

    ("nights_combined", {
        "stay_strategy": "combined"
    }),

    ("with_history", {
        "history_strategy": "with_history"
    }),

    ("with_company", {
        "keep_company": True
    }),

    ("without_distribution_channel", {
        "keep_distribution_channel": False
    }),

    ("deposit_binary", {
        "deposit_strategy": "binary"
    }),

    ("waiting_binary", {
        "waiting_list_strategy": "binary"
    }),

    ("parking_numerical", {
        "parking_strategy": "numerical"
    }),

    ("special_requests_binary", {
        "special_requests_strategy": "binary"
    }),

    ("lead_time_bins", {
        "lead_time_strategy": "binning"
    }),

    ("top6_categories", {
        "country_threshold": 6,
        "agent_threshold": 6
    }),

    ("encoding_ordinal", {
        "default_encoding": "ordinal"
    }),

    ("encoding_frequency", {
        "default_encoding": "frequency"
    }),

    ("encoding_target", {
        "default_encoding": "target"
    }),
]


PREPROCESSING_SEARCH_SPACE = {

    # Duplicate record handling.
    "duplicate_strategy": [
        "keep", "drop", "weighted"
    ],

    # Zero-night booking handling.
    "remove_zero_nights": [
        False, True
    ],

    # Outlier detection and handling.
    "outlier_strategy": [
        "keep", "iqr", "percentile", "zscore", "manual"
    ],

    # Arrival date representation.
    "date_strategy": [
        "original", "combined", "cyclical", "both"
    ],

    # Guest count representation.
    "guest_strategy": [
        "separate", "combined"
    ],

    # Stay duration representation.
    "stay_strategy": [
        "separate", "combined"
    ],

    # Booking history feature selection.
    "history_strategy": [
        "repeated_only", "with_history"
    ],

    # Company feature inclusion.
    "keep_company": [
        False, True
    ],

    # DistributionChannel feature inclusion.
    "keep_distribution_channel": [
        False, True
    ],

    # DepositType representation.
    "deposit_strategy": [
        "categorical", "binary", "drop"
    ],

    # DaysInWaitingList representation.
    "waiting_list_strategy": [
        "numerical", "binary", "drop"
    ],

    # RequiredCarParkingSpaces representation.
    "parking_strategy": [
        "numerical", "binary", "drop"
    ],

    # TotalOfSpecialRequests representation.
    "special_requests_strategy": [
        "numerical", "binary", "drop"
    ],

    # Number of frequent countries to retain.
    "country_threshold": [
        4, 6, 9
    ],

    # Number of frequent agents to retain.
    "agent_threshold": [
        4, 6, 9
    ],

    # Number of frequent companies to retain.
    "company_threshold": [
        4, 6, 9
    ],

    # Categorical feature encoding.
    "default_encoding": [
        "onehot", "ordinal", "frequency", "count", "target"
    ],

    # LeadTime representation.
    "lead_time_strategy": [
        "original", "log", "binning"
    ],

    # ADR target transformation.
    "target_transform": [
        "none", "log"
    ],
}


def complete_config(changes):

    # Start with the default preprocessing configuration.
    config = DEFAULT_PREPROCESSING_CONFIG.copy()

    # Apply the fixed dataset settings.
    config.update(FIXED_DATA_CONFIG)

    # Apply the experiment-specific parameter values.
    config.update(changes)

    # Company grouping has no effect when Company is excluded.
    if not config["keep_company"]:
        config["company_threshold"] = 9

    # Previous booking transformations have no effect when
    # only IsRepeatedGuest is included.
    if config["history_strategy"] == "repeated_only":
        config["previous_bookings_strategy"] = "original"

    # The number of bins is irrelevant when binning is not selected.
    if config["lead_time_strategy"] != "binning":
        config["lead_time_bins"] = 5

    # Remove parameters that are irrelevant to the selected
    # outlier handling strategy.

    if config["outlier_strategy"] != "manual":
        config.pop("manual_limits", None)

    if config["outlier_strategy"] != "iqr":
        config.pop("iqr_multiplier", None)

    if config["outlier_strategy"] != "percentile":
        config.pop("percentile_limits", None)

    if config["outlier_strategy"] != "zscore":
        config.pop("zscore_threshold", None)

    return config


def sample_preprocessing_changes(rng):
    """Generate one random preprocessing configuration."""
    changes = {}

    # Randomly select one option for each preprocessing parameter.
    for parameter, options in PREPROCESSING_SEARCH_SPACE.items():

        changes[parameter] = rng.choice(options)

    # --------------------------------------------------
    # Outlier handling parameters
    # --------------------------------------------------

    if changes["outlier_strategy"] == "manual":

        # Select a manual upper ADR limit.
        changes["manual_limits"] = {
            "ADR": (0, rng.choice([300, 400, 500, 1000]))
        }

    elif changes["outlier_strategy"] == "iqr":

        # Select the multiplier used to calculate IQR boundaries.
        changes["iqr_multiplier"] = rng.choice([
            1.5, 2.0, 3.0
        ])

    elif changes["outlier_strategy"] == "percentile":

        # Select lower and upper percentile boundaries.
        changes["percentile_limits"] = rng.choice([
            (0.01, 0.99),
            (0.005, 0.995),
            (0.0, 0.99)
        ])

    elif changes["outlier_strategy"] == "zscore":

        # Select the maximum permitted absolute Z-score.
        changes["zscore_threshold"] = rng.choice([
            2.5, 3.0, 4.0, 5.0
        ])

    # --------------------------------------------------
    # LeadTime parameters
    # --------------------------------------------------

    if changes["lead_time_strategy"] == "binning":

        # Select the number of LeadTime bins.
        changes["lead_time_bins"] = rng.choice([
            5, 10, 20
        ])

    # --------------------------------------------------
    # Booking history parameters
    # --------------------------------------------------

    if changes["history_strategy"] == "with_history":

        # Preserve booking counts or convert them into binary values.
        changes["previous_bookings_strategy"] = rng.choice([
            "original", "binary"
        ])

    return changes


# ==========================================================
# Shared model training, evaluation and storage
# ==========================================================

def fit_weighted_model(model_class, data, model_params):

    # Initialize the model using the supplied hyperparameters.
    model = model_class(**model_params)

    # Train using the prepared training dataset.
    # Sample weights support weighted duplicate handling.
    model.fit(
        data["X_train"],
        data["y_train"],
        sample_weight=data["sample_weights"]
    )

    return model


def calculate_experiment_metrics(y_true, y_pred):

    # Calculate Mean Squared Error.
    mse = mean_squared_error(y_true, y_pred)

    return {

        # Average absolute difference between predictions and actual ADR.
        "MAE": float(mean_absolute_error(y_true, y_pred)),

        # Average squared prediction error.
        "MSE": float(mse),

        # Square root of MSE, expressed in the original ADR units.
        "RMSE": float(np.sqrt(mse)),

        # Proportion of target variance explained by the model.
        "R2": float(r2_score(y_true, y_pred)),
    }


def predict_prepared_adr(model, X, target_transform):

    # Generate predictions using the trained model.
    predictions = model.predict(X)

    # Convert predictions back to the original ADR scale
    # when a target transformation has been applied.
    predictions = prep.inverse_transform_target(
        predictions,
        target_transform=target_transform
    )

    return predictions


def evaluate_validation(model, data):

    # Generate predictions for the validation dataset.
    predictions = predict_prepared_adr(
        model,
        data["X_validation"],
        data["target_transform"]
    )

    # Calculate metrics using original ADR values.
    return calculate_experiment_metrics(
        data["y_validation"],
        predictions
    )


def evaluate_test(model, data):

    # Generate predictions for the test dataset.
    predictions = predict_prepared_adr(
        model,
        data["X_test"],
        data["target_transform"]
    )

    # Calculate final evaluation metrics.
    return calculate_experiment_metrics(
        data["y_test"],
        predictions
    )


def save_json(data, path):

    # Store dictionaries and experiment information as readable JSON.
    with open(path, "w", encoding="utf-8") as file:

        json.dump(
            data,
            file,
            indent=4,
            default=str
        )


def build_model_bundle(
    model,
    data,
    preprocessing_config,
    model_params,
    validation_metrics
):

    # Store the trained model together with its configuration,
    # evaluation metrics and fitted preprocessing objects.

    bundle = {

        # Trained regression model.
        "model": model,

        # Parameters used to prepare the dataset.
        "preprocessing_config": preprocessing_config,

        # Parameters used to train the model.
        "model_params": model_params,

        # Model performance on the validation dataset.
        "validation_metrics": validation_metrics,

        # Input feature names and their ordering.
        "feature_names": data["feature_names"],

        # Transformation applied to ADR during training.
        "target_transform": data["target_transform"],

        # Fitted preprocessing objects required to reproduce
        # the transformations applied during model training.
        "preprocessing_objects": {

            "clipping_bounds": data["clipping_bounds"],

            "grouping_rules": data["grouping_rules"],

            "encoders": data["encoders"],

            "transformers": data["transformers"],

            "scaler": data["scaler"],

            "scaled_columns": data["scaled_columns"],

            "feature_config": data["feature_config"],

            "lead_time_strategy": data["lead_time_strategy"],

            "previous_bookings_strategy": (
                data["previous_bookings_strategy"]
            ),
        }
    }

    return bundle


def save_model_bundle(
    model,
    data,
    preprocessing_config,
    model_params,
    validation_metrics,
    path
):
    bundle = build_model_bundle(
        model, data, preprocessing_config, model_params, validation_metrics
    )
    joblib.dump(bundle, path)
