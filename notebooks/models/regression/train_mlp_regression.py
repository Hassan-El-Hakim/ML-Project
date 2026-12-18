import json
import random
import time
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import optuna
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

from notebooks.regression_data_preparation import prepare_data
from notebooks.regression_training import (
    RANDOM_STATE,
    DEFAULT_PREPROCESSING_CONFIG,
    FIXED_DATA_CONFIG,
    INDIVIDUAL_EXPERIMENTS,
    complete_config,
    sample_preprocessing_changes,
    fit_weighted_model,
    evaluate_validation,
    evaluate_test,
    save_json,
    save_model_bundle,
)


# ============================================================
# 1. Experiment settings
# ============================================================

PREPROCESSING_MINUTES = 30
OPTUNA_HOURS = 1
PREVIOUS_CONFIGURATIONS = 5  # Maximum per previous model

RESULTS_DIR = Path(__file__).resolve().parent / "Results" / "MLP"

SCALING_STRATEGIES = ["standard", "minmax", "robust"]

DEFAULT_MODEL_PARAMS = {
    "hidden_layer_sizes": (64, 32),  # Two hidden layers
    "activation": "relu",            # Activation in hidden layers
    "solver": "adam",                # Gradient-based optimizer
    "alpha": 0.0001,                 # L2 regularization strength
    "batch_size": 256,               # Samples per gradient update
    "learning_rate_init": 0.001,     # Initial learning rate
    "max_iter": 1000,                 # Maximum training epochs
    "early_stopping": False,         # No extra internal validation split
    "n_iter_no_change": 15,          # Stop on stalled training loss
    "tol": 0.0001,                   # Minimum loss improvement
    "random_state": RANDOM_STATE,
}


# ============================================================
# 2. Preprocessing
# ============================================================

def complete_mlp_config(changes):
    config = complete_config(changes)
    scaling = changes.get("scaling_strategy", "standard")

    # Preserve the same dataset split for every experiment.
    config.update(FIXED_DATA_CONFIG)
    config["scaling_strategy"] = scaling
    return config


def load_previous_configurations():
    configurations = []

    # Reuse promising preprocessing choices, not trained models.
    for model_name in ["XGBoost", "SVR"]:
        candidates = []

        for path in sorted(
            (RESULTS_DIR.parent / model_name).rglob(
                "preprocessing_results_sorted.csv"
            )
        ):
            results = pd.read_csv(path)
            if not {"RMSE", "config"}.issubset(results.columns):
                continue

            for _, row in results.iterrows():
                if not np.isfinite(row["RMSE"]):
                    continue

                original = json.loads(row["config"])

                # Import preprocessing choices only, not old paths or splits.
                allowed = set(DEFAULT_PREPROCESSING_CONFIG) | {
                    "manual_limits", "iqr_multiplier",
                    "percentile_limits", "zscore_threshold"
                }
                changes = {
                    key: value for key, value in original.items()
                    if key in allowed
                }

                scaling = original.get(
                    "svr_scaling_strategy",
                    original.get("scaling_strategy")
                )
                if scaling in SCALING_STRATEGIES:
                    changes["scaling_strategy"] = scaling

                candidates.append((row["RMSE"], changes))

        seen = set()
        for _, changes in sorted(candidates, key=lambda item: item[0]):
            key = json.dumps(complete_mlp_config(changes), sort_keys=True)
            if key not in seen:
                seen.add(key)
                configurations.append(changes)
            if len(seen) >= PREVIOUS_CONFIGURATIONS:
                break

    return configurations


def build_preprocessing_trials():
    rng = random.Random(RANDOM_STATE)
    previous = load_previous_configurations()
    individual = [
        ("scaling_minmax", {"scaling_strategy": "minmax"}),
        ("scaling_robust", {"scaling_strategy": "robust"}),
        *INDIVIDUAL_EXPERIMENTS,
    ]

    yield "baseline", {}

    number = 0
    while True:
        if number < len(previous):
            yield f"previous_{number + 1:03d}", previous[number]

        changes = sample_preprocessing_changes(rng)
        changes["scaling_strategy"] = rng.choice(SCALING_STRATEGIES)
        yield f"random_{number + 1:04d}", changes

        if number < len(individual):
            yield individual[number]

        number += 1


def prepare_mlp_data(config):
    return prepare_data(**config)


# ============================================================
# 3. Train and evaluate one neural network
# ============================================================

def train_model(data, model_params):
    # Normalize y_train internally. predict() reverses this normalization.
    # The shared evaluation functions then reverse log1p, if selected.
    return fit_weighted_model(
        TransformedTargetRegressor,
        data,
        {
            "regressor": MLPRegressor(**model_params),
            "transformer": StandardScaler(),
        },
    )


def score_model(model, data):
    metrics = evaluate_validation(model, data)
    if not all(np.isfinite(value) for value in metrics.values()):
        raise ValueError("Non-finite validation metrics.")
    return metrics


def save_winner(output_dir, prefix, model, data, config, params, metrics):
    save_model_bundle(
        model, data, config, params, metrics,
        output_dir / f"best_{prefix}_model.joblib"
    )
    save_json(config, output_dir / f"best_{prefix}_config.json")
    save_json(params, output_dir / f"best_{prefix}_hyperparameters.json")
    save_json(metrics, output_dir / f"best_{prefix}_metrics.json")


# ============================================================
# 4. Search preprocessing combinations for 30 minutes
# ============================================================

def search_preprocessing(output_dir):
    print("\n" + "=" * 60)
    print("MLP PREPROCESSING OPTIMIZATION")
    print("=" * 60)

    start = time.monotonic()
    budget = PREPROCESSING_MINUTES * 60

    records = []
    seen = set()
    best_rmse = float("inf")
    best_config = None

    for name, changes in build_preprocessing_trials():
        if records and time.monotonic() - start >= budget:
            break

        config = complete_mlp_config(changes)
        key = json.dumps(config, sort_keys=True)
        if key in seen:
            continue
        seen.add(key)

        trial_start = time.monotonic()
        number = len(records) + 1
        print(f"\nTrial {number:04d}: {name}", flush=True)

        row = {"trial": number, "name": name, "config": key}

        try:
            data = prepare_mlp_data(config)
            model = train_model(data, DEFAULT_MODEL_PARAMS)
            metrics = score_model(model, data)

            row.update(metrics)
            row["features"] = data["X_train"].shape[1]
            row["epochs"] = model.regressor_.n_iter_
            row["status"] = "ok"

            improved = metrics["RMSE"] < best_rmse
            if improved:
                save_winner(
                    output_dir, "preprocessing", model, data,
                    config, DEFAULT_MODEL_PARAMS, metrics
                )
                best_rmse = metrics["RMSE"]
                best_config = config

            print(
                f"RMSE={metrics['RMSE']:.6f}, "
                f"MAE={metrics['MAE']:.6f}, R2={metrics['R2']:.6f}, "
                f"Features={row['features']}, Epochs={row['epochs']}"
                + (" <-- NEW BEST" if improved else "")
            )

        except (ValueError, FloatingPointError, OverflowError) as error:
            row.update(status="failed", error=str(error))
            print("Failed:", error)
            if name == "baseline":
                raise

        row["total_seconds"] = time.monotonic() - trial_start
        records.append(row)

        frame = pd.DataFrame(records)
        frame.to_csv(output_dir / "preprocessing_results.csv", index=False)
        frame.sort_values("RMSE").to_csv(
            output_dir / "preprocessing_results_sorted.csv", index=False
        )

        remaining = max(0, budget - (time.monotonic() - start))
        print(f"Remaining preprocessing time: {remaining / 60:.2f} minutes")

    print(f"\nBest preprocessing validation RMSE: {best_rmse:.6f}")
    return best_config


# ============================================================
# 5. Optuna hyperparameter search
# ============================================================

def suggest_hyperparameters(trial):
    architecture = trial.suggest_categorical(
        "architecture", ["32", "64,32", "128,64", "128,64,32", "256,128"]
    )

    params = DEFAULT_MODEL_PARAMS.copy()
    params.update({
        "hidden_layer_sizes": tuple(map(int, architecture.split(","))),
        "activation": trial.suggest_categorical("activation", ["relu", "tanh"]),
        "alpha": trial.suggest_float("alpha", 1e-6, 0.1, log=True),
        "batch_size": trial.suggest_categorical("batch_size", [64, 128, 256, 512]),
        "learning_rate_init": trial.suggest_float(
            "learning_rate_init", 1e-4, 1e-2, log=True
        ),
        "max_iter": trial.suggest_categorical("max_iter", [100, 200, 300]),
    })
    return params


def tune_hyperparameters(output_dir, config, data):
    print("\n" + "=" * 60)
    print("MLP HYPERPARAMETER OPTIMIZATION")
    print("=" * 60)

    initial = joblib.load(output_dir / "best_preprocessing_model.joblib")
    best_rmse = initial["validation_metrics"]["RMSE"]

    # The best preprocessing model is the initial incumbent.
    # Never replace it with a worse tuned model.
    save_winner(
        output_dir, "tuned", initial["model"], data,
        config, DEFAULT_MODEL_PARAMS, initial["validation_metrics"]
    )

    study = optuna.create_study(
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE),
        storage="sqlite:///" + (output_dir / "optuna_study.db").as_posix(),
        study_name="mlp_regression",
    )

    start = time.monotonic()
    budget = OPTUNA_HOURS * 3600

    def objective(trial):
        nonlocal best_rmse

        params = suggest_hyperparameters(trial)
        trial_start = time.monotonic()
        print(f"\nOptuna trial {trial.number + 1:04d}: {params}", flush=True)

        model = train_model(data, params)
        metrics = score_model(model, data)

        for key, value in metrics.items():
            trial.set_user_attr(key, value)

        trial.set_user_attr("epochs", int(model.regressor_.n_iter_))

        improved = metrics["RMSE"] < best_rmse
        if improved:
            save_winner(
                output_dir, "tuned", model, data,
                config, params, metrics
            )
            best_rmse = metrics["RMSE"]

        elapsed = time.monotonic() - trial_start
        remaining = max(0, budget - (time.monotonic() - start))

        print(
            f"RMSE={metrics['RMSE']:.6f}, MAE={metrics['MAE']:.6f}, "
            f"R2={metrics['R2']:.6f}, Epochs={model.regressor_.n_iter_}, "
            f"Time={elapsed:.2f}s" + (" <-- NEW BEST" if improved else "")
        )
        print(f"Remaining Optuna time: {remaining / 60:.2f} minutes")

        return metrics["RMSE"]

    # No pruning based on convergence warnings or number of epochs.
    # Numerically invalid trials are recorded as failures.
    try:
        study.optimize(
            objective,
            timeout=budget,
            catch=(ValueError, FloatingPointError, OverflowError),
        )
    finally:
        study.trials_dataframe().to_csv(
            output_dir / "optuna_results.csv", index=False
        )

    print(f"\nBest overall validation RMSE: {best_rmse:.6f}")


# ============================================================
# 6. Final test evaluation
# ============================================================

def final_evaluation(output_dir, data):
    rows = []

    for name in ["preprocessing", "tuned"]:
        bundle = joblib.load(output_dir / f"best_{name}_model.joblib")
        test_metrics = evaluate_test(bundle["model"], data)

        save_json(
            test_metrics,
            output_dir / f"best_{name}_test_metrics.json"
        )

        rows.append({
            "model": name,
            **{
                f"validation_{k}": v
                for k, v in bundle["validation_metrics"].items()
            },
            **{
                f"test_{k}": v
                for k, v in test_metrics.items()
            },
        })

    comparison = pd.DataFrame(rows)
    comparison.to_csv(output_dir / "final_comparison.csv", index=False)

    print("\nFinal comparison:")
    print(comparison.to_string(index=False))


# ============================================================
# 7. Main
# ============================================================

def main():
    output_dir = RESULTS_DIR / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output_dir.mkdir(parents=True, exist_ok=False)

    print(f"Results: {output_dir}")
    print(f"Preprocessing duration: {PREPROCESSING_MINUTES} minutes")
    print(f"Optuna duration: {OPTUNA_HOURS} hour(s)")

    try:
        best_config = search_preprocessing(output_dir)
        data = prepare_mlp_data(best_config)
        tune_hyperparameters(output_dir, best_config, data)
        final_evaluation(output_dir, data)
    except KeyboardInterrupt:
        print("\nStopped. Completed results and saved winners are preserved.")

    print(f"Results saved in: {output_dir}")


if __name__ == "__main__":
    main()