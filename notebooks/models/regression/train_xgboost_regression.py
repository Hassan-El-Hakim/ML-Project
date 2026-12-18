import json
import random
import time
from datetime import datetime
from itertools import product
from pathlib import Path

import optuna
import pandas as pd

from xgboost import XGBRegressor
from notebooks.regression_data_preparation import prepare_data
from notebooks.regression_training import (
    RANDOM_STATE,
    FIXED_DATA_CONFIG,
    INDIVIDUAL_EXPERIMENTS,
    PREPROCESSING_SEARCH_SPACE,
    complete_config,
    sample_preprocessing_changes,
    fit_weighted_model,
    evaluate_validation,
    evaluate_test,
    save_json,
    save_model_bundle
)


# ==========================================================
# Experiment settings
# ==========================================================

PREPROCESSING_TRIALS = 2000  # Number of preprocessing experiments
OPTUNA_HOURS = 2             # Hyperparameter optimization duration
N_JOBS = 4                   # CPU threads used by XGBoost

# Directory used to store all XGBoost experiment results.
RESULTS_DIR = (
    Path(__file__).resolve().parent
    / "Results"
    / "XGBoost"
)


# ==========================================================
# Default XGBoost hyperparameters
# ==========================================================

# Use fixed hyperparameters during preprocessing optimization
# to isolate the effect of different preprocessing configurations.
# These parameters are optimized using Optuna afterwards.

DEFAULT_MODEL_PARAMS = {

    # Regression objective based on squared prediction errors.
    "objective": "reg:squarederror",

    # Number of boosting trees.
    "n_estimators": 100,

    # Contribution of each new tree to the model.
    "learning_rate": 0.1,

    # Maximum depth of each decision tree.
    "max_depth": 6,

    # Minimum Hessian weight required in a child node.
    "min_child_weight": 1.0,

    # Fraction of training samples used to build each tree.
    "subsample": 1.0,

    # Fraction of input features used to build each tree.
    "colsample_bytree": 1.0,

    # Minimum loss reduction required to create a split.
    "gamma": 0.0,

    # L1 regularization strength.
    "reg_alpha": 0.0,

    # L2 regularization strength.
    "reg_lambda": 1.0,

    # Maximum number of histogram bins.
    "max_bin": 256,

    # Use histogram-based tree construction for efficiency.
    "tree_method": "hist",

    # Ensure reproducible model training.
    "random_state": RANDOM_STATE,

    # Number of CPU threads used during training.
    "n_jobs": N_JOBS,
}


# ==========================================================
# Preprocessing grid search
# ==========================================================

# Evaluate every possible combination of selected preprocessing
# parameters to investigate their combined effect on performance.
#
# Number of candidate configurations:
# 3 x 3 x 3 x 2 x 2 = 108
#
# Duplicate configurations are automatically excluded.

PREPROCESSING_GRID = {

    # Arrival date representation.
    "date_strategy": [
        "cyclical", "original", "both"
    ],

    # Duplicate record handling.
    "duplicate_strategy": [
        "keep", "drop", "weighted"
    ],

    # Categorical feature encoding.
    "default_encoding": [
        "onehot", "ordinal", "target"
    ],

    # Company feature inclusion.
    "keep_company": [
        False, True
    ],

    # ADR target transformation.
    "target_transform": [
        "none", "log"
    ],
}


# ==========================================================
# Generate preprocessing experiments
# ==========================================================

def build_preprocessing_trials():

    # Create a reproducible random number generator.
    rng = random.Random(RANDOM_STATE)

    # Store experiment names and their complete configurations.
    trials = []

    # Track configurations that have already been added.
    seen_configs = set()

    def add_trial(name, changes):

        # Construct the complete preprocessing configuration.
        config = complete_config(changes)

        # Convert the configuration into a comparable string.
        # Sorting keys ensures dictionary order does not affect comparison.
        config_key = json.dumps(
            config,
            sort_keys=True
        )

        # Skip configurations that have already been added.
        if config_key in seen_configs:
            return

        seen_configs.add(config_key)

        trials.append((name, config))

    # ------------------------------------------------------
    # Baseline configuration
    # ------------------------------------------------------

    # Evaluate the default preprocessing configuration.
    add_trial("baseline", {})

    # ------------------------------------------------------
    # Individual preprocessing experiments
    # ------------------------------------------------------

    for name, changes in INDIVIDUAL_EXPERIMENTS:

        add_trial(name, changes)

    # ------------------------------------------------------
    # Exhaustive preprocessing grid search
    # ------------------------------------------------------

    # Generate every possible combination of grid parameters.
    combinations = product(*PREPROCESSING_GRID.values())

    for number, values in enumerate(combinations, start=1):

        # Associate each parameter name with its selected value.
        changes = dict(
            zip(PREPROCESSING_GRID.keys(), values)
        )

        add_trial(
            f"grid_{number:03d}",
            changes
        )

    # ------------------------------------------------------
    # Randomized preprocessing search
    # ------------------------------------------------------

    # Generate random configurations until the experiment limit
    # is reached.

    while len(trials) < PREPROCESSING_TRIALS:

        changes = sample_preprocessing_changes(rng)

        # Add the configuration if it has not been included.
        add_trial(
            f"random_{len(trials) + 1:04d}",
            changes
        )

    # Return the required number of preprocessing experiments.
    return trials[:PREPROCESSING_TRIALS]


# ==========================================================
# XGBoost model training
# ==========================================================

def train_model(data, model_params):
    return fit_weighted_model(XGBRegressor, data, model_params)


# ==========================================================
# Preprocessing optimization
# ==========================================================

def search_preprocessing(output_dir):

    print("\n" + "=" * 70)
    print("PREPROCESSING OPTIMIZATION")
    print("=" * 70)

    # Generate the preprocessing experiments.
    trials = build_preprocessing_trials()

    print(f"Number of experiments: {len(trials)}")

    # Store evaluation results for all experiments.
    results = []

    # Initialize the best RMSE to infinity so that the first
    # successfully evaluated model becomes the initial best model.
    best_rmse = float("inf")

    best_config = None
    best_name = None
    best_metrics = None
    best_model = None

    # Record the preprocessing optimization start time.
    search_start = time.perf_counter()

    # File used to store experiment results incrementally.
    results_path = output_dir / "preprocessing_results.csv"

    # Evaluate every preprocessing configuration.
    for number, (name, config) in enumerate(trials, start=1):

        trial_start = time.perf_counter()

        # Prepare the dataset using the selected configuration.
        data = prepare_data(**config)

        # Train using fixed XGBoost hyperparameters.
        model = train_model(
            data,
            DEFAULT_MODEL_PARAMS
        )

        # Evaluate model performance using validation data only.
        metrics = evaluate_validation(
            model,
            data
        )

        # Calculate experiment execution time.
        elapsed = time.perf_counter() - trial_start

        # Collect experiment information and evaluation metrics.
        result = {

            "trial": number,

            "name": name,

            **metrics,

            "training_rows": len(data["X_train"]),

            "number_of_features": data["X_train"].shape[1],

            "total_seconds": elapsed,

            "config": json.dumps(config)
        }

        results.append(result)

        # Append each experiment immediately to the results file.
        # Write column headers only for the first experiment.
        pd.DataFrame([result]).to_csv(
            results_path,
            mode="a",
            header=(number == 1),
            index=False
        )

        # Determine whether the current model improves validation RMSE.
        is_best = metrics["RMSE"] < best_rmse

        if is_best:

            # Update the best preprocessing configuration and model.
            best_rmse = metrics["RMSE"]

            best_config = config.copy()

            best_name = name

            best_metrics = metrics.copy()

            best_model = model

            # Save the best preprocessing configuration.
            save_json(
                best_config,
                output_dir / "best_preprocessing_config.json"
            )

            # Save the best validation metrics.
            save_json(
                best_metrics,
                output_dir / "best_preprocessing_metrics.json"
            )

            # Save the best model and its preprocessing objects.
            save_model_bundle(
                model=model,
                data=data,
                preprocessing_config=best_config,
                model_params=DEFAULT_MODEL_PARAMS,
                validation_metrics=best_metrics,
                path=output_dir / "best_preprocessing_model.joblib"
            )

        # Highlight experiments that improve the best validation RMSE.
        best_marker = " <-- NEW BEST" if is_best else ""

        print(
            f"[{number:04d}/{len(trials)}] "
            f"{name}: "
            f"RMSE={metrics['RMSE']:.4f}, "
            f"MAE={metrics['MAE']:.4f}, "
            f"R2={metrics['R2']:.4f}, "
            f"{elapsed:.2f}s"
            f"{best_marker}"
        )

        # Display optimization progress every 100 experiments.
        if number % 100 == 0:

            total_elapsed = time.perf_counter() - search_start

            # Calculate the average execution time per experiment.
            average_time = total_elapsed / number

            # Estimate the remaining execution time.
            remaining = (len(trials) - number) * average_time

            print(
                f"\nProgress: {number}/{len(trials)}"
                f" | Best RMSE: {best_rmse:.4f}"
                f" | Remaining: {remaining / 60:.1f} minutes\n"
            )

    # Convert all experiment results into a DataFrame.
    results_df = pd.DataFrame(results)

    # Rank preprocessing configurations by validation RMSE.
    results_df = results_df.sort_values("RMSE")

    # Save the ranked preprocessing experiment results.
    results_df.to_csv(
        output_dir / "preprocessing_results_sorted.csv",
        index=False
    )

    # Display the ten best preprocessing experiments.
    print("\nTop 10 preprocessing results:")

    print(
        results_df[
            ["name", "MAE", "MSE", "RMSE", "R2", "total_seconds"]
        ].head(10).to_string(index=False)
    )

    print("\nBest preprocessing:", best_name)

    print("Best validation RMSE:", best_rmse)

    print("\nBest preprocessing configuration:")

    print(json.dumps(best_config, indent=4))

    print(
        f"\nPreprocessing optimization duration: "
        f"{(time.perf_counter() - search_start) / 60:.2f} minutes"
    )

    # Return the winning configuration, metrics and trained model.
    return best_config, best_metrics, best_model


# ==========================================================
# XGBoost hyperparameter search space
# ==========================================================

def suggest_hyperparameters(trial):

    # Define the hyperparameters and their permitted search ranges.
    # Optuna selects values from these ranges for each trial.

    return {

        # Number of boosting trees.
        "n_estimators": trial.suggest_int(
            "n_estimators", 100, 2000, step=50
        ),

        # Contribution of each new tree to the model.
        "learning_rate": trial.suggest_float(
            "learning_rate", 0.005, 0.3, log=True
        ),

        # Maximum depth of each decision tree.
        "max_depth": trial.suggest_int(
            "max_depth", 3, 12
        ),

        # Minimum Hessian weight required in a child node.
        "min_child_weight": trial.suggest_float(
            "min_child_weight", 0.5, 30.0, log=True
        ),

        # Fraction of training samples used to build each tree.
        "subsample": trial.suggest_float(
            "subsample", 0.5, 1.0
        ),

        # Fraction of features used to build each tree.
        "colsample_bytree": trial.suggest_float(
            "colsample_bytree", 0.5, 1.0
        ),

        # Minimum loss reduction required to create a split.
        "gamma": trial.suggest_float(
            "gamma", 0.0, 10.0
        ),

        # L1 regularization strength.
        "reg_alpha": trial.suggest_float(
            "reg_alpha", 0.0, 20.0
        ),

        # L2 regularization strength.
        "reg_lambda": trial.suggest_float(
            "reg_lambda", 0.01, 30.0, log=True
        ),

        # Maximum number of histogram bins.
        "max_bin": trial.suggest_categorical(
            "max_bin", [128, 256, 512]
        ),
    }


# ==========================================================
# Hyperparameter optimization using Optuna
# ==========================================================

def tune_hyperparameters(
    best_config,
    preprocessing_metrics,
    preprocessing_model,
    output_dir
):

    print("\n" + "=" * 70)
    print("XGBOOST HYPERPARAMETER OPTIMIZATION")
    print("=" * 70)

    print(f"Optimization duration: {OPTUNA_HOURS} hours")

    # Prepare the dataset using the optimal preprocessing configuration.
    # The same prepared dataset is used throughout hyperparameter tuning.
    data = prepare_data(**best_config)

    # Initialize the best model using the preprocessing optimization
    # winner to ensure that tuning does not replace it with a worse model.

    best_rmse = preprocessing_metrics["RMSE"]

    best_model = preprocessing_model

    best_params = DEFAULT_MODEL_PARAMS.copy()

    best_metrics = preprocessing_metrics.copy()

    # ------------------------------------------------------
    # Optuna objective function
    # ------------------------------------------------------

    def objective(trial):

        # Allow the objective function to update the best model
        # variables defined in the enclosing function.
        nonlocal best_rmse
        nonlocal best_model
        nonlocal best_params
        nonlocal best_metrics

        trial_start = time.perf_counter()

        # Initialize the model configuration.
        params = DEFAULT_MODEL_PARAMS.copy()

        # Apply the hyperparameters selected by Optuna.
        params.update(
            suggest_hyperparameters(trial)
        )

        # Train using the selected hyperparameters and fixed dataset.
        model = train_model(
            data,
            params
        )

        # Evaluate the model on the validation dataset.
        metrics = evaluate_validation(
            model,
            data
        )

        elapsed = time.perf_counter() - trial_start

        # Record additional evaluation metrics in the Optuna study.
        trial.set_user_attr("MAE", metrics["MAE"])

        trial.set_user_attr("MSE", metrics["MSE"])

        trial.set_user_attr("R2", metrics["R2"])

        trial.set_user_attr("total_seconds", elapsed)

        # Determine whether the current trial improves validation RMSE.
        is_best = metrics["RMSE"] < best_rmse

        if is_best:

            # Update the best model and its associated information.
            best_rmse = metrics["RMSE"]

            best_model = model

            best_params = params.copy()

            best_metrics = metrics.copy()

            # Save the improved model immediately.
            save_model_bundle(
                model=best_model,
                data=data,
                preprocessing_config=best_config,
                model_params=best_params,
                validation_metrics=best_metrics,
                path=output_dir / "best_tuned_model.joblib"
            )

            # Save the optimal hyperparameters.
            save_json(
                best_params,
                output_dir / "best_hyperparameters.json"
            )

            # Save the improved validation metrics.
            save_json(
                best_metrics,
                output_dir / "best_tuned_validation_metrics.json"
            )

        best_marker = " <-- NEW BEST" if is_best else ""

        # Display trial results.
        print(
            f"[Optuna {trial.number + 1:04d}] "
            f"RMSE={metrics['RMSE']:.4f}, "
            f"MAE={metrics['MAE']:.4f}, "
            f"R2={metrics['R2']:.4f}, "
            f"{elapsed:.2f}s"
            f"{best_marker}"
        )

        # Optuna minimizes validation RMSE.
        return metrics["RMSE"]

    # ------------------------------------------------------
    # Optuna study configuration
    # ------------------------------------------------------

    # Reduce Optuna logging to avoid duplicate console output.
    optuna.logging.set_verbosity(
        optuna.logging.WARNING
    )

    study = optuna.create_study(

        # Descriptive name for the optimization study.
        study_name="xgboost_hyperparameter_search",

        # Lower validation RMSE indicates better performance.
        direction="minimize",

        # Use Tree-structured Parzen Estimator sampling.
        # The first 30 trials provide initial observations.
        sampler=optuna.samplers.TPESampler(
            seed=RANDOM_STATE,
            n_startup_trials=30
        ),

        # Persist optimization trials in an SQLite database.
        storage=(
            "sqlite:///"
            + (output_dir / "optuna_study.db").as_posix()
        ),

        # Load the study if it already exists at this location.
        load_if_exists=True
    )

    # ------------------------------------------------------
    # Default hyperparameter evaluation
    # ------------------------------------------------------

    # Include the default model configuration in the Optuna study.

    study.enqueue_trial({

        "n_estimators": DEFAULT_MODEL_PARAMS["n_estimators"],

        "learning_rate": DEFAULT_MODEL_PARAMS["learning_rate"],

        "max_depth": DEFAULT_MODEL_PARAMS["max_depth"],

        "min_child_weight": DEFAULT_MODEL_PARAMS["min_child_weight"],

        "subsample": DEFAULT_MODEL_PARAMS["subsample"],

        "colsample_bytree": DEFAULT_MODEL_PARAMS["colsample_bytree"],

        "gamma": DEFAULT_MODEL_PARAMS["gamma"],

        "reg_alpha": DEFAULT_MODEL_PARAMS["reg_alpha"],

        "reg_lambda": DEFAULT_MODEL_PARAMS["reg_lambda"],

        "max_bin": DEFAULT_MODEL_PARAMS["max_bin"],
    })

    # ------------------------------------------------------
    # Initial best model storage
    # ------------------------------------------------------

    # Save the preprocessing optimization winner so that a valid
    # model remains available even if no tuning trial improves it.

    save_model_bundle(
        model=best_model,
        data=data,
        preprocessing_config=best_config,
        model_params=best_params,
        validation_metrics=best_metrics,
        path=output_dir / "best_tuned_model.joblib"
    )

    save_json(
        best_params,
        output_dir / "best_hyperparameters.json"
    )

    save_json(
        best_metrics,
        output_dir / "best_tuned_validation_metrics.json"
    )

    # ------------------------------------------------------
    # Execute hyperparameter optimization
    # ------------------------------------------------------

    tuning_start = time.perf_counter()

    try:

        # Run optimization until the configured time limit is reached.
        # Execute one Optuna trial at a time.
        study.optimize(
            objective,
            timeout=OPTUNA_HOURS * 3600,
            n_jobs=1
        )

    except KeyboardInterrupt:

        # Allow manual interruption while retaining the best model.
        print("\nOptuna stopped manually.")

        print("Keeping the best model found so far.")

    # ------------------------------------------------------
    # Store hyperparameter optimization results
    # ------------------------------------------------------

    # Convert Optuna trial information into a DataFrame.
    optuna_results = study.trials_dataframe()

    # Save all recorded trials.
    optuna_results.to_csv(
        output_dir / "optuna_results.csv",
        index=False
    )

    # Select successfully completed trials.
    completed = optuna_results[
        optuna_results["state"] == "COMPLETE"
    ]

    # Rank completed trials by validation RMSE.
    completed.sort_values("value").to_csv(
        output_dir / "optuna_results_sorted.csv",
        index=False
    )

    # Display the optimization summary.
    print("\nCompleted Optuna trials:", len(completed))

    print("\nBest hyperparameters:")

    print(json.dumps(best_params, indent=4))

    print("\nBest validation metrics:")

    print(json.dumps(best_metrics, indent=4))

    print(
        f"\nHyperparameter optimization duration: "
        f"{(time.perf_counter() - tuning_start) / 60:.2f} minutes"
    )

    # Return the best model, hyperparameters, metrics and prepared dataset.
    return best_model, best_params, best_metrics, data


# ==========================================================
# Main execution pipeline
# ==========================================================

def main():

    # Record the total execution start time.
    start_time = time.perf_counter()

    # Generate a unique identifier for the experiment.
    run_name = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    # Create an experiment-specific directory inside Results/XGBoost.
    # This prevents separate executions from overwriting each other.
    output_dir = RESULTS_DIR / run_name

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    print("Results directory:")

    print(output_dir)

    # ------------------------------------------------------
    # Experiment configuration storage
    # ------------------------------------------------------

    # Save the experiment settings for reproducibility.

    save_json(
        {
            "preprocessing_trials": PREPROCESSING_TRIALS,

            "optuna_hours": OPTUNA_HOURS,

            "base_config": FIXED_DATA_CONFIG,

            "default_model_params": DEFAULT_MODEL_PARAMS,

            "preprocessing_search_space": PREPROCESSING_SEARCH_SPACE,
        },
        output_dir / "experiment_settings.json"
    )

    # ------------------------------------------------------
    # Preprocessing optimization
    # ------------------------------------------------------

    # Evaluate preprocessing configurations and select the model
    # with the lowest validation RMSE.

    best_config, preprocessing_metrics, preprocessing_model = (
        search_preprocessing(output_dir)
    )

    # ------------------------------------------------------
    # Hyperparameter optimization
    # ------------------------------------------------------

    # Optimize XGBoost hyperparameters using the selected
    # preprocessing configuration.

    best_model, best_params, tuned_metrics, data = (
        tune_hyperparameters(
            best_config,
            preprocessing_metrics,
            preprocessing_model,
            output_dir
        )
    )

    # ------------------------------------------------------
    # Final test evaluation
    # ------------------------------------------------------

    # Evaluate the selected models on the test dataset after
    # preprocessing and hyperparameter optimization are complete.

    print("\n" + "=" * 70)
    print("FINAL TEST EVALUATION")
    print("=" * 70)

    # Evaluate the model trained using default hyperparameters.
    preprocessing_test_metrics = evaluate_test(
        preprocessing_model,
        data
    )

    # Evaluate the model trained using optimized hyperparameters.
    tuned_test_metrics = evaluate_test(
        best_model,
        data
    )

    # ------------------------------------------------------
    # Model performance comparison
    # ------------------------------------------------------

    # Compare model performance before and after hyperparameter
    # optimization on both validation and test datasets.

    comparison = pd.DataFrame([

        {
            "Model": "Before Optuna",
            "Dataset": "Validation",
            **preprocessing_metrics
        },

        {
            "Model": "Before Optuna",
            "Dataset": "Test",
            **preprocessing_test_metrics
        },

        {
            "Model": "After Optuna",
            "Dataset": "Validation",
            **tuned_metrics
        },

        {
            "Model": "After Optuna",
            "Dataset": "Test",
            **tuned_test_metrics
        },

    ])

    print("\nFinal comparison:")

    print(comparison.to_string(index=False))

    # Save the performance comparison.
    comparison.to_csv(
        output_dir / "final_comparison.csv",
        index=False
    )

    # ------------------------------------------------------
    # Validation RMSE improvement
    # ------------------------------------------------------

    # Calculate the percentage reduction in validation RMSE
    # achieved through hyperparameter optimization.

    improvement = (
        (
            preprocessing_metrics["RMSE"]
            - tuned_metrics["RMSE"]
        )
        / preprocessing_metrics["RMSE"]
        * 100
    )

    print(
        f"\nValidation RMSE improvement from Optuna: "
        f"{improvement:.2f}%"
    )

    # ------------------------------------------------------
    # Final model storage
    # ------------------------------------------------------

    # Save the best trained model together with the optimal
    # preprocessing configuration and hyperparameters.

    save_model_bundle(
        model=best_model,
        data=data,
        preprocessing_config=best_config,
        model_params=best_params,
        validation_metrics=tuned_metrics,
        path=output_dir / "best_model.joblib"
    )

    # ------------------------------------------------------
    # Final experiment summary
    # ------------------------------------------------------

    # Save the optimal configuration, evaluation metrics,
    # performance improvement and total execution time.

    save_json(
        {
            "preprocessing_config": best_config,

            "hyperparameters": best_params,

            "before_optuna": {
                "validation": preprocessing_metrics,
                "test": preprocessing_test_metrics,
            },

            "after_optuna": {
                "validation": tuned_metrics,
                "test": tuned_test_metrics,
            },

            "validation_improvement_percent": improvement,

            "total_seconds": time.perf_counter() - start_time,
        },
        output_dir / "final_results.json"
    )

    print(
        f"\nTotal execution time: "
        f"{(time.perf_counter() - start_time) / 3600:.2f} hours"
    )

    print("\nAll results saved in:")

    print(output_dir)


# ==========================================================
# Program entry point
# ==========================================================

if __name__ == "__main__":
    main()
