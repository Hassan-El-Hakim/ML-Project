import argparse
import json
import random
import time
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import optuna

from sklearn.svm import SVR
from sklearn.preprocessing import (
    StandardScaler,
    MinMaxScaler,
    RobustScaler
)

from notebooks.regression_data_preparation import prepare_data

from notebooks.regression_training import (
    RANDOM_STATE,
    DEFAULT_PREPROCESSING_CONFIG,
    INDIVIDUAL_EXPERIMENTS,
    complete_config,
    sample_preprocessing_changes,
    fit_weighted_model,
    evaluate_validation,
    evaluate_test,
    save_json,
    save_model_bundle
)


# ============================================================
# Experiment settings
# ============================================================

PREPROCESSING_MINUTES = 30
OPTUNA_HOURS = 1

PREVIOUS_CONFIGURATIONS = 10
INDIVIDUAL_TRIALS = 19

SCALING_STRATEGIES = [
    "standard",
    "minmax",
    "robust"
]

RESULTS_DIR = (
    Path(__file__).resolve().parent
    / "Results"
    / "SVR"
)

XGBOOST_RESULTS_DIR = (
    Path(__file__).resolve().parent
    / "Results"
    / "XGBoost"
)


# ============================================================
# Default SVR hyperparameters
# ============================================================

DEFAULT_MODEL_PARAMS = {
    "kernel": "rbf",
    "C": 1.0,
    "epsilon": 0.1,
    "gamma": "scale",
    "degree": 3,
    "coef0": 0.0,
    "tol": 0.001,
    "shrinking": True,
    "cache_size": 1024,
    "max_iter": 100_000
}


# ============================================================
# Complete preprocessing configuration
# ============================================================

def complete_svr_config(
    changes,
    scaling_strategy="standard"
):

    config = complete_config(changes)

    # Scaling is applied separately for SVR
    config["scaling_strategy"] = "none"

    config["svr_scaling_strategy"] = scaling_strategy

    return config


# ============================================================
# Load previously successful preprocessing configurations
# ============================================================

def load_previous_configurations():

    previous_results = []

    if not XGBOOST_RESULTS_DIR.exists():
        return []

    for results_path in XGBOOST_RESULTS_DIR.rglob(
        "preprocessing_results_sorted.csv"
    ):

        try:

            results = pd.read_csv(results_path)

            required_columns = {
                "RMSE",
                "config"
            }

            if not required_columns.issubset(results.columns):
                continue

            for _, row in results.head(
                PREVIOUS_CONFIGURATIONS
            ).iterrows():

                config = json.loads(row["config"])

                previous_results.append({
                    "RMSE": float(row["RMSE"]),
                    "config": config
                })

        except (
            OSError,
            ValueError,
            KeyError,
            TypeError
        ) as error:

            print(
                f"Could not read {results_path}: {error}"
            )

    # Rank previous configurations by validation RMSE
    previous_results.sort(
        key=lambda result: result["RMSE"]
    )

    configurations = []

    seen_configs = set()

    for result in previous_results:

        config = complete_svr_config(
            result["config"]
        )

        config_key = json.dumps(
            config,
            sort_keys=True
        )

        if config_key in seen_configs:
            continue

        seen_configs.add(config_key)

        configurations.append(config)

        if len(configurations) >= PREVIOUS_CONFIGURATIONS:
            break

    return configurations


# ============================================================
# Generate preprocessing experiments
# ============================================================

def build_svr_preprocessing_trials():

    rng = random.Random(RANDOM_STATE)

    seen_configs = set()

    def create_trial(
        name,
        changes,
        scaling_strategy="standard"
    ):

        config = complete_svr_config(
            changes,
            scaling_strategy
        )

        config_key = json.dumps(
            config,
            sort_keys=True
        )

        if config_key in seen_configs:
            return None

        seen_configs.add(config_key)

        return name, config

    # Default baseline
    yield create_trial(
        "baseline",
        {}
    )

    # Previously successful configurations
    previous_configs = load_previous_configurations()

    # Individual preprocessing experiments
    individual_experiments = [
        (
            "scaling_minmax",
            {},
            "minmax"
        ),
        (
            "scaling_robust",
            {},
            "robust"
        )
    ]

    individual_experiments.extend([
        (
            name,
            changes,
            "standard"
        )
        for name, changes in INDIVIDUAL_EXPERIMENTS
    ])

    individual_experiments = individual_experiments[
        :INDIVIDUAL_TRIALS
    ]

    # Interleave previous and individual configurations
    initial_trials = []

    for i in range(
        max(
            len(previous_configs),
            len(individual_experiments)
        )
    ):

        if i < len(previous_configs):

            initial_trials.append((
                f"previous_{i + 1:03d}",
                previous_configs[i],
                "standard"
            ))

        if i < len(individual_experiments):

            initial_trials.append(
                individual_experiments[i]
            )

    random_number = 0

    # Continue generating configurations until the time budget ends
    while True:

        # Alternate predefined and random configurations
        if initial_trials:

            trial = create_trial(
                *initial_trials.pop(0)
            )

            if trial is not None:
                yield trial

        # Random preprocessing configuration
        changes = sample_preprocessing_changes(rng)

        # Random scaling strategy
        scaling_strategy = rng.choice(
            SCALING_STRATEGIES
        )

        random_number += 1

        trial = create_trial(
            f"random_{random_number:04d}",
            changes,
            scaling_strategy
        )

        if trial is not None:
            yield trial


# ============================================================
# Prepare and scale data for SVR
# ============================================================

def prepare_svr_data(config):

    preprocessing_config = config.copy()

    scaling_strategy = preprocessing_config.pop(
        "svr_scaling_strategy",
        "standard"
    )

    # Disable scaling in the original preparation function
    preprocessing_config["scaling_strategy"] = "none"

    data = prepare_data(
        **preprocessing_config
    )

    scalers = {
        "standard": StandardScaler,
        "minmax": MinMaxScaler,
        "robust": RobustScaler
    }

    if scaling_strategy not in scalers:

        raise ValueError(
            f"Unsupported scaling strategy: {scaling_strategy}"
        )

    scaler = scalers[scaling_strategy]()

    feature_names = list(
        data["X_train"].columns
    )

    # Fit the scaler using training data only
    X_train_scaled = scaler.fit_transform(
        data["X_train"]
    )

    # Transform validation and test data
    X_validation_scaled = scaler.transform(
        data["X_validation"]
    )

    X_test_scaled = scaler.transform(
        data["X_test"]
    )

    data["X_train"] = pd.DataFrame(
        X_train_scaled,
        columns=feature_names,
        index=data["X_train"].index
    )

    data["X_validation"] = pd.DataFrame(
        X_validation_scaled,
        columns=feature_names,
        index=data["X_validation"].index
    )

    data["X_test"] = pd.DataFrame(
        X_test_scaled,
        columns=feature_names,
        index=data["X_test"].index
    )

    # Store the fitted scaler for future predictions
    data["scaler"] = scaler

    data["scaled_columns"] = feature_names

    data["feature_names"] = feature_names

    data["svr_scaling_strategy"] = scaling_strategy

    return data


# ============================================================
# Train SVR model
# ============================================================

def train_model(
    data,
    model_params
):
    return fit_weighted_model(SVR, data, model_params)


# ============================================================
# Preprocessing optimization
# ============================================================

def search_preprocessing(output_dir):

    print("\n" + "=" * 70)
    print("SVR PREPROCESSING OPTIMIZATION")
    print("=" * 70)

    trials_path = (
        output_dir
        / "preprocessing_trials.json"
    )

    results_path = (
        output_dir
        / "preprocessing_results.csv"
    )

    best_model_path = (
        output_dir
        / "best_preprocessing_model.joblib"
    )

    time_path = (
        output_dir
        / "preprocessing_time.json"
    )

    # Restore previously generated configurations
    if trials_path.exists():

        with open(
            trials_path,
            "r",
            encoding="utf-8"
        ) as file:

            trials = json.load(file)

    else:

        trials = []

        save_json(
            trials,
            trials_path
        )

    generator = build_svr_preprocessing_trials()

    seen_configs = {
        json.dumps(
            config,
            sort_keys=True
        )
        for _, config in trials
    }

    # Restore saved configurations before generating new ones
    def pending_trials():

        yield from trials.copy()

        for name, config in generator:

            config_key = json.dumps(
                config,
                sort_keys=True
            )

            if config_key in seen_configs:
                continue

            seen_configs.add(config_key)

            trials.append(
                (name, config)
            )

            save_json(
                trials,
                trials_path
            )

            yield name, config

    results = []

    completed_trials = set()

    best_rmse = float("inf")

    best_config = None

    best_metrics = None

    best_model = None

    best_name = None

    # Restore previously completed experiments
    if results_path.exists():

        previous_results = pd.read_csv(
            results_path
        )

        results = previous_results.to_dict(
            orient="records"
        )

        completed_trials = set(
            previous_results["trial"].astype(int)
        )

    # Restore the previously saved best model
    if best_model_path.exists():

        bundle = joblib.load(
            best_model_path
        )

        best_model = bundle["model"]

        best_config = bundle["preprocessing_config"]

        best_metrics = bundle["validation_metrics"]

        best_rmse = best_metrics["RMSE"]

    # Recover the best model if necessary
    if results:

        best_result = min(
            results,
            key=lambda result: result["RMSE"]
        )

        best_name = best_result["name"]

        if (
            best_model is None
            or best_result["RMSE"] < best_rmse
        ):

            best_config = json.loads(
                best_result["config"]
            )

            recovered_data = prepare_svr_data(
                best_config
            )

            best_model = train_model(
                recovered_data,
                DEFAULT_MODEL_PARAMS
            )

            best_metrics = evaluate_validation(
                best_model,
                recovered_data
            )

            best_rmse = best_metrics["RMSE"]

            save_model_bundle(
                model=best_model,
                data=recovered_data,
                preprocessing_config=best_config,
                model_params=DEFAULT_MODEL_PARAMS,
                validation_metrics=best_metrics,
                path=best_model_path
            )

    if best_metrics is not None:

        save_json(
            best_config,
            output_dir / "best_preprocessing_config.json"
        )

        save_json(
            best_metrics,
            output_dir / "best_preprocessing_metrics.json"
        )

    # Restore previously consumed preprocessing time
    previous_seconds = sum(
        float(result["total_seconds"])
        for result in results
    )

    if time_path.exists():

        with open(
            time_path,
            "r",
            encoding="utf-8"
        ) as file:

            saved_time = json.load(file)

        previous_seconds = max(
            previous_seconds,
            float(saved_time["elapsed_seconds"])
        )

    time_budget = PREPROCESSING_MINUTES * 60

    remaining_seconds = max(
        0,
        time_budget - previous_seconds
    )

    print(
        f"\nPreprocessing time budget: "
        f"{PREPROCESSING_MINUTES} minutes"
    )

    print(
        f"Previously completed experiments: "
        f"{len(completed_trials)}"
    )

    print(
        f"Previously consumed time: "
        f"{previous_seconds / 60:.2f} minutes"
    )

    print(
        f"Remaining time: "
        f"{remaining_seconds / 60:.2f} minutes"
    )

    search_start = time.perf_counter()

    interrupted = False

    def get_elapsed_seconds():

        return (
            previous_seconds
            + time.perf_counter()
            - search_start
        )

    def save_elapsed_time():

        save_json(
            {
                "elapsed_seconds": get_elapsed_seconds(),

                "time_budget_seconds": time_budget,

                "completed_trials": len(completed_trials)
            },
            time_path
        )

    try:

        for number, (name, config) in enumerate(
            pending_trials(),
            start=1
        ):

            # Skip completed experiments
            if number in completed_trials:
                continue

            # Stop starting new trials when the time budget expires
            if (
                get_elapsed_seconds() >= time_budget
                and best_model is not None
            ):

                print(
                    "\nPreprocessing time budget reached."
                )

                break

            trial_start = time.perf_counter()

            remaining_seconds = max(
                0,
                time_budget - get_elapsed_seconds()
            )

            print(
                f"\nTrial {number:04d}: "
                f"Starting {name}...",
                flush=True
            )

            print(
                f"Remaining preprocessing time: "
                f"{remaining_seconds / 60:.2f} minutes"
            )

            # Prepare data
            data = prepare_svr_data(
                config
            )

            training_start = time.perf_counter()

            # Train using fixed SVR hyperparameters
            model = train_model(
                data,
                DEFAULT_MODEL_PARAMS
            )

            training_seconds = (
                time.perf_counter()
                - training_start
            )

            # Evaluate validation performance
            metrics = evaluate_validation(
                model,
                data
            )

            elapsed = (
                time.perf_counter()
                - trial_start
            )

            converged = bool(
                model.fit_status_ == 0
            )

            # Reject non-finite evaluation metrics
            if not all(
                np.isfinite(value)
                for value in metrics.values()
            ):

                raise ValueError(
                    f"Non-finite metrics in trial {number}."
                )

            result = {
                "trial": number,

                "name": name,

                **metrics,

                "scaling": config["svr_scaling_strategy"],

                "training_rows": len(
                    data["X_train"]
                ),

                "number_of_features": (
                    data["X_train"].shape[1]
                ),

                "support_vectors": int(
                    model.n_support_.sum()
                ),

                "converged": converged,

                "solver_iterations": int(
                    model.n_iter_
                ),

                "training_seconds": training_seconds,

                "total_seconds": elapsed,

                "config": json.dumps(config)
            }

            # Save the completed experiment
            pd.DataFrame([result]).to_csv(
                results_path,
                mode="a",
                header=not results_path.exists(),
                index=False
            )

            results.append(result)

            completed_trials.add(number)

            # Check whether this is the best model
            is_best = metrics["RMSE"] < best_rmse

            if is_best:

                best_rmse = metrics["RMSE"]

                best_config = config.copy()

                best_metrics = metrics.copy()

                best_model = model

                best_name = name

                # Save the best model immediately
                save_model_bundle(
                    model=best_model,
                    data=data,
                    preprocessing_config=best_config,
                    model_params=DEFAULT_MODEL_PARAMS,
                    validation_metrics=best_metrics,
                    path=best_model_path
                )

                save_json(
                    best_config,
                    output_dir / "best_preprocessing_config.json"
                )

                save_json(
                    best_metrics,
                    output_dir / "best_preprocessing_metrics.json"
                )

            save_elapsed_time()

            best_marker = (
                " <-- NEW BEST"
                if is_best
                else ""
            )

            print(
                f"RMSE={metrics['RMSE']:.6f}, "
                f"MAE={metrics['MAE']:.6f}, "
                f"R2={metrics['R2']:.6f}, "
                f"Features={data['X_train'].shape[1]}, "
                f"Support vectors={model.n_support_.sum()}, "
                f"Converged={converged}, "
                f"Iterations={model.n_iter_}, "
                f"Training={training_seconds:.2f}s, "
                f"Total={elapsed:.2f}s"
                f"{best_marker}"
            )

            remaining_seconds = max(
                0,
                time_budget - get_elapsed_seconds()
            )

            print(
                f"Completed experiments: "
                f"{len(completed_trials)}"
            )

            print(
                f"Remaining preprocessing time: "
                f"{remaining_seconds / 60:.2f} minutes"
            )

            if get_elapsed_seconds() >= time_budget:

                print(
                    "\nPreprocessing time budget reached."
                )

                break

    except KeyboardInterrupt:

        interrupted = True

        print(
            "\nPreprocessing optimization interrupted."
        )

        print(
            "Completed experiments have been saved."
        )

    finally:

        save_elapsed_time()

        if results:

            pd.DataFrame(results).sort_values(
                "RMSE"
            ).to_csv(
                output_dir / "preprocessing_results_sorted.csv",
                index=False
            )

    if interrupted:
        return None

    if best_model is None:

        raise RuntimeError(
            "No valid SVR model was trained."
        )

    # Sort experiments by validation RMSE
    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        "RMSE"
    )

    results_df.to_csv(
        output_dir / "preprocessing_results_sorted.csv",
        index=False
    )

    print("\n" + "=" * 70)
    print("PREPROCESSING OPTIMIZATION RESULTS")
    print("=" * 70)

    print(
        f"\nCompleted experiments: "
        f"{len(completed_trials)}"
    )

    print("\nTop 10 preprocessing configurations:")

    print(
        results_df[
            [
                "trial",
                "name",
                "scaling",
                "number_of_features",
                "support_vectors",
                "converged",
                "RMSE",
                "MAE",
                "R2",
                "total_seconds"
            ]
        ].head(10).round(4).to_string(
            index=False
        )
    )

    print(f"\nBest experiment: {best_name}")

    print(f"Best validation RMSE: {best_rmse:.6f}")

    print("\nBest preprocessing configuration:")

    print(
        json.dumps(
            best_config,
            indent=4
        )
    )

    print(
        f"\nTotal preprocessing search time: "
        f"{get_elapsed_seconds() / 60:.2f} minutes"
    )

    return (
        best_config,
        best_metrics,
        best_model
    )


# ============================================================
# SVR hyperparameter search space
# ============================================================

def suggest_hyperparameters(trial):

    kernel = trial.suggest_categorical(
        "kernel",
        [
            "rbf",
            "linear",
            "poly",
            "sigmoid"
        ]
    )

    params = {
        "kernel": kernel,

        "C": trial.suggest_float(
            "C",
            0.01,
            1000.0,
            log=True
        ),

        "epsilon": trial.suggest_float(
            "epsilon",
            0.001,
            10.0,
            log=True
        ),

        "tol": trial.suggest_float(
            "tol",
            0.0001,
            0.01,
            log=True
        ),

        "shrinking": trial.suggest_categorical(
            "shrinking",
            [True, False]
        )
    }

    # Gamma is irrelevant for the linear kernel
    if kernel in [
        "rbf",
        "poly",
        "sigmoid"
    ]:

        gamma_strategy = trial.suggest_categorical(
            "gamma_strategy",
            [
                "scale",
                "auto",
                "numerical"
            ]
        )

        if gamma_strategy == "numerical":

            params["gamma"] = trial.suggest_float(
                "gamma_value",
                0.00001,
                10.0,
                log=True
            )

        else:

            params["gamma"] = gamma_strategy

    # Polynomial degree is only relevant for poly
    if kernel == "poly":

        params["degree"] = trial.suggest_int(
            "degree",
            2,
            5
        )

    # Coefficient is relevant for poly and sigmoid
    if kernel in [
        "poly",
        "sigmoid"
    ]:

        params["coef0"] = trial.suggest_float(
            "coef0",
            0.0,
            10.0
        )

    return params


# ============================================================
# SVR hyperparameter optimization
# ============================================================

def tune_hyperparameters(
    best_config,
    preprocessing_metrics,
    preprocessing_model,
    output_dir
):

    print("\n" + "=" * 70)
    print("SVR HYPERPARAMETER OPTIMIZATION")
    print("=" * 70)

    # Prepare the best dataset once
    data = prepare_svr_data(
        best_config
    )

    best_rmse = preprocessing_metrics["RMSE"]

    best_model = preprocessing_model

    best_params = DEFAULT_MODEL_PARAMS.copy()

    best_metrics = preprocessing_metrics.copy()

    tuned_model_path = (
        output_dir
        / "best_tuned_model.joblib"
    )

    time_path = (
        output_dir
        / "optuna_time.json"
    )

    # Restore the best tuned model if resuming
    if tuned_model_path.exists():

        bundle = joblib.load(
            tuned_model_path
        )

        saved_metrics = bundle["validation_metrics"]

        saved_config = bundle["preprocessing_config"]

        if json.dumps(
            saved_config,
            sort_keys=True
        ) != json.dumps(
            best_config,
            sort_keys=True
        ):

            raise ValueError(
                "The saved Optuna model uses a different "
                "preprocessing configuration."
            )

        if saved_metrics["RMSE"] < best_rmse:

            best_model = bundle["model"]

            best_params = bundle["model_params"]

            best_metrics = saved_metrics

            best_rmse = best_metrics["RMSE"]

    def objective(trial):

        nonlocal best_rmse
        nonlocal best_model
        nonlocal best_params
        nonlocal best_metrics

        trial_start = time.perf_counter()

        params = DEFAULT_MODEL_PARAMS.copy()

        params.update(
            suggest_hyperparameters(trial)
        )

        print(
            f"\nStarting Optuna trial {trial.number + 1} "
            f"with kernel={params['kernel']}",
            flush=True
        )

        training_start = time.perf_counter()

        # Train model
        model = train_model(
            data,
            params
        )

        training_seconds = (
            time.perf_counter()
            - training_start
        )

        # Evaluate validation performance
        metrics = evaluate_validation(
            model,
            data
        )

        elapsed = (
            time.perf_counter()
            - trial_start
        )

        converged = bool(
            model.fit_status_ == 0
        )

        # Reject invalid metric values
        if not all(
            np.isfinite(value)
            for value in metrics.values()
        ):

            raise optuna.TrialPruned(
                "Non-finite evaluation metrics."
            )

        trial.set_user_attr(
            "MAE",
            metrics["MAE"]
        )

        trial.set_user_attr(
            "MSE",
            metrics["MSE"]
        )

        trial.set_user_attr(
            "R2",
            metrics["R2"]
        )

        trial.set_user_attr(
            "support_vectors",
            int(model.n_support_.sum())
        )

        trial.set_user_attr(
            "converged",
            converged
        )

        trial.set_user_attr(
            "solver_iterations",
            int(model.n_iter_)
        )

        trial.set_user_attr(
            "training_seconds",
            training_seconds
        )

        trial.set_user_attr(
            "total_seconds",
            elapsed
        )

        is_best = metrics["RMSE"] < best_rmse

        if is_best:

            best_rmse = metrics["RMSE"]

            best_model = model

            best_params = params.copy()

            best_metrics = metrics.copy()

            # Save the new best model immediately
            save_model_bundle(
                model=best_model,
                data=data,
                preprocessing_config=best_config,
                model_params=best_params,
                validation_metrics=best_metrics,
                path=tuned_model_path
            )

            save_json(
                best_params,
                output_dir / "best_hyperparameters.json"
            )

            save_json(
                best_metrics,
                output_dir / "best_tuned_validation_metrics.json"
            )

        best_marker = (
            " <-- NEW BEST"
            if is_best
            else ""
        )

        print(
            f"Trial {trial.number + 1:04d}: "
            f"Kernel={params['kernel']}, "
            f"RMSE={metrics['RMSE']:.6f}, "
            f"MAE={metrics['MAE']:.6f}, "
            f"R2={metrics['R2']:.6f}, "
            f"Support vectors={model.n_support_.sum()}, "
            f"Converged={converged}, "
            f"Iterations={model.n_iter_}, "
            f"Training={training_seconds:.2f}s, "
            f"Total={elapsed:.2f}s"
            f"{best_marker}"
        )

        return metrics["RMSE"]

    # Reduce Optuna logging
    optuna.logging.set_verbosity(
        optuna.logging.WARNING
    )

    # Create or restore the optimization study
    study = optuna.create_study(

        study_name="svr_hyperparameter_search",

        direction="minimize",

        sampler=optuna.samplers.TPESampler(
            seed=RANDOM_STATE,
            n_startup_trials=10
        ),

        storage=(
            "sqlite:///"
            + (output_dir / "optuna_study.db").as_posix()
        ),

        load_if_exists=True
    )

    # Save the initial or restored best model
    save_model_bundle(
        model=best_model,
        data=data,
        preprocessing_config=best_config,
        model_params=best_params,
        validation_metrics=best_metrics,
        path=tuned_model_path
    )

    save_json(
        best_params,
        output_dir / "best_hyperparameters.json"
    )

    save_json(
        best_metrics,
        output_dir / "best_tuned_validation_metrics.json"
    )

    # Restore previously consumed Optuna time
    previous_seconds = sum(
        trial.duration.total_seconds()
        for trial in study.trials
        if trial.duration is not None
    )

    if time_path.exists():

        with open(
            time_path,
            "r",
            encoding="utf-8"
        ) as file:

            saved_time = json.load(file)

        previous_seconds = max(
            previous_seconds,
            float(saved_time["elapsed_seconds"])
        )

    time_budget = OPTUNA_HOURS * 3600

    remaining_seconds = max(
        0,
        time_budget - previous_seconds
    )

    print(
        f"\nOptuna time budget: {OPTUNA_HOURS} hour(s)"
    )

    print(
        f"Previously consumed time: "
        f"{previous_seconds / 60:.2f} minutes"
    )

    print(
        f"Remaining tuning time: "
        f"{remaining_seconds / 60:.2f} minutes"
    )

    search_start = time.perf_counter()

    interrupted = False

    def save_optuna_progress(study, trial=None):

        elapsed_seconds = (
            previous_seconds
            + time.perf_counter()
            - search_start
        )

        save_json(
            {
                "elapsed_seconds": elapsed_seconds,

                "time_budget_seconds": time_budget,

                "total_trials": len(study.trials)
            },
            time_path
        )

        optuna_results = study.trials_dataframe()

        optuna_results.to_csv(
            output_dir / "optuna_results.csv",
            index=False
        )

        if not optuna_results.empty:

            completed_results = optuna_results[
                optuna_results["state"] == "COMPLETE"
            ].copy()

            completed_results = completed_results.sort_values(
                "value"
            )

        else:

            completed_results = optuna_results.copy()

        completed_results.to_csv(
            output_dir / "optuna_results_sorted.csv",
            index=False
        )

        remaining = max(
            0,
            time_budget - elapsed_seconds
        )

        if trial is not None:

            print(
                f"Remaining Optuna time: "
                f"{remaining / 60:.2f} minutes"
            )

    try:

        if remaining_seconds > 0:

            study.optimize(
                objective,
                timeout=remaining_seconds,
                n_jobs=1,
                callbacks=[save_optuna_progress]
            )

    except KeyboardInterrupt:

        interrupted = True

        print(
            "\nHyperparameter optimization interrupted."
        )

    finally:

        save_optuna_progress(study)

    if interrupted:
        return None

    # Export all Optuna trials
    optuna_results = study.trials_dataframe()

    if not optuna_results.empty:

        completed_results = optuna_results[
            optuna_results["state"] == "COMPLETE"
        ].copy()

        completed_results = completed_results.sort_values(
            "value"
        )

    else:

        completed_results = optuna_results.copy()

    print("\n" + "=" * 70)
    print("HYPERPARAMETER OPTIMIZATION RESULTS")
    print("=" * 70)

    print(
        f"\nCompleted trials: {len(completed_results)}"
    )

    print(
        f"Best validation RMSE: {best_rmse:.6f}"
    )

    print("\nBest hyperparameters:")

    print(
        json.dumps(
            best_params,
            indent=4
        )
    )

    print(
        f"\nTotal optimization time: "
        f"{(previous_seconds + time.perf_counter() - search_start) / 60:.2f} minutes"
    )

    return (
        best_model,
        best_params,
        best_metrics,
        data
    )


# ============================================================
# Resume command
# ============================================================

def print_resume_command(output_dir):

    print(
        "\nResume this experiment using:"
    )

    print(
        "python -m "
        "notebooks.models.regression.train_svr_regression "
        f'--resume "{output_dir}"'
    )


# ============================================================
# Main experiment
# ============================================================

def main():

    experiment_start = time.perf_counter()

    parser = argparse.ArgumentParser(
        description="SVR regression optimization"
    )

    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Resume an existing experiment directory"
    )

    args = parser.parse_args()

    # Create a new experiment or resume an existing one
    if args.resume:

        output_dir = Path(
            args.resume
        ).resolve()

        if not output_dir.is_dir():

            raise FileNotFoundError(
                f"Experiment directory not found: {output_dir}"
            )

        if not (
            output_dir / "preprocessing_trials.json"
        ).exists():

            raise FileNotFoundError(
                "The selected directory contains no saved trials."
            )

    else:

        run_name = datetime.now().strftime(
            "%Y%m%d_%H%M%S_%f"
        )

        output_dir = RESULTS_DIR / run_name

        output_dir.mkdir(
            parents=True,
            exist_ok=True
        )

    print("=" * 70)
    print("SUPPORT VECTOR REGRESSION")
    print("=" * 70)

    print(f"\nResults directory:\n{output_dir}")

    print(
        f"\nPreprocessing duration: "
        f"{PREPROCESSING_MINUTES} minutes"
    )

    print(
        f"Optuna duration: "
        f"{OPTUNA_HOURS} hour(s)"
    )

    print(
        f"Total target duration: "
        f"{PREPROCESSING_MINUTES + OPTUNA_HOURS * 60} minutes"
    )

    settings_path = (
        output_dir
        / "experiment_settings.json"
    )

    if not settings_path.exists():

        save_json(
            {
                "preprocessing_minutes": PREPROCESSING_MINUTES,

                "optuna_hours": OPTUNA_HOURS,

                "random_state": RANDOM_STATE,

                "previous_configurations": PREVIOUS_CONFIGURATIONS,

                "individual_trials": INDIVIDUAL_TRIALS,

                "scaling_strategies": SCALING_STRATEGIES,

                "default_preprocessing_config": (
                    DEFAULT_PREPROCESSING_CONFIG
                ),

                "default_model_params": DEFAULT_MODEL_PARAMS
            },
            settings_path
        )

    # ========================================================
    # Preprocessing optimization
    # ========================================================

    preprocessing_result = search_preprocessing(
        output_dir
    )

    # Stop if preprocessing was interrupted
    if preprocessing_result is None:

        print_resume_command(
            output_dir
        )

        return

    (
        best_config,
        preprocessing_metrics,
        preprocessing_model
    ) = preprocessing_result

    # ========================================================
    # Hyperparameter optimization
    # ========================================================

    tuning_result = tune_hyperparameters(
        best_config,
        preprocessing_metrics,
        preprocessing_model,
        output_dir
    )

    # Stop if hyperparameter optimization was interrupted
    if tuning_result is None:

        print_resume_command(
            output_dir
        )

        return

    (
        tuned_model,
        tuned_params,
        tuned_metrics,
        data
    ) = tuning_result

    # ========================================================
    # Final test evaluation
    # ========================================================

    print("\n" + "=" * 70)
    print("FINAL TEST EVALUATION")
    print("=" * 70)

    preprocessing_test_metrics = evaluate_test(
        preprocessing_model,
        data
    )

    tuned_test_metrics = evaluate_test(
        tuned_model,
        data
    )

    comparison = pd.DataFrame([

        {
            "model": "SVR before Optuna",
            "dataset": "Validation",
            **preprocessing_metrics
        },

        {
            "model": "SVR before Optuna",
            "dataset": "Test",
            **preprocessing_test_metrics
        },

        {
            "model": "SVR after Optuna",
            "dataset": "Validation",
            **tuned_metrics
        },

        {
            "model": "SVR after Optuna",
            "dataset": "Test",
            **tuned_test_metrics
        }
    ])

    comparison.to_csv(
        output_dir / "final_comparison.csv",
        index=False
    )

    print("\nFinal comparison:")

    print(
        comparison.round(6).to_string(
            index=False
        )
    )

    # Calculate validation RMSE improvement
    if preprocessing_metrics["RMSE"] > 0:

        improvement = (
            (
                preprocessing_metrics["RMSE"]
                - tuned_metrics["RMSE"]
            )
            / preprocessing_metrics["RMSE"]
            * 100
        )

    else:

        improvement = 0.0

    # Save the final model
    save_model_bundle(
        model=tuned_model,
        data=data,
        preprocessing_config=best_config,
        model_params=tuned_params,
        validation_metrics=tuned_metrics,
        path=output_dir / "best_model.joblib"
    )

    # Read cumulative preprocessing time
    with open(
        output_dir / "preprocessing_time.json",
        "r",
        encoding="utf-8"
    ) as file:

        preprocessing_seconds = json.load(
            file
        )["elapsed_seconds"]

    # Read cumulative Optuna time
    with open(
        output_dir / "optuna_time.json",
        "r",
        encoding="utf-8"
    ) as file:

        optuna_seconds = json.load(
            file
        )["elapsed_seconds"]

    total_seconds = (
        time.perf_counter()
        - experiment_start
    )

    preprocessing_results = pd.read_csv(
        output_dir / "preprocessing_results.csv"
    )

    optuna_results = pd.read_csv(
        output_dir / "optuna_results.csv"
    )

    completed_optuna_trials = (
        int(
            (optuna_results["state"] == "COMPLETE").sum()
        )
        if "state" in optuna_results.columns
        else 0
    )

    # Save final experiment information
    save_json(
        {
            "preprocessing_config": best_config,

            "hyperparameters": tuned_params,

            "number_of_features": (
                data["X_train"].shape[1]
            ),

            "training_rows": len(
                data["X_train"]
            ),

            "scaling_strategy": (
                best_config["svr_scaling_strategy"]
            ),

            "preprocessing_experiments": len(
                preprocessing_results
            ),

            "optuna_experiments": completed_optuna_trials,

            "before_optuna": {

                "validation": preprocessing_metrics,

                "test": preprocessing_test_metrics,

                "support_vectors": int(
                    preprocessing_model.n_support_.sum()
                ),

                "converged": bool(
                    preprocessing_model.fit_status_ == 0
                ),

                "solver_iterations": int(
                    preprocessing_model.n_iter_
                )
            },

            "after_optuna": {

                "validation": tuned_metrics,

                "test": tuned_test_metrics,

                "support_vectors": int(
                    tuned_model.n_support_.sum()
                ),

                "converged": bool(
                    tuned_model.fit_status_ == 0
                ),

                "solver_iterations": int(
                    tuned_model.n_iter_
                )
            },

            "validation_improvement_percent": improvement,

            "preprocessing_seconds": preprocessing_seconds,

            "optuna_seconds": optuna_seconds,

            "total_optimization_seconds": (
                preprocessing_seconds
                + optuna_seconds
            ),

            "total_seconds_this_run": total_seconds
        },
        output_dir / "final_results.json"
    )

    print("\n" + "=" * 70)
    print("EXPERIMENT SUMMARY")
    print("=" * 70)

    print(
        f"\nPreprocessing experiments: "
        f"{len(preprocessing_results)}"
    )

    print(
        f"Completed Optuna experiments: "
        f"{completed_optuna_trials}"
    )

    print(
        f"Number of features: "
        f"{data['X_train'].shape[1]}"
    )

    print(
        f"Best scaling strategy: "
        f"{best_config['svr_scaling_strategy']}"
    )

    print(
        f"Best kernel: "
        f"{tuned_params['kernel']}"
    )

    print(
        f"Validation RMSE before Optuna: "
        f"{preprocessing_metrics['RMSE']:.6f}"
    )

    print(
        f"Validation RMSE after Optuna: "
        f"{tuned_metrics['RMSE']:.6f}"
    )

    print(
        f"Test RMSE before Optuna: "
        f"{preprocessing_test_metrics['RMSE']:.6f}"
    )

    print(
        f"Test RMSE after Optuna: "
        f"{tuned_test_metrics['RMSE']:.6f}"
    )

    print(
        f"Validation RMSE improvement: "
        f"{improvement:.2f}%"
    )

    print(
        f"\nPreprocessing time: "
        f"{preprocessing_seconds / 60:.2f} minutes"
    )

    print(
        f"Optuna time: "
        f"{optuna_seconds / 60:.2f} minutes"
    )

    print(
        f"Total optimization time: "
        f"{(preprocessing_seconds + optuna_seconds) / 60:.2f} minutes"
    )

    print(
        f"Execution time for this run: "
        f"{total_seconds / 60:.2f} minutes"
    )

    print(
        f"\nResults saved to:\n{output_dir}"
    )


if __name__ == "__main__":
    main()
