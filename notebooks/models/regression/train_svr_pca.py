import json
import time
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import optuna
import pandas as pd
from sklearn.decomposition import PCA

from notebooks.regression_training import (
    RANDOM_STATE,
    evaluate_validation,
    evaluate_test,
    save_json,
    build_model_bundle
)

from notebooks.models.regression.train_svr_regression import (
    DEFAULT_MODEL_PARAMS,
    prepare_svr_data,
    train_model,
    suggest_hyperparameters
)


# ============================================================
# Experiment settings
# ============================================================

OPTUNA_HOURS = 1

# Override the iteration limit for SVR PCA only.
DEFAULT_MODEL_PARAMS = DEFAULT_MODEL_PARAMS.copy()
DEFAULT_MODEL_PARAMS["max_iter"] = 200_000

PCA_VARIANCES = [
    0.80,
    0.90,
    0.95,
    0.99
]

RESULTS_DIR = (
    Path(__file__).resolve().parent
    / "Results"
    / "SVR_PCA"
)

SVR_RESULTS_DIR = RESULTS_DIR.parent / "SVR"


# ============================================================
# Load the best SVR preprocessing configuration
# ============================================================

def load_best_config():

    candidates = []

    for path in SVR_RESULTS_DIR.rglob(
        "best_preprocessing_config.json"
    ):

        metrics_path = (
            path.parent
            / "best_preprocessing_metrics.json"
        )

        if metrics_path.exists():

            config = json.loads(
                path.read_text(encoding="utf-8")
            )

            metrics = json.loads(
                metrics_path.read_text(encoding="utf-8")
            )

            if np.isfinite(metrics["RMSE"]):

                candidates.append((
                    metrics["RMSE"],
                    path,
                    config
                ))

    if not candidates:

        raise FileNotFoundError(
            "Run SVR preprocessing optimization first."
        )

    # Select the configuration with the lowest validation RMSE.
    rmse, path, config = min(
        candidates,
        key=lambda item: item[0]
    )

    print("Selected SVR preprocessing:", path)
    print(f"Previous validation RMSE: {rmse:.6f}")

    return config


# ============================================================
# Apply PCA
# ============================================================

def apply_pca(data, threshold):

    # SVR preprocessing has already applied scaling.
    result = data.copy()

    pca = PCA(
        n_components=threshold,
        svd_solver="full",
        random_state=RANDOM_STATE
    )

    # Fit PCA using training data only.
    pca.fit(data["X_train"])

    names = [
        f"PC{i + 1}"
        for i in range(pca.n_components_)
    ]

    # Transform all datasets using the same fitted PCA.
    for key in [
        "X_train",
        "X_validation",
        "X_test"
    ]:

        result[key] = pd.DataFrame(
            pca.transform(data[key]),
            columns=names,
            index=data[key].index
        )

    result["feature_names"] = names

    result["pca"] = pca

    result["pca_variance_threshold"] = threshold

    result["explained_variance"] = float(
        pca.explained_variance_ratio_.sum()
    )

    return result


# ============================================================
# Save model and PCA objects
# ============================================================

def save_pca_bundle(
    model,
    data,
    config,
    params,
    metrics,
    path
):

    # Reuse the shared model bundle function.
    bundle = build_model_bundle(
        model,
        data,
        config,
        params,
        metrics
    )

    # Add PCA-specific information.
    bundle["pca_objects"] = {

        "pca": data.get("pca"),

        # The original SVR scaler is already stored
        # inside preprocessing_objects.
        "scaler": None,

        "variance_threshold": data.get(
            "pca_variance_threshold"
        ),

        "explained_variance": data.get(
            "explained_variance",
            1.0
        ),

        "original_feature_names": list(
            data["scaled_columns"]
        ),

        "original_number_of_features": len(
            data["scaled_columns"]
        ),

        "number_of_components": (
            data["X_train"].shape[1]
        )
    }

    joblib.dump(bundle, path)


# ============================================================
# Compare baseline models
# ============================================================

def compare_baselines(
    data,
    config,
    output_dir
):

    original_features = data["X_train"].shape[1]

    experiments = {}
    results = []

    # Option 0: without PCA.
    # Options 1-4: different PCA variance thresholds.
    for option, threshold in enumerate(
        [None] + PCA_VARIANCES
    ):

        start = time.perf_counter()

        name = (
            "Without PCA"
            if threshold is None
            else f"PCA {threshold:.0%}"
        )

        print(
            f"\nTraining option {option}: {name}",
            flush=True
        )

        prepared = (
            data
            if threshold is None
            else apply_pca(data, threshold)
        )

        # Use the same hyperparameters for all baseline models.
        model = train_model(
            prepared,
            DEFAULT_MODEL_PARAMS
        )

        metrics = evaluate_validation(
            model,
            prepared
        )

        components = prepared["X_train"].shape[1]

        result = {

            "option": option,

            "model": name,

            "variance_threshold": threshold,

            "explained_variance": prepared.get(
                "explained_variance",
                1.0
            ),

            "original_features": original_features,

            "components": components,

            "reduction_percent": (
                100 * (1 - components / original_features)
            ),

            "converged": bool(
                model.fit_status_ == 0
            ),

            **metrics,

            "total_seconds": (
                time.perf_counter() - start
            )
        }

        results.append(result)

        experiments[option] = (
            model,
            prepared,
            metrics,
            result
        )

        filename = (
            "baseline_model.joblib"
            if threshold is None
            else f"pca_{int(threshold * 100)}_model.joblib"
        )

        # Save every baseline model separately.
        save_pca_bundle(
            model,
            prepared,
            config,
            DEFAULT_MODEL_PARAMS,
            metrics,
            output_dir / filename
        )

        # Save results after every experiment.
        pd.DataFrame(results).to_csv(
            output_dir / "pca_results.csv",
            index=False
        )

        print(
            f"Features: {original_features} -> {components}"
        )

        print(
            f"RMSE: {metrics['RMSE']:.6f} | "
            f"Time: {result['total_seconds']:.2f}s"
        )

    # Display the comparison between all baseline models.
    print("\nBASELINE COMPARISON")

    print(
        pd.DataFrame(results)
        .round(6)
        .to_string(index=False)
    )

    # --------------------------------------------------------
    # Manual PCA selection
    # --------------------------------------------------------

    while True:

        try:

            choice = int(
                input("\nChoose option 0-4 for Optuna: ")
            )

            if choice in experiments:
                break

        except ValueError:
            pass

        print("Invalid choice.")

    selected = experiments[choice]

    model, prepared, metrics, result = selected

    save_json(
        result,
        output_dir / "selected_pca_config.json"
    )

    save_json(
        metrics,
        output_dir / "selected_pca_metrics.json"
    )

    save_pca_bundle(
        model,
        prepared,
        config,
        DEFAULT_MODEL_PARAMS,
        metrics,
        output_dir / "selected_pca_model.joblib"
    )

    return experiments[0], selected


# ============================================================
# Exception for invalid numerical results
# ============================================================

class InvalidValidationError(ValueError):

    """A trial produced invalid numerical validation results."""


# ============================================================
# Hyperparameter optimization
# ============================================================

def tune_model(
    data,
    config,
    model,
    metrics,
    output_dir
):

    best_model = model

    best_metrics = metrics.copy()

    best_params = DEFAULT_MODEL_PARAMS.copy()

    # --------------------------------------------------------
    # Save the current best model
    # --------------------------------------------------------

    def save_best():

        save_pca_bundle(
            best_model,
            data,
            config,
            best_params,
            best_metrics,
            output_dir / "best_tuned_model.joblib"
        )

        save_json(
            best_params,
            output_dir / "best_hyperparameters.json"
        )

        save_json(
            best_metrics,
            output_dir / "best_tuned_validation_metrics.json"
        )

    # Keep the selected baseline in case Optuna
    # fails to improve its validation performance.
    save_best()

    # --------------------------------------------------------
    # Optuna objective function
    # --------------------------------------------------------

    def objective(trial):

        nonlocal best_model
        nonlocal best_metrics
        nonlocal best_params

        start = time.perf_counter()

        params = DEFAULT_MODEL_PARAMS.copy()

        # Reuse the hyperparameter search space from SVR.
        params.update(
            suggest_hyperparameters(trial)
        )

        print(
            f"\nTrial {trial.number + 1}: {params['kernel']}",
            flush=True
        )

        # Train the model.
        candidate = train_model(
            data,
            params
        )

        # Record convergence status without rejecting the model.
        converged = bool(
            candidate.fit_status_ == 0
        )

        trial.set_user_attr(
            "converged",
            converged
        )

        trial.set_user_attr(
            "solver_iterations",
            int(candidate.n_iter_)
        )

        trial.set_user_attr(
            "support_vectors",
            int(candidate.n_support_.sum())
        )

        # Evaluate all models, including non-converged models.
        try:

            scores = evaluate_validation(
                candidate,
                data
            )

        except (
            ValueError,
            OverflowError,
            FloatingPointError
        ) as error:

            raise InvalidValidationError(
                str(error)
            ) from error

        # Reject only invalid numerical results.
        if not all(
            np.isfinite(value)
            for value in scores.values()
        ):

            raise InvalidValidationError(
                "Non-finite validation metrics"
            )

        # Record evaluation metrics.
        for name, value in scores.items():

            trial.set_user_attr(
                name,
                value
            )

        elapsed = time.perf_counter() - start

        trial.set_user_attr(
            "total_seconds",
            elapsed
        )

        # Select the winner based on validation RMSE,
        # regardless of the model's convergence status.
        is_best = (
            scores["RMSE"] < best_metrics["RMSE"]
        )

        if is_best:

            best_model = candidate

            best_metrics = scores

            best_params = params

            # Save the improved model immediately.
            save_best()

        marker = " <-- NEW BEST" if is_best else ""

        print(
            f"RMSE={scores['RMSE']:.6f}, "
            f"MAE={scores['MAE']:.6f}, "
            f"R2={scores['R2']:.6f}, "
            f"Converged={converged}, "
            f"Iterations={candidate.n_iter_}, "
            f"Time={elapsed:.2f}s"
            f"{marker}"
        )

        return scores["RMSE"]

    # --------------------------------------------------------
    # Create Optuna study
    # --------------------------------------------------------

    optuna.logging.set_verbosity(
        optuna.logging.WARNING
    )

    study = optuna.create_study(

        study_name="svr_pca_hyperparameter_search",

        direction="minimize",

        sampler=optuna.samplers.TPESampler(
            seed=RANDOM_STATE,
            n_startup_trials=10
        ),

        storage=(
            "sqlite:///"
            + (output_dir / "optuna_study.db").as_posix()
        )
    )

    # Start with three RBF configurations.
    # Optuna can subsequently explore all four kernels.
    for c in [1.0, 10.0, 0.1]:

        study.enqueue_trial({

            "kernel": "rbf",

            "C": c,

            "epsilon": 0.1,

            "gamma_strategy": "scale",

            "tol": 0.001,

            "shrinking": True
        })

    print(
        f"\nOptuna duration: {OPTUNA_HOURS} hour(s)"
    )

    # --------------------------------------------------------
    # Run hyperparameter optimization
    # --------------------------------------------------------

    try:

        study.optimize(

            objective,

            timeout=OPTUNA_HOURS * 3600,

            n_jobs=1,

            # Invalid numerical results are marked as failed,
            # without stopping the entire optimization.
            catch=(InvalidValidationError,)
        )

    except KeyboardInterrupt:

        print(
            "\nOptimization stopped. "
            "Keeping the best saved model."
        )

    # --------------------------------------------------------
    # Save optimization results
    # --------------------------------------------------------

    trials = study.trials_dataframe()

    trials.to_csv(
        output_dir / "optuna_results.csv",
        index=False
    )

    if not trials.empty:

        trials[
            trials["state"] == "COMPLETE"
        ].sort_values(
            "value"
        ).to_csv(
            output_dir / "optuna_results_sorted.csv",
            index=False
        )

    return best_model, best_metrics, best_params


# ============================================================
# Main experiment
# ============================================================

def main():

    # Create a separate directory for each run.
    output_dir = (
        RESULTS_DIR
        / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=False
    )

    # Load the best previously discovered SVR preprocessing.
    config = load_best_config()

    save_json(
        config,
        output_dir / "best_preprocessing_config.json"
    )

    # Reuse the existing SVR preprocessing function.
    data = prepare_svr_data(config)

    print(
        "Training features:",
        data["X_train"].shape[1]
    )

    # Compare all five baseline models.
    baseline, selected = compare_baselines(
        data,
        config,
        output_dir
    )

    (
        selected_model,
        selected_data,
        selected_metrics,
        selection
    ) = selected

    # Tune only the manually selected model.
    (
        tuned_model,
        tuned_metrics,
        tuned_params
    ) = tune_model(
        selected_data,
        config,
        selected_model,
        selected_metrics,
        output_dir
    )

    # ========================================================
    # Final test evaluation
    # ========================================================

    comparison = []

    for name, model, prepared, metrics in [

        (
            "Without PCA",
            baseline[0],
            baseline[1],
            baseline[2]
        ),

        (
            "Selected configuration",
            selected_model,
            selected_data,
            selected_metrics
        ),

        (
            "After Optuna",
            tuned_model,
            selected_data,
            tuned_metrics
        )

    ]:

        # Validation results.
        comparison.append({

            "model": name,

            "dataset": "Validation",

            **metrics
        })

        # Held-out test results.
        comparison.append({

            "model": name,

            "dataset": "Test",

            **evaluate_test(
                model,
                prepared
            )
        })

    # Save the final comparison.
    frame = pd.DataFrame(comparison)

    frame.to_csv(
        output_dir / "final_comparison.csv",
        index=False
    )

    # Save the final winning model.
    save_pca_bundle(
        tuned_model,
        selected_data,
        config,
        tuned_params,
        tuned_metrics,
        output_dir / "best_model.joblib"
    )

    # Save the final experiment information.
    save_json({

        "preprocessing_config": config,

        "selected_configuration": selection,

        "hyperparameters": tuned_params,

        "comparison": comparison

    }, output_dir / "final_results.json")

    print("\nFINAL COMPARISON")

    print(
        frame.round(6).to_string(index=False)
    )

    print("\nResults:", output_dir)


if __name__ == "__main__":
    main()