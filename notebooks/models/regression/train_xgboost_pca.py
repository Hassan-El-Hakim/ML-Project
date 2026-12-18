import json
import time
from datetime import datetime
from pathlib import Path

import joblib
import pandas as pd
import optuna

from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from notebooks.regression_data_preparation import prepare_data

from notebooks.models.regression.train_xgboost_regression import (
    DEFAULT_MODEL_PARAMS,
    train_model,
    suggest_hyperparameters
)

from notebooks.regression_training import (
    RANDOM_STATE,
    evaluate_validation,
    evaluate_test,
    save_json,
    build_model_bundle
)


# ============================================================
# Experiment settings
# ============================================================

OPTUNA_HOURS = 1

PCA_VARIANCE_THRESHOLDS = [
    0.80,
    0.90,
    0.95,
    0.99
]

RESULTS_DIR = (
    Path(__file__).resolve().parent
    / "Results"
    / "XGBoost_PCA"
)

XGBOOST_RESULTS_DIR = (
    Path(__file__).resolve().parent
    / "Results"
    / "XGBoost"
)


# ============================================================
# Load the best preprocessing configuration
# ============================================================

def load_best_preprocessing_config():

    best_rmse = float("inf")
    best_config = None
    best_source = None

    for config_path in XGBOOST_RESULTS_DIR.rglob(
        "best_preprocessing_config.json"
    ):

        metrics_path = (
            config_path.parent
            / "best_preprocessing_metrics.json"
        )

        if not metrics_path.exists():
            continue

        with open(metrics_path, "r", encoding="utf-8") as file:
            metrics = json.load(file)

        with open(config_path, "r", encoding="utf-8") as file:
            config = json.load(file)

        if metrics["RMSE"] < best_rmse:

            best_rmse = metrics["RMSE"]
            best_config = config
            best_source = config_path

    if best_config is None:
        raise FileNotFoundError(
            "No saved XGBoost preprocessing configuration found."
        )

    print("\nSelected preprocessing configuration:")
    print(best_source)

    print(f"Previous validation RMSE: {best_rmse:.6f}")

    return best_config


# ============================================================
# Apply PCA
# ============================================================

def apply_pca(data, variance_threshold):

    pca_data = data.copy()

    # Standardize features before applying PCA
    scaler = StandardScaler()

    X_train_scaled = scaler.fit_transform(
        data["X_train"]
    )

    X_validation_scaled = scaler.transform(
        data["X_validation"]
    )

    X_test_scaled = scaler.transform(
        data["X_test"]
    )

    # Fit PCA using training data only
    pca = PCA(
        n_components=variance_threshold,
        svd_solver="full",
        random_state=RANDOM_STATE
    )

    X_train_pca = pca.fit_transform(
        X_train_scaled
    )

    X_validation_pca = pca.transform(
        X_validation_scaled
    )

    X_test_pca = pca.transform(
        X_test_scaled
    )

    # Generate principal component names
    feature_names = [
        f"PC{i + 1}"
        for i in range(pca.n_components_)
    ]

    # Replace original features with principal components
    pca_data["X_train"] = pd.DataFrame(
        X_train_pca,
        columns=feature_names,
        index=data["X_train"].index
    )

    pca_data["X_validation"] = pd.DataFrame(
        X_validation_pca,
        columns=feature_names,
        index=data["X_validation"].index
    )

    pca_data["X_test"] = pd.DataFrame(
        X_test_pca,
        columns=feature_names,
        index=data["X_test"].index
    )

    pca_data["original_feature_names"] = list(
        data["X_train"].columns
    )

    pca_data["feature_names"] = feature_names

    # Store fitted transformation objects
    pca_data["pca"] = pca
    pca_data["pca_scaler"] = scaler

    pca_data["pca_variance_threshold"] = variance_threshold

    pca_data["explained_variance"] = float(
        pca.explained_variance_ratio_.sum()
    )

    pca_data["original_number_of_features"] = (
        data["X_train"].shape[1]
    )

    pca_data["number_of_components"] = pca.n_components_

    return pca_data


# ============================================================
# Save model bundle
# ============================================================

def save_pca_model_bundle(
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

    bundle["pca_objects"] = {
        "pca": data.get("pca"),

        "scaler": data.get("pca_scaler"),

        "variance_threshold": data.get(
            "pca_variance_threshold"
        ),

        "explained_variance": data.get(
            "explained_variance"
        ),

        "original_feature_names": data.get(
            "original_feature_names",
            data["feature_names"]
        ),

        "original_number_of_features": data.get(
            "original_number_of_features",
            data["X_train"].shape[1]
        ),

        "number_of_components": data.get(
            "number_of_components"
        )
    }

    joblib.dump(bundle, path)


# ============================================================
# Evaluate the baseline model without PCA
# ============================================================

def evaluate_baseline(
    data,
    preprocessing_config,
    output_dir
):

    print("\n" + "=" * 70)
    print("BASELINE XGBOOST WITHOUT PCA")
    print("=" * 70)

    start = time.perf_counter()

    model = train_model(
        data,
        DEFAULT_MODEL_PARAMS
    )

    metrics = evaluate_validation(
        model,
        data
    )

    elapsed = time.perf_counter() - start

    print(f"Number of features: {data['X_train'].shape[1]}")
    print(f"RMSE: {metrics['RMSE']:.6f}")
    print(f"MAE:  {metrics['MAE']:.6f}")
    print(f"MSE:  {metrics['MSE']:.6f}")
    print(f"R2:   {metrics['R2']:.6f}")
    print(f"Time: {elapsed:.2f} seconds")

    save_json(
        metrics,
        output_dir / "baseline_validation_metrics.json"
    )

    save_pca_model_bundle(
        model=model,
        data=data,
        preprocessing_config=preprocessing_config,
        model_params=DEFAULT_MODEL_PARAMS,
        validation_metrics=metrics,
        path=output_dir / "baseline_model.joblib"
    )

    return model, metrics


# ============================================================
# PCA optimization
# ============================================================

def search_pca(
    data,
    preprocessing_config,
    output_dir,
    baseline_metrics
):

    print("\n" + "=" * 70)
    print("PCA BASELINE EXPERIMENTS")
    print("=" * 70)

    original_features = data["X_train"].shape[1]

    print(f"\nOriginal number of features: {original_features}")

    results = []
    experiments = {}

    # Include the original model in the comparison
    results.append({
        "option": 0,
        "model": "Without PCA",
        "variance_threshold": None,
        "explained_variance": 1.0,
        "original_features": original_features,
        "number_of_components": original_features,
        "reduction_percent": 0.0,
        "rmse_change_percent": 0.0,
        **baseline_metrics
    })

    # Evaluate each PCA configuration
    for number, threshold in enumerate(
        PCA_VARIANCE_THRESHOLDS,
        start=1
    ):

        trial_start = time.perf_counter()

        pca_data = apply_pca(
            data,
            threshold
        )

        model = train_model(
            pca_data,
            DEFAULT_MODEL_PARAMS
        )

        metrics = evaluate_validation(
            model,
            pca_data
        )

        elapsed = time.perf_counter() - trial_start

        number_of_components = (
            pca_data["number_of_components"]
        )

        reduction_percent = (
            1 - number_of_components / original_features
        ) * 100

        rmse_change_percent = (
            (
                metrics["RMSE"]
                - baseline_metrics["RMSE"]
            )
            / baseline_metrics["RMSE"]
        ) * 100

        result = {
            "option": number,

            "model": f"PCA {threshold:.0%}",

            "variance_threshold": threshold,

            "explained_variance": (
                pca_data["explained_variance"]
            ),

            "original_features": original_features,

            "number_of_components": number_of_components,

            "reduction_percent": reduction_percent,

            "rmse_change_percent": rmse_change_percent,

            **metrics,

            "total_seconds": elapsed
        }

        results.append(result)

        # Retain every PCA experiment for manual selection
        experiments[number] = {
            "model": model,
            "metrics": metrics,
            "data": pca_data,
            "threshold": threshold,
            "result": result
        }

        # Save every baseline model
        save_pca_model_bundle(
            model=model,
            data=pca_data,
            preprocessing_config=preprocessing_config,
            model_params=DEFAULT_MODEL_PARAMS,
            validation_metrics=metrics,
            path=output_dir / f"pca_{int(threshold * 100)}_model.joblib"
        )

        # Save results after each experiment
        pd.DataFrame(results).to_csv(
            output_dir / "pca_results.csv",
            index=False
        )

        print(
            f"[{number}/{len(PCA_VARIANCE_THRESHOLDS)}] "
            f"PCA={threshold:.0%}, "
            f"Features={original_features}, "
            f"Components={number_of_components}, "
            f"Reduction={reduction_percent:.2f}%, "
            f"RMSE={metrics['RMSE']:.6f}, "
            f"Time={elapsed:.2f}s"
        )

    # Display all baseline results
    results_df = pd.DataFrame(results)

    print("\n" + "=" * 70)
    print("BASELINE MODEL COMPARISON")
    print("=" * 70)

    comparison_columns = [
        "option",
        "model",
        "original_features",
        "number_of_components",
        "explained_variance",
        "reduction_percent",
        "rmse_change_percent",
        "RMSE",
        "MAE",
        "MSE",
        "R2",
        "total_seconds"
    ]

    print(
        results_df[comparison_columns]
        .round(4)
        .to_string(index=False)
    )

    # Allow manual selection
    print("\nSelect the PCA configuration for Optuna:")

    for number, experiment in experiments.items():

        print(
            f"{number}. "
            f"PCA {experiment['threshold']:.0%} "
            f"({experiment['data']['number_of_components']} components)"
        )

    while True:

        try:

            choice = int(
                input("\nEnter your choice: ")
            )

            if choice in experiments:
                break

            print("Invalid choice.")

        except ValueError:

            print("Please enter a valid number.")

    selected = experiments[choice]

    print("\nSelected PCA configuration:")

    print(
        f"Variance threshold: "
        f"{selected['threshold']:.0%}"
    )

    print(
        f"Original features: "
        f"{original_features}"
    )

    print(
        f"Number of components: "
        f"{selected['data']['number_of_components']}"
    )

    print(
        f"Validation RMSE: "
        f"{selected['metrics']['RMSE']:.6f}"
    )

    # Save the manually selected configuration
    save_json(
        selected["result"],
        output_dir / "selected_pca_config.json"
    )

    save_json(
        selected["metrics"],
        output_dir / "selected_pca_metrics.json"
    )

    save_pca_model_bundle(
        model=selected["model"],
        data=selected["data"],
        preprocessing_config=preprocessing_config,
        model_params=DEFAULT_MODEL_PARAMS,
        validation_metrics=selected["metrics"],
        path=output_dir / "selected_pca_model.joblib"
    )

    return (
        selected["model"],
        selected["metrics"],
        selected["data"],
        selected["threshold"]
    )

# ============================================================
# XGBoost hyperparameter optimization
# ============================================================

def tune_hyperparameters(
    data,
    preprocessing_config,
    pca_model,
    pca_metrics,
    output_dir
):

    print("\n" + "=" * 70)
    print("PCA XGBOOST HYPERPARAMETER OPTIMIZATION")
    print("=" * 70)

    best_rmse = pca_metrics["RMSE"]

    best_model = pca_model

    best_params = DEFAULT_MODEL_PARAMS.copy()

    best_metrics = pca_metrics.copy()

    search_start = time.perf_counter()

    def objective(trial):

        nonlocal best_rmse
        nonlocal best_model
        nonlocal best_params
        nonlocal best_metrics

        trial_start = time.perf_counter()

        # Generate hyperparameters
        params = DEFAULT_MODEL_PARAMS.copy()

        params.update(
            suggest_hyperparameters(trial)
        )

        # Train and evaluate the model
        model = train_model(
            data,
            params
        )

        metrics = evaluate_validation(
            model,
            data
        )

        elapsed = time.perf_counter() - trial_start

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
            save_pca_model_bundle(
                model=best_model,
                data=data,
                preprocessing_config=preprocessing_config,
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

        best_marker = " <-- NEW BEST" if is_best else ""

        print(
            f"Trial {trial.number + 1:04d}: "
            f"RMSE={metrics['RMSE']:.6f}, "
            f"MAE={metrics['MAE']:.6f}, "
            f"R2={metrics['R2']:.6f}, "
            f"{elapsed:.2f}s"
            f"{best_marker}"
        )

        return metrics["RMSE"]

    # Reduce Optuna logging
    optuna.logging.set_verbosity(
        optuna.logging.WARNING
    )

    # Create the optimization study
    study = optuna.create_study(

        study_name="xgboost_pca_hyperparameter_search",

        direction="minimize",

        sampler=optuna.samplers.TPESampler(
            seed=RANDOM_STATE,
            n_startup_trials=30
        ),

        storage=(
            "sqlite:///"
            + (output_dir / "optuna_study.db").as_posix()
        ),

        load_if_exists=True
    )

    # Evaluate default hyperparameters first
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
        "max_bin": DEFAULT_MODEL_PARAMS["max_bin"]
    })

    # Save the initial best model before optimization
    save_pca_model_bundle(
        model=best_model,
        data=data,
        preprocessing_config=preprocessing_config,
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

    print(f"\nOptuna duration: {OPTUNA_HOURS} hours")

    try:

        study.optimize(
            objective,
            timeout=OPTUNA_HOURS * 3600,
            n_jobs=1
        )

    except KeyboardInterrupt:

        print("\nOptimization interrupted by user.")

    # Export all Optuna experiments
    optuna_results = study.trials_dataframe()

    optuna_results.to_csv(
        output_dir / "optuna_results.csv",
        index=False
    )

    completed_results = optuna_results[
        optuna_results["state"] == "COMPLETE"
    ].copy()

    if not completed_results.empty:

        completed_results = completed_results.sort_values(
            "value"
        )

    completed_results.to_csv(
        output_dir / "optuna_results_sorted.csv",
        index=False
    )

    print("\nOptimization completed.")

    print(
        f"Completed trials: {len(completed_results)}"
    )

    print(f"Best validation RMSE: {best_rmse:.6f}")

    print("\nBest hyperparameters:")

    print(
        json.dumps(
            best_params,
            indent=4
        )
    )

    print(
        f"\nTotal optimization time: "
        f"{time.perf_counter() - search_start:.2f}s"
    )

    return best_model, best_params, best_metrics


# ============================================================
# Main experiment
# ============================================================

def main():

    experiment_start = time.perf_counter()

    run_name = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    output_dir = RESULTS_DIR / run_name

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    print("=" * 70)
    print("XGBOOST REGRESSION WITH PCA")
    print("=" * 70)

    print(f"\nResults directory:\n{output_dir}")

    # Load the best preprocessing configuration
    preprocessing_config = load_best_preprocessing_config()

    save_json(
        {
            "preprocessing_config": preprocessing_config,

            "default_model_params": DEFAULT_MODEL_PARAMS,

            "pca_variance_thresholds": PCA_VARIANCE_THRESHOLDS,

            "optuna_hours": OPTUNA_HOURS,

            "random_state": RANDOM_STATE
        },
        output_dir / "experiment_settings.json"
    )

    # Prepare the dataset once
    data = prepare_data(
        **preprocessing_config
    )

    print("\nPrepared dataset:")

    print(f"Training:   {data['X_train'].shape}")
    print(f"Validation: {data['X_validation'].shape}")
    print(f"Testing:    {data['X_test'].shape}")

    # Evaluate XGBoost without PCA
    baseline_model, baseline_metrics = evaluate_baseline(
        data,
        preprocessing_config,
        output_dir
    )

    # Select the best PCA configuration
    (
        pca_model,
        pca_metrics,
        pca_data,
        best_threshold
    ) = search_pca(
        data,
        preprocessing_config,
        output_dir,
        baseline_metrics
    )

    # Optimize XGBoost hyperparameters with PCA
    (
        tuned_model,
        tuned_params,
        tuned_metrics
    ) = tune_hyperparameters(
        pca_data,
        preprocessing_config,
        pca_model,
        pca_metrics,
        output_dir
    )

    # ========================================================
    # Final test evaluation
    # ========================================================

    print("\n" + "=" * 70)
    print("FINAL TEST EVALUATION")
    print("=" * 70)

    baseline_test_metrics = evaluate_test(
        baseline_model,
        data
    )

    pca_test_metrics = evaluate_test(
        pca_model,
        pca_data
    )

    tuned_test_metrics = evaluate_test(
        tuned_model,
        pca_data
    )

    comparison = pd.DataFrame([

        {
            "model": "XGBoost without PCA",
            "dataset": "Validation",
            **baseline_metrics
        },

        {
            "model": "XGBoost without PCA",
            "dataset": "Test",
            **baseline_test_metrics
        },

        {
            "model": "XGBoost with PCA",
            "dataset": "Validation",
            **pca_metrics
        },

        {
            "model": "XGBoost with PCA",
            "dataset": "Test",
            **pca_test_metrics
        },

        {
            "model": "XGBoost with PCA and Optuna",
            "dataset": "Validation",
            **tuned_metrics
        },

        {
            "model": "XGBoost with PCA and Optuna",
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
        comparison.to_string(index=False)
    )

    # Calculate validation RMSE improvements
    pca_improvement = (
        (
            baseline_metrics["RMSE"]
            - pca_metrics["RMSE"]
        )
        / baseline_metrics["RMSE"]
        * 100
    )

    optuna_improvement = (
        (
            pca_metrics["RMSE"]
            - tuned_metrics["RMSE"]
        )
        / pca_metrics["RMSE"]
        * 100
    )

    overall_improvement = (
        (
            baseline_metrics["RMSE"]
            - tuned_metrics["RMSE"]
        )
        / baseline_metrics["RMSE"]
        * 100
    )

    # Save the final PCA model
    save_pca_model_bundle(
        model=tuned_model,
        data=pca_data,
        preprocessing_config=preprocessing_config,
        model_params=tuned_params,
        validation_metrics=tuned_metrics,
        path=output_dir / "best_model.joblib"
    )

    total_seconds = (
        time.perf_counter() - experiment_start
    )

    # Save final experiment information
    save_json(
        {
            "preprocessing_config": preprocessing_config,

            "pca_config": {
                "variance_threshold": best_threshold,

                "explained_variance": (
                    pca_data["explained_variance"]
                ),

                "original_features": (
                    pca_data["original_number_of_features"]
                ),

                "number_of_components": (
                    pca_data["number_of_components"]
                )
            },

            "hyperparameters": tuned_params,

            "without_pca": {
                "validation": baseline_metrics,
                "test": baseline_test_metrics
            },

            "with_pca": {
                "validation": pca_metrics,
                "test": pca_test_metrics
            },

            "with_pca_and_optuna": {
                "validation": tuned_metrics,
                "test": tuned_test_metrics
            },

            "validation_improvements": {
                "pca_percent": pca_improvement,
                "optuna_percent": optuna_improvement,
                "overall_percent": overall_improvement
            },

            "total_seconds": total_seconds
        },
        output_dir / "final_results.json"
    )

    print("\nValidation RMSE improvements:")

    print(f"PCA improvement:     {pca_improvement:.2f}%")

    print(f"Optuna improvement:  {optuna_improvement:.2f}%")

    print(f"Overall improvement: {overall_improvement:.2f}%")

    print(f"\nTotal execution time: {total_seconds / 60:.2f} minutes")

    print(f"\nResults saved to:\n{output_dir}")


if __name__ == "__main__":
    main()
