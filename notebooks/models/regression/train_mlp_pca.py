import json
import time
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import optuna
import pandas as pd

from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline

from notebooks.regression_training import (
    RANDOM_STATE,
    evaluate_validation,
    evaluate_test,
    save_json,
    save_model_bundle
)

from notebooks.models.regression.train_mlp_regression import (
    DEFAULT_MODEL_PARAMS,
    prepare_mlp_data,
    train_model,
    suggest_hyperparameters
)


# ============================================================
# 1. Experiment settings
# ============================================================

OPTUNA_HOURS = 1

# None represents the original dataset without PCA.
PCA_VARIANCES = [
    None,
    0.80,
    0.90,
    0.95,
    0.99
]

RESULTS_DIR = (
    Path(__file__).resolve().parent
    / "Results"
    / "MLP_PCA"
)

MLP_RESULTS_DIR = (
    RESULTS_DIR.parent
    / "MLP"
)


# ============================================================
# 2. Load the best MLP preprocessing configuration
# ============================================================

def load_best_config():

    candidates = []

    for path in MLP_RESULTS_DIR.rglob(
        "best_preprocessing_config.json"
    ):

        metrics_path = (
            path.parent
            / "best_preprocessing_metrics.json"
        )

        if not metrics_path.exists():
            continue

        with open(path, encoding="utf-8") as file:
            config = json.load(file)

        with open(metrics_path, encoding="utf-8") as file:
            metrics = json.load(file)

        if np.isfinite(metrics["RMSE"]):

            candidates.append({
                "config": config,
                "RMSE": metrics["RMSE"],
                "path": path
            })

    if not candidates:

        raise FileNotFoundError(
            "Run train_mlp_regression.py first."
        )

    # Select the configuration using validation RMSE.
    best = min(
        candidates,
        key=lambda candidate: candidate["RMSE"]
    )

    print("\nSelected MLP preprocessing configuration:")
    print(best["path"])

    print(
        "\nPrevious validation RMSE:",
        best["RMSE"]
    )

    return best["config"]


# ============================================================
# 3. Apply PCA
# ============================================================

def prepare_pca_data(data, variance):

    # Do not modify the original prepared dataset.
    pca_data = data.copy()

    original_features = data["X_train"].shape[1]

    # No PCA: use the original prepared features.
    if variance is None:

        return pca_data, None, {
            "variance_threshold": None,
            "original_features": original_features,
            "components": original_features,
            "retained_variance": 1.0,
            "reduction_percentage": 0.0
        }

    pca = PCA(
        n_components=variance,
        svd_solver="full"
    )

    # Preserve duplicate frequencies when fitting PCA.
    # Weighted duplicates represent repeated original observations.
    weights = np.asarray(data["sample_weights"])

    if not np.allclose(weights, np.round(weights)):

        raise ValueError(
            "PCA duplicate weights must represent integer counts."
        )

    if np.any(weights <= 0):

        raise ValueError(
            "Sample weights must be positive."
        )

    if np.all(weights == 1):

        pca.fit(data["X_train"])

    else:

        expanded_indices = np.repeat(
            np.arange(len(data["X_train"])),
            weights.astype(int)
        )

        expanded_training_data = (
            data["X_train"].iloc[expanded_indices]
        )

        pca.fit(expanded_training_data)

    # PCA is fitted exclusively on training data.
    # Validation and test data are only transformed.

    pca_data["X_train"] = pca.transform(
        data["X_train"]
    )

    pca_data["X_validation"] = pca.transform(
        data["X_validation"]
    )

    pca_data["X_test"] = pca.transform(
        data["X_test"]
    )

    components = pca.n_components_

    retained_variance = float(
        pca.explained_variance_ratio_.sum()
    )

    reduction_percentage = (
        1 - components / original_features
    ) * 100

    information = {
        "variance_threshold": variance,
        "original_features": original_features,
        "components": int(components),
        "retained_variance": retained_variance,
        "reduction_percentage": reduction_percentage
    }

    return pca_data, pca, information


# ============================================================
# 4. Combine fitted PCA and trained neural network
# ============================================================

def build_prediction_model(model, pca):

    # Without PCA, return the trained MLP directly.
    if pca is None:
        return model

    # Future predictions automatically pass through
    # the fitted PCA before reaching the neural network.
    return Pipeline([
        ("pca", pca),
        ("mlp", model)
    ])


# ============================================================
# 5. Train a single PCA baseline
# ============================================================

def train_baseline(
    data,
    config,
    variance,
    output_dir
):

    start = time.monotonic()

    pca_data, pca, information = prepare_pca_data(
        data,
        variance
    )

    if variance is None:
        name = "No_PCA"

    else:
        name = f"PCA_{int(variance * 100)}"

    print("\n" + "=" * 60)
    print("Training:", name)
    print("=" * 60)

    print(
        "Original features:",
        information["original_features"]
    )

    print(
        "Number of components:",
        information["components"]
    )

    print(
        "Dimensionality reduction:",
        f"{information['reduction_percentage']:.2f}%"
    )

    print(
        "Retained variance:",
        f"{information['retained_variance'] * 100:.2f}%"
    )

    training_start = time.monotonic()

    mlp = train_model(
        pca_data,
        DEFAULT_MODEL_PARAMS
    )

    training_seconds = (
        time.monotonic() - training_start
    )

    # Package PCA and MLP together.
    model = build_prediction_model(
        mlp,
        pca
    )

    # Evaluate using the original prepared validation dataset.
    # The combined model applies PCA automatically.
    metrics = evaluate_validation(
        model,
        data
    )

    if not all(
        np.isfinite(value)
        for value in metrics.values()
    ):

        raise ValueError(
            "Invalid validation metrics."
        )

    result = {
        "name": name,
        **information,
        **metrics,
        "epochs": int(mlp.regressor_.n_iter_),
        "training_seconds": training_seconds,
        "total_seconds": time.monotonic() - start
    }

    model_dir = output_dir / name
    model_dir.mkdir(exist_ok=True)

    save_model_bundle(
        model,
        data,
        config,
        DEFAULT_MODEL_PARAMS,
        metrics,
        model_dir / "baseline_model.joblib"
    )

    save_json(
        information,
        model_dir / "pca_information.json"
    )

    save_json(
        metrics,
        model_dir / "baseline_validation_metrics.json"
    )

    save_json(
        DEFAULT_MODEL_PARAMS,
        model_dir / "baseline_hyperparameters.json"
    )

    print("\nValidation results:")

    print(
        f"RMSE={metrics['RMSE']:.6f}, "
        f"MAE={metrics['MAE']:.6f}, "
        f"R2={metrics['R2']:.6f}"
    )

    print("Epochs:", mlp.regressor_.n_iter_)

    print(
        f"Training time: {training_seconds:.2f}s"
    )

    return result


# ============================================================
# 6. Compare all PCA baseline models
# ============================================================

def compare_baselines(
    data,
    config,
    output_dir
):

    results = []

    for variance in PCA_VARIANCES:

        result = train_baseline(
            data,
            config,
            variance,
            output_dir
        )

        results.append(result)

        # Save after every experiment.
        pd.DataFrame(results).to_csv(
            output_dir / "baseline_results.csv",
            index=False
        )

    results_df = pd.DataFrame(results)

    results_df.insert(
        0,
        "choice",
        range(1, len(results_df) + 1)
    )

    results_df.to_csv(
        output_dir / "baseline_results.csv",
        index=False
    )

    print("\n" + "=" * 80)
    print("PCA BASELINE COMPARISON")
    print("=" * 80)

    display_columns = [
        "choice",
        "name",
        "original_features",
        "components",
        "reduction_percentage",
        "MAE",
        "RMSE",
        "R2",
        "training_seconds"
    ]

    print(
        results_df[display_columns]
        .round(4)
        .to_string(index=False)
    )

    return results


# ============================================================
# 7. Manually select a model for Optuna
# ============================================================

def select_model(results):

    print("\nSelect which model to tune:\n")

    for number, result in enumerate(
        results,
        start=1
    ):

        print(
            f"{number}. {result['name']} | "
            f"Components={result['components']} | "
            f"RMSE={result['RMSE']:.6f}"
        )

    print("0. Exit without tuning")

    while True:

        choice = input("\nEnter your choice: ")

        try:

            choice = int(choice)

            if choice == 0:
                return None

            if 1 <= choice <= len(results):
                return results[choice - 1]

        except ValueError:
            pass

        print("Invalid choice. Try again.")


# ============================================================
# 8. Tune the selected PCA model
# ============================================================

def tune_selected_model(
    data,
    config,
    selected,
    output_dir
):

    name = selected["name"]

    model_dir = output_dir / name

    variance = selected["variance_threshold"]

    original_bundle = joblib.load(
        model_dir / "baseline_model.joblib"
    )

    baseline_model = original_bundle["model"]

    best_rmse = original_bundle[
        "validation_metrics"
    ]["RMSE"]

    # Reuse the exact PCA fitted during the baseline.
    pca_data = data.copy()

    if variance is None:

        pca = None

    else:

        pca = baseline_model.named_steps["pca"]

        pca_data["X_train"] = pca.transform(
            data["X_train"]
        )

        pca_data["X_validation"] = pca.transform(
            data["X_validation"]
        )

        pca_data["X_test"] = pca.transform(
            data["X_test"]
        )

    # Initially, the baseline is the best model.
    # Optuna must beat it before replacing it.
    save_model_bundle(
        baseline_model,
        data,
        config,
        DEFAULT_MODEL_PARAMS,
        original_bundle["validation_metrics"],
        model_dir / "best_tuned_model.joblib"
    )

    save_json(
        DEFAULT_MODEL_PARAMS,
        model_dir / "best_tuned_hyperparameters.json"
    )

    save_json(
        original_bundle["validation_metrics"],
        model_dir / "best_tuned_validation_metrics.json"
    )

    print("\n" + "=" * 60)
    print("OPTUNA HYPERPARAMETER OPTIMIZATION")
    print("=" * 60)

    print("Selected model:", name)

    print(
        "Original features:",
        selected["original_features"]
    )

    print(
        "PCA components:",
        selected["components"]
    )

    print(
        f"Starting validation RMSE: {best_rmse:.6f}"
    )

    print(
        f"Tuning duration: {OPTUNA_HOURS} hour(s)"
    )

    budget = OPTUNA_HOURS * 3600

    study = optuna.create_study(
        direction="minimize",

        sampler=optuna.samplers.TPESampler(
            seed=RANDOM_STATE
        ),

        storage=(
            "sqlite:///"
            + (model_dir / "optuna_study.db").as_posix()
        ),

        study_name="mlp_pca_optimization"
    )

    tuning_start = time.monotonic()

    def objective(trial):

        nonlocal best_rmse

        # Reuse the same hyperparameter search space
        # defined in train_mlp_regression.py.
        params = suggest_hyperparameters(
            trial
        )

        trial_start = time.monotonic()

        print(
            f"\nTrial {trial.number + 1}: "
            f"Architecture={params['hidden_layer_sizes']}, "
            f"Activation={params['activation']}, "
            f"Learning rate={params['learning_rate_init']:.6f}"
        )

        # Train on the already prepared PCA dataset.
        mlp = train_model(
            pca_data,
            params
        )

        model = build_prediction_model(
            mlp,
            pca
        )

        metrics = evaluate_validation(
            model,
            data
        )

        if not all(
            np.isfinite(value)
            for value in metrics.values()
        ):

            raise ValueError(
                "Invalid validation metrics."
            )

        for key, value in metrics.items():

            trial.set_user_attr(
                key,
                value
            )

        trial.set_user_attr(
            "epochs",
            int(mlp.regressor_.n_iter_)
        )

        trial.set_user_attr(
            "components",
            selected["components"]
        )

        improved = metrics["RMSE"] < best_rmse

        if improved:

            # Immediately save every new winning model.
            save_model_bundle(
                model,
                data,
                config,
                params,
                metrics,
                model_dir / "best_tuned_model.joblib"
            )

            save_json(
                params,
                model_dir / "best_tuned_hyperparameters.json"
            )

            save_json(
                metrics,
                model_dir / "best_tuned_validation_metrics.json"
            )

            best_rmse = metrics["RMSE"]

        elapsed = (
            time.monotonic() - trial_start
        )

        remaining = max(
            0,
            budget - (
                time.monotonic() - tuning_start
            )
        )

        print(
            f"RMSE={metrics['RMSE']:.6f}, "
            f"MAE={metrics['MAE']:.6f}, "
            f"R2={metrics['R2']:.6f}, "
            f"Epochs={mlp.regressor_.n_iter_}, "
            f"Time={elapsed:.2f}s"
            + (" <-- NEW BEST" if improved else "")
        )

        print(
            f"Best RMSE: {best_rmse:.6f}"
        )

        print(
            f"Remaining time: {remaining / 60:.2f} minutes"
        )

        return metrics["RMSE"]

    try:

        # No pruning of valid models, even if training
        # reaches the maximum number of epochs.
        study.optimize(
            objective,
            timeout=budget,
            catch=(
                ValueError,
                FloatingPointError,
                OverflowError
            )
        )

    finally:

        study.trials_dataframe().to_csv(
            model_dir / "optuna_results.csv",
            index=False
        )

    print(
        f"\nBest validation RMSE: {best_rmse:.6f}"
    )


# ============================================================
# 9. Final test evaluation
# ============================================================

def final_evaluation(
    data,
    selected,
    output_dir
):

    model_dir = output_dir / selected["name"]

    model_files = [
        ("Baseline", "baseline_model.joblib"),
        ("Tuned", "best_tuned_model.joblib")
    ]

    results = []

    for name, filename in model_files:

        bundle = joblib.load(
            model_dir / filename
        )

        model = bundle["model"]

        validation_metrics = bundle[
            "validation_metrics"
        ]

        test_metrics = evaluate_test(
            model,
            data
        )

        save_json(
            test_metrics,
            model_dir / f"{name.lower()}_test_metrics.json"
        )

        result = {
            "model": name,

            "original_features": (
                selected["original_features"]
            ),

            "components": (
                selected["components"]
            )
        }

        for key, value in validation_metrics.items():

            result[f"validation_{key}"] = value

        for key, value in test_metrics.items():

            result[f"test_{key}"] = value

        results.append(result)

    comparison = pd.DataFrame(results)

    comparison.to_csv(
        model_dir / "final_comparison.csv",
        index=False
    )

    print("\n" + "=" * 80)
    print("FINAL TEST RESULTS")
    print("=" * 80)

    print(
        comparison.round(6).to_string(index=False)
    )


# ============================================================
# 10. Main
# ============================================================

def main():

    output_dir = (
        RESULTS_DIR
        / datetime.now().strftime(
            "%Y%m%d_%H%M%S_%f"
        )
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=False
    )

    try:

        # Load the best previously discovered preprocessing.
        config = load_best_config()

        save_json(
            config,
            output_dir / "preprocessing_config.json"
        )

        # Prepare the dataset once.
        data = prepare_mlp_data(config)

        print("\nOriginal prepared dataset:")

        print(
            "Training shape:",
            data["X_train"].shape
        )

        print(
            "Validation shape:",
            data["X_validation"].shape
        )

        print(
            "Testing shape:",
            data["X_test"].shape
        )

        print(
            "Original number of features:",
            data["X_train"].shape[1]
        )

        # Train all five baseline models.
        results = compare_baselines(
            data,
            config,
            output_dir
        )

        # Let the user select the preferred configuration.
        selected = select_model(results)

        if selected is None:

            print("\nExited without tuning.")
            print("Results saved in:", output_dir)

            return

        save_json(
            selected,
            output_dir / "selected_pca_model.json"
        )

        # Tune only the manually selected configuration.
        tune_selected_model(
            data,
            config,
            selected,
            output_dir
        )

        # Evaluate the baseline and tuned models on test data.
        final_evaluation(
            data,
            selected,
            output_dir
        )

    except KeyboardInterrupt:

        print("\nExperiment interrupted.")
        print("Completed results are preserved.")

    print("\nResults saved in:")
    print(output_dir)


if __name__ == "__main__":
    main()