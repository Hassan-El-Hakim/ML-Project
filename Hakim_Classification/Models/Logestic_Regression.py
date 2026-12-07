import time
import pandas as pd


from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate

from preprocessing import (
    load_and_prepare_data,
    build_P1,
    build_classification_pipeline
)


# Load prepared data
(
    X_train, X_test,
    y_train, y_test,
    numerical_columns, categorical_columns
) = load_and_prepare_data()


# Logestic Regression Model
LR = LogisticRegression(
    max_iter=1000,
    random_state=42
)

# Cross-Validation
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

# Scoring values
scoring = [
    "accuracy",
    "precision",
    "recall",
    "f1",
    "roc_auc"
]



P1_combinations = [
    {"scale": False, "reduction": "none"},
    {"scale": True,  "reduction": "none"},
    {"scale": False, "reduction": "pca"},
    {"scale": True,  "reduction": "pca"},
    {"scale": False, "reduction": "lda"},
    {"scale": True,  "reduction": "lda"}
]




results = []

for i, combination in enumerate(P1_combinations, start=1):

    scale = combination["scale"]
    reduction = combination["reduction"]

    experiment_name = f"P1_{i}"

    print(
        f"\nRunning {experiment_name}: "
        f"Scaling={scale}, Reduction={reduction}"
    )

    # Build P1 preprocessing
    preprocessor = build_P1(
        numerical_columns,
        categorical_columns,
        scale_numeric=scale
    )

    # Configure dimensionality reduction
    reduction_params = None

    if reduction == "pca":
        reduction_params = {"n_components": 0.95}

    elif reduction == "lda":
        reduction_params = {"n_components": 1}

    # Build complete pipeline
    pipeline = build_classification_pipeline(
        preprocessor=preprocessor,
        classifier=LR,
        reduction=reduction,
        reduction_params=reduction_params
    )

    # Run cross-validation
    start_time = time.time()

    cv_results = cross_validate(
        pipeline,
        X_train,
        y_train,
        cv=cv,
        scoring=scoring,
        n_jobs=-1
    )

    elapsed_time = time.time() - start_time

    # Store experiment results
    results.append({
        "Experiment": experiment_name,
        "Scaling": scale,
        "Reduction": reduction,
        "Accuracy": cv_results["test_accuracy"].mean(),
        "Precision": cv_results["test_precision"].mean(),
        "Recall": cv_results["test_recall"].mean(),
        "F1": cv_results["test_f1"].mean(),
        "ROC_AUC": cv_results["test_roc_auc"].mean(),
        "Training_Time": elapsed_time
    })


# Convert results into a DataFrame
results_df = pd.DataFrame(results)

print("\n========== LOGISTIC REGRESSION RESULTS ==========")
print(results_df.to_string(index=False))


results_df.to_csv(
    "logistic_regression_P1_results.csv",
    index=False
)