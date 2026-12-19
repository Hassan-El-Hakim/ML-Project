import time
import json
import joblib
import optuna
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold, cross_val_score, cross_validate
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix
)

from preprocessing import (
    load_and_prepare_data,
    build_classification_pipeline
)

from Features_Preprocessors import build_P20


# --------------------------------------------------
# 1. LOAD AND PREPARE DATA
# --------------------------------------------------

(
    X_train,
    X_test,
    y_train,
    y_test,
    numerical_columns,
    categorical_columns
) = load_and_prepare_data()


print("\n========== DATASET INFORMATION ==========")
print("Training samples:", X_train.shape[0])
print("Testing samples:", X_test.shape[0])


# --------------------------------------------------
# 2. BUILD PREPROCESSING PIPELINE
# --------------------------------------------------

print("\n========== BUILDING PREPROCESSOR ==========")

preprocessor = build_P20(
    numerical_columns,
    categorical_columns,
    scale_numeric=True
)


# --------------------------------------------------
# 3. CROSS-VALIDATION CONFIGURATION
# --------------------------------------------------

# Group identical feature rows together during cross-validation.
groups = pd.util.hash_pandas_object(
    X_train,
    index=False
)


cv = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)


# --------------------------------------------------
# 4. OPTUNA OBJECTIVE FUNCTION
# --------------------------------------------------

def objective(trial):

    # ----------------------------------------------
    # Hyperparameter search space
    # ----------------------------------------------

    C = trial.suggest_float(
        "C",
        0.001,
        100,
        log=True
    )

    solver = trial.suggest_categorical(
        "solver",
        ["lbfgs", "liblinear"]
    )

    class_weight = trial.suggest_categorical(
        "class_weight",
        [None, "balanced"]
    )

    # ----------------------------------------------
    # Configure Logistic Regression
    # ----------------------------------------------

    LR = LogisticRegression(
        C=C,
        solver=solver,
        penalty="l2",
        class_weight=class_weight,
        max_iter=2000,
        random_state=42
    )

    # ----------------------------------------------
    # Build complete classification pipeline
    # ----------------------------------------------

    model_pipeline = build_classification_pipeline(
        preprocessor,
        LR,
        reduction="none"
    )

    # ----------------------------------------------
    # Evaluate using cross-validation
    # ----------------------------------------------

    scores = cross_val_score(
        model_pipeline,
        X_train,
        y_train,
        cv=cv,
        groups=groups,
        scoring="roc_auc",
        n_jobs=-1
    )

    mean_roc_auc = scores.mean()

    return mean_roc_auc


# --------------------------------------------------
# 5. RUN OPTUNA OPTIMIZATION
# --------------------------------------------------

print("\n========== STARTING OPTUNA OPTIMIZATION ==========")

study = optuna.create_study(
    direction="maximize",
    study_name="Logistic_Regression_P20"
)

optimization_start = time.time()

study.optimize(
    objective,
    n_trials=50
)

optimization_time = time.time() - optimization_start


# --------------------------------------------------
# 6. DISPLAY BEST HYPERPARAMETERS
# --------------------------------------------------

print("\n========== OPTUNA RESULTS ==========")

print("Best ROC-AUC:", study.best_value)

print("\nBest Hyperparameters:")

for parameter, value in study.best_params.items():
    print(parameter, ":", value)

print("\nOptimization time:",
      round(optimization_time, 2), "seconds")


# --------------------------------------------------
# 7. BUILD FINAL MODEL USING BEST PARAMETERS
# --------------------------------------------------

best_params = study.best_params

best_LR = LogisticRegression(
    C=best_params["C"],
    solver=best_params["solver"],
    penalty="l2",
    class_weight=best_params["class_weight"],
    max_iter=2000,
    random_state=42
)


final_model = build_classification_pipeline(
    preprocessor,
    best_LR,
    reduction="none"
)


# --------------------------------------------------
# 8. VALIDATION SET EVALUATION
# --------------------------------------------------

print("\n========== VALIDATION SET EVALUATION ==========")

scoring = {
    "accuracy": "accuracy",
    "precision": "precision",
    "recall": "recall",
    "f1": "f1",
    "roc_auc": "roc_auc"
}

validation_results = cross_validate(
    final_model,
    X_train,
    y_train,
    cv=cv,
    groups=groups,
    scoring=scoring,
    n_jobs=-1
)

validation_metrics = {
    metric: validation_results[f"test_{metric}"].mean()
    for metric in scoring
}

print("\nVALIDATION RESULTS")

for metric, value in validation_metrics.items():
    print(f"Validation {metric.upper()}: {value:.4f}")


# --------------------------------------------------
# 9. TRAIN FINAL MODEL ON COMPLETE TRAINING SET
# --------------------------------------------------

print("\n========== TRAINING FINAL TUNED MODEL ==========")

training_start = time.time()

final_model.fit(
    X_train,
    y_train
)

training_time = time.time() - training_start

print("Training completed successfully.")
print("Training time:", round(training_time, 2), "seconds")


# --------------------------------------------------
# 10. TRAINING SET EVALUATION
# --------------------------------------------------

print("\n========== TRAINING SET EVALUATION ==========")

y_train_pred = final_model.predict(X_train)

y_train_prob = final_model.predict_proba(X_train)[:, 1]

train_accuracy = accuracy_score(y_train, y_train_pred)
train_precision = precision_score(y_train, y_train_pred)
train_recall = recall_score(y_train, y_train_pred)
train_f1 = f1_score(y_train, y_train_pred)
train_roc_auc = roc_auc_score(y_train, y_train_prob)


print("\nTRAIN RESULTS")
print("Accuracy:", train_accuracy)
print("Precision:", train_precision)
print("Recall:", train_recall)
print("F1 Score:", train_f1)
print("ROC-AUC:", train_roc_auc)


# --------------------------------------------------
# 11. FINAL TEST SET EVALUATION
# --------------------------------------------------

print("\n========== FINAL TEST SET EVALUATION ==========")

y_test_pred = final_model.predict(X_test)

y_test_prob = final_model.predict_proba(X_test)[:, 1]


test_accuracy = accuracy_score(y_test, y_test_pred)
test_precision = precision_score(y_test, y_test_pred)
test_recall = recall_score(y_test, y_test_pred)
test_f1 = f1_score(y_test, y_test_pred)
test_roc_auc = roc_auc_score(y_test, y_test_prob)


print("\nTEST RESULTS")
print("Accuracy:", test_accuracy)
print("Precision:", test_precision)
print("Recall:", test_recall)
print("F1 Score:", test_f1)
print("ROC-AUC:", test_roc_auc)


# --------------------------------------------------
# 12. DETAILED TEST EVALUATION
# --------------------------------------------------

print("\n========== CLASSIFICATION REPORT ==========")

print(
    classification_report(
        y_test,
        y_test_pred
    )
)


print("\n========== CONFUSION MATRIX ==========")

conf_matrix = confusion_matrix(
    y_test,
    y_test_pred
)

print(conf_matrix)


# --------------------------------------------------
# 13. SAVE FINAL TRAINED MODEL
# --------------------------------------------------

MODEL_PATH = "Saved_Models/Logistic_Regression_Final_Tuned.joblib"

joblib.dump(
    final_model,
    MODEL_PATH
)

print("\nFinal model saved successfully:", MODEL_PATH)


# --------------------------------------------------
# 14. SAVE OPTUNA RESULTS
# --------------------------------------------------

with open(
    "Optuna_Params/Logistic_Regression_Optuna_Best_Params.json",
    "w"
) as file:

    json.dump(
        best_params,
        file,
        indent=4
    )


study.trials_dataframe().to_csv(
    "Optuna_Trials/Logistic_Regression_Optuna_Trials.csv",
    index=False
)


# --------------------------------------------------
# 15. SAVE FINAL RESULTS
# --------------------------------------------------

final_results = pd.DataFrame([{
    "Model": "Logistic Regression",
    "Preprocessing": "P20",
    "Scaling": True,
    "Reduction": "None",
    "Optimization": "Optuna",
    "Optimization_Metric": "ROC-AUC",
    "Best_CV_ROC_AUC": study.best_value,

    # TRAIN METRICS
    "Train_Accuracy": train_accuracy,
    "Train_Precision": train_precision,
    "Train_Recall": train_recall,
    "Train_F1": train_f1,
    "Train_ROC_AUC": train_roc_auc,

    # VALIDATION METRICS
    "Validation_Accuracy": validation_metrics["accuracy"],
    "Validation_Precision": validation_metrics["precision"],
    "Validation_Recall": validation_metrics["recall"],
    "Validation_F1": validation_metrics["f1"],
    "Validation_ROC_AUC": validation_metrics["roc_auc"],

    # TEST METRICS
    "Test_Accuracy": test_accuracy,
    "Test_Precision": test_precision,
    "Test_Recall": test_recall,
    "Test_F1": test_f1,
    "Test_ROC_AUC": test_roc_auc,

    # CONFUSION MATRIX
    "Confusion_Matrix": str(conf_matrix.tolist()),

    # TIMING
    "Optimization_Time": optimization_time,
    "Training_Time": training_time
}])


final_results.to_csv(
    "Logistic_Regression_Final_Tuned_Results.csv",
    index=False
)


# --------------------------------------------------
# 16. DISPLAY SAVED RESULTS
# --------------------------------------------------

print("\n========== ALL RESULTS SAVED ==========")

print("Model:", MODEL_PATH)
print("Best parameters: Logistic_Regression_Optuna_Best_Params.json")
print("Optuna trials: Logistic_Regression_Optuna_Trials.csv")
print("Final results: Logistic_Regression_Final_Tuned_Results.csv")