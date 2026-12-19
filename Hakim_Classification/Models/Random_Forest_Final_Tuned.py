
import os
import time
import json
import joblib
import optuna
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedGroupKFold, cross_validate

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

from Features_Preprocessors_RF import build_P17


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


# Group identical feature rows together during cross-validation.
groups = pd.util.hash_pandas_object(
    X_train,
    index=False
)


# --------------------------------------------------
# 2. BUILD PREPROCESSING PIPELINE
# --------------------------------------------------

print("\n========== BUILDING PREPROCESSOR ==========")

preprocessor = build_P17(
    numerical_columns,
    categorical_columns,
    scale_numeric=True
)


# --------------------------------------------------
# 3. CROSS-VALIDATION CONFIGURATION
# --------------------------------------------------

cv = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)


# --------------------------------------------------
# 4. OPTUNA CONSTRAINTS
# --------------------------------------------------

# Minimum acceptable validation ROC-AUC
MIN_VALIDATION_ROC_AUC = 0.946

# Maximum acceptable difference between
# training accuracy and validation accuracy
MAX_ACCURACY_GAP = 0.07


def constraints_func(trial):

    validation_roc_auc = trial.user_attrs["validation_roc_auc"]

    accuracy_gap = trial.user_attrs["accuracy_gap"]

    # Optuna considers a constraint satisfied
    # when its returned value is <= 0.

    return (
        MIN_VALIDATION_ROC_AUC - validation_roc_auc,
        accuracy_gap - MAX_ACCURACY_GAP
    )


# --------------------------------------------------
# 5. OPTUNA OBJECTIVE FUNCTION
# --------------------------------------------------

def objective(trial):

    # ----------------------------------------------
    # Hyperparameter search space
    # ----------------------------------------------

    n_estimators = trial.suggest_int(
        "n_estimators",
        100,
        500,
        step=50
    )

    max_depth = trial.suggest_categorical(
        "max_depth",
        [None, 10, 15, 20, 25, 30, 40]
    )

    min_samples_split = trial.suggest_int(
        "min_samples_split",
        2,
        20
    )

    min_samples_leaf = trial.suggest_int(
        "min_samples_leaf",
        1,
        10
    )

    max_features = trial.suggest_categorical(
        "max_features",
        ["sqrt", "log2", 0.5]
    )

    class_weight = trial.suggest_categorical(
        "class_weight",
        [None, "balanced"]
    )


    # ----------------------------------------------
    # Configure Random Forest
    # ----------------------------------------------

    RF = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_split=min_samples_split,
        min_samples_leaf=min_samples_leaf,
        max_features=max_features,
        class_weight=class_weight,
        random_state=42,
        n_jobs=1
    )


    # ----------------------------------------------
    # Build complete classification pipeline
    # ----------------------------------------------

    model_pipeline = build_classification_pipeline(
        preprocessor,
        RF,
        reduction="pca",
        reduction_params={"n_components": 0.95}
    )


    # ----------------------------------------------
    # Evaluate using cross-validation
    # ----------------------------------------------

    scoring = {
        "accuracy": "accuracy",
        "roc_auc": "roc_auc"
    }

    scores = cross_validate(
        model_pipeline,
        X_train,
        y_train,
        cv=cv,
        groups=groups,
        scoring=scoring,
        return_train_score=True,
        n_jobs=-1
    )


    # ----------------------------------------------
    # Calculate mean training and validation metrics
    # ----------------------------------------------

    train_accuracy = scores["train_accuracy"].mean()

    train_roc_auc = scores["train_roc_auc"].mean()

    validation_accuracy = scores["test_accuracy"].mean()

    validation_roc_auc = scores["test_roc_auc"].mean()


    # ----------------------------------------------
    # Calculate absolute accuracy gap
    # ----------------------------------------------

    accuracy_gap = abs(
        train_accuracy - validation_accuracy
    )


    # ----------------------------------------------
    # Save metrics for Optuna constraints
    # ----------------------------------------------

    trial.set_user_attr(
        "train_accuracy",
        train_accuracy
    )

    trial.set_user_attr(
        "train_roc_auc",
        train_roc_auc
    )

    trial.set_user_attr(
        "validation_accuracy",
        validation_accuracy
    )

    trial.set_user_attr(
        "validation_roc_auc",
        validation_roc_auc
    )

    trial.set_user_attr(
        "accuracy_gap",
        accuracy_gap
    )


    # ----------------------------------------------
    # Check constraints
    # ----------------------------------------------

    gap_satisfied = (
        accuracy_gap <= MAX_ACCURACY_GAP
    )

    roc_satisfied = (
        validation_roc_auc >= MIN_VALIDATION_ROC_AUC
    )

    feasible = gap_satisfied and roc_satisfied


    # ----------------------------------------------
    # Print trial results
    # ----------------------------------------------

    print("\n" + "=" * 60)

    print(f"TRIAL {trial.number}")

    print("=" * 60)

    print(f"Training Accuracy:    {train_accuracy:.5f}")

    print(f"Training ROC-AUC:     {train_roc_auc:.5f}")

    print(f"Validation Accuracy:  {validation_accuracy:.5f}")

    print(f"Validation ROC-AUC:   {validation_roc_auc:.5f}")

    print(f"Accuracy Gap:         {accuracy_gap:.5f}")

    print("-" * 60)

    print(
        "Gap Constraint:",
        "PASSED" if gap_satisfied else "FAILED"
    )

    print(
        "ROC-AUC Constraint:",
        "PASSED" if roc_satisfied else "FAILED"
    )

    print(
        "Overall:",
        "FEASIBLE" if feasible else "NOT FEASIBLE"
    )

    print("=" * 60)


    # ----------------------------------------------
    # Optimization objective
    # ----------------------------------------------

    # Maximize validation ROC-AUC.
    # The constraints determine which trials
    # are considered feasible.

    return validation_roc_auc


# --------------------------------------------------
# 6. RUN OPTUNA OPTIMIZATION
# --------------------------------------------------

print("\n========== STARTING OPTUNA OPTIMIZATION ==========")

study = optuna.create_study(
    direction="maximize",
    study_name="Random_Forest_P17_PCA_Constrained",
    sampler=optuna.samplers.TPESampler(
        seed=42,
        constraints_func=constraints_func
    )
)


optimization_start = time.time()

study.optimize(
    objective,
    n_trials=50
)

optimization_time = time.time() - optimization_start


# --------------------------------------------------
# 7. SELECT BEST FEASIBLE TRIAL
# --------------------------------------------------

print("\n========== OPTUNA RESULTS ==========")

# A feasible trial must satisfy BOTH constraints.

feasible_trials = [
    trial for trial in study.trials

    if trial.state == optuna.trial.TrialState.COMPLETE

    and trial.user_attrs["validation_roc_auc"]
    >= MIN_VALIDATION_ROC_AUC

    and trial.user_attrs["accuracy_gap"]
    <= MAX_ACCURACY_GAP
]


print("Total trials:", len(study.trials))

print("Feasible trials:", len(feasible_trials))

print(
    "Optimization time:",
    round(optimization_time, 2),
    "seconds"
)


# ----------------------------------------------
# Stop if no trial satisfies both constraints
# ----------------------------------------------

if not feasible_trials:

    print("\nNO TRIAL SATISFIED BOTH CONSTRAINTS.")

    print(
        "Try increasing n_trials or adjusting "
        "the search space."
    )

    raise RuntimeError(
        "No feasible Random Forest model was found."
    )


# ----------------------------------------------
# Select the feasible trial with highest ROC-AUC
# ----------------------------------------------

best_trial = max(
    feasible_trials,
    key=lambda trial: trial.value
)

best_params = best_trial.params


print("\n========== BEST FEASIBLE MODEL ==========")

print(
    "Best Validation ROC-AUC:",
    best_trial.value
)

print(
    "Training Accuracy:",
    best_trial.user_attrs["train_accuracy"]
)

print(
    "Training ROC-AUC:",
    best_trial.user_attrs["train_roc_auc"]
)

print(
    "Validation Accuracy:",
    best_trial.user_attrs["validation_accuracy"]
)

print(
    "Validation ROC-AUC:",
    best_trial.user_attrs["validation_roc_auc"]
)

print(
    "Accuracy Gap:",
    best_trial.user_attrs["accuracy_gap"]
)

print("\nBest Hyperparameters:")

for parameter, value in best_params.items():

    print(parameter, ":", value)


# --------------------------------------------------
# 8. BUILD FINAL MODEL USING BEST PARAMETERS
# --------------------------------------------------

best_RF = RandomForestClassifier(
    n_estimators=best_params["n_estimators"],
    max_depth=best_params["max_depth"],
    min_samples_split=best_params["min_samples_split"],
    min_samples_leaf=best_params["min_samples_leaf"],
    max_features=best_params["max_features"],
    class_weight=best_params["class_weight"],
    random_state=42,
    n_jobs=1
)


final_model = build_classification_pipeline(
    preprocessor,
    best_RF,
    reduction="pca",
    reduction_params={"n_components": 0.95}
)


# --------------------------------------------------
# 9. VALIDATION SET EVALUATION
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
# 10. TRAIN FINAL MODEL ON COMPLETE TRAINING SET
# --------------------------------------------------

print("\n========== TRAINING FINAL TUNED MODEL ==========")

training_start = time.time()

final_model.fit(
    X_train,
    y_train
)

training_time = time.time() - training_start


print("Training completed successfully.")

print(
    "Training time:",
    round(training_time, 2),
    "seconds"
)


# --------------------------------------------------
# 11. TRAINING SET EVALUATION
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
# 12. FINAL TEST SET EVALUATION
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
# 13. DETAILED TEST EVALUATION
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
# 14. SAVE FINAL TRAINED MODEL
# --------------------------------------------------

os.makedirs("Saved_Models", exist_ok=True)

MODEL_PATH = "Saved_Models/Random_Forest_Final_Tuned.joblib"

joblib.dump(
    final_model,
    MODEL_PATH
)

print("\nFinal model saved successfully:", MODEL_PATH)


# --------------------------------------------------
# 15. SAVE OPTUNA RESULTS
# --------------------------------------------------

os.makedirs("Optuna_Params", exist_ok=True)

os.makedirs("Optuna_Trials", exist_ok=True)


# Save best hyperparameters

with open(
    "Optuna_Params/Random_Forest_Optuna_Best_Params.json",
    "w"
) as file:

    json.dump(
        best_params,
        file,
        indent=4
    )


# Save all Optuna trials

study.trials_dataframe().to_csv(
    "Optuna_Trials/Random_Forest_Optuna_Trials.csv",
    index=False
)


# --------------------------------------------------
# 16. SAVE FINAL RESULTS
# --------------------------------------------------

final_results = pd.DataFrame([{

    "Model": "Random Forest",

    "Preprocessing": "P17",

    "Scaling": True,

    "Reduction": "PCA",

    "PCA_N_Components": 0.95,

    "Optimization": "Optuna",

    "Optimization_Metric": "ROC-AUC",

    "Best_CV_ROC_AUC": best_trial.value,

    # CONSTRAINTS

    "Minimum_Validation_ROC_AUC": MIN_VALIDATION_ROC_AUC,

    "Maximum_Accuracy_Gap": MAX_ACCURACY_GAP,

    "Selected_Accuracy_Gap": best_trial.user_attrs["accuracy_gap"],

    # OPTUNA PARAMETERS

    "N_Estimators": best_params["n_estimators"],

    "Max_Depth": best_params["max_depth"],

    "Min_Samples_Split": best_params["min_samples_split"],

    "Min_Samples_Leaf": best_params["min_samples_leaf"],

    "Max_Features": best_params["max_features"],

    "Class_Weight": best_params["class_weight"],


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
    "Results/Random_Forest_Final_Tuned_Results.csv",
    index=False
)


# --------------------------------------------------
# 17. DISPLAY SAVED RESULTS
# --------------------------------------------------

print("\n========== ALL RESULTS SAVED ==========")

print("Model:", MODEL_PATH)

print(
    "Best parameters:",
    "Optuna_Params/Random_Forest_Optuna_Best_Params.json"
)

print(
    "Optuna trials:",
    "Optuna_Trials/Random_Forest_Optuna_Trials.csv"
)

print(
    "Final results:",
    "Random_Forest_Final_Tuned_Results.csv"
)
