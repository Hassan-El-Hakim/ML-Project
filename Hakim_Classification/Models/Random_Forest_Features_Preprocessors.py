import time
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedGroupKFold, cross_validate
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

from preprocessing import (
    load_and_prepare_data,
    build_classification_pipeline,
    build_P4
)

from preproccesing_mixed_RF import (
    build_P16
)

from Features_Preprocessors_RF import (
    build_CX1,
    build_CX2,
    build_CX3,
    build_CX4,
    build_CX5,
    build_CX6,
    build_CX7,
    build_CX8,
    build_CX9,
    build_CX10,
    build_CX11,
    build_CX12,
    build_CX13,
    build_P17,
    build_P18,
    build_P19,
    build_P20
)


# --------------------------------------------------
# LOAD AND PREPARE DATA
# --------------------------------------------------

(
    X_train,
    X_test,
    y_train,
    y_test,
    numerical_columns,
    categorical_columns
) = load_and_prepare_data()


# --------------------------------------------------
# MODEL CONFIGURATION
# --------------------------------------------------

RF = RandomForestClassifier(
    n_estimators=100,
    max_depth=20,
    min_samples_split=10,
    min_samples_leaf=5,
    random_state=42,
    n_jobs=1
)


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


scoring = [
    "accuracy",
    "precision",
    "recall",
    "f1",
    "roc_auc"
]


# --------------------------------------------------
# PREPROCESSING EXPERIMENTS
# --------------------------------------------------

PREPROCESSING_EXPERIMENTS = {
    "P4": build_P4,
    "P16": build_P16,
    "CX1": build_CX1,
    "CX2": build_CX2,
    "CX3": build_CX3,
    "CX4": build_CX4,
    "CX5": build_CX5,
    "CX6": build_CX6,
    "CX7": build_CX7,
    "CX8": build_CX8,
    "CX9": build_CX9,
    "CX10": build_CX10,
    "CX11": build_CX11,
    "CX12": build_CX12,
    "CX13": build_CX13,
    "P17": build_P17,
    "P18": build_P18,
    "P19": build_P19,
    "P20": build_P20,
}


REDUCTIONS = [
    "none",
    "pca",
    "lda"
]


results = []


# --------------------------------------------------
# RUN ALL PREPROCESSING AND REDUCTION COMBINATIONS
# --------------------------------------------------

for experiment_name, build_function in PREPROCESSING_EXPERIMENTS.items():

    print("\n" + "=" * 60)
    print("Preprocessing experiment:", experiment_name)
    print("=" * 60)

    # Build the selected preprocessing pipeline
    preprocessor = build_function(
        numerical_columns,
        categorical_columns,
        scale_numeric=True
    )

    for reduction in REDUCTIONS:

        experiment_id = (
            f"{experiment_name}_{REDUCTIONS.index(reduction) + 1}"
        )

        print("\n" + "-" * 60)
        print("Experiment:", experiment_id)
        print("Scaling:", True)
        print("Reduction:", reduction)
        print("-" * 60)

        # --------------------------------------------------
        # CONFIGURE DIMENSIONALITY REDUCTION
        # --------------------------------------------------

        reduction_params = None

        if reduction == "pca":
            reduction_params = {
                "n_components": 0.95
            }

        elif reduction == "lda":
            reduction_params = {
                "n_components": 1
            }

        # --------------------------------------------------
        # BUILD CLASSIFICATION PIPELINE
        # --------------------------------------------------

        model_pipeline = build_classification_pipeline(
            preprocessor,
            RF,
            reduction,
            reduction_params=reduction_params
        )

        # --------------------------------------------------
        # 1. CROSS-VALIDATION: TRAINING + VALIDATION SCORES
        # --------------------------------------------------

        start_time = time.time()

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

        cv_elapsed_time = time.time() - start_time

        # --------------------------------------------------
        # 2. FIT ON THE COMPLETE TRAINING SET
        # --------------------------------------------------

        start_time = time.time()

        model_pipeline.fit(X_train, y_train)

        fit_elapsed_time = time.time() - start_time

        # --------------------------------------------------
        # 3. EVALUATE ON THE TEST SET
        # --------------------------------------------------

        y_test_pred = model_pipeline.predict(X_test)

        y_test_prob = model_pipeline.predict_proba(X_test)[:, 1]

        test_accuracy = accuracy_score(y_test, y_test_pred)
        test_precision = precision_score(y_test, y_test_pred)
        test_recall = recall_score(y_test, y_test_pred)
        test_f1 = f1_score(y_test, y_test_pred)
        test_roc_auc = roc_auc_score(y_test, y_test_prob)

        # --------------------------------------------------
        # 4. SAVE ALL RESULTS
        # --------------------------------------------------

        result = {
            "Experiment": experiment_id,
            "Scaling": True,
            "Reduction": reduction,

            # Mean training CV scores
            "Train_Accuracy": scores["train_accuracy"].mean(),
            "Train_Precision": scores["train_precision"].mean(),
            "Train_Recall": scores["train_recall"].mean(),
            "Train_F1": scores["train_f1"].mean(),
            "Train_ROC_AUC": scores["train_roc_auc"].mean(),

            # Mean validation CV scores
            "Validation_Accuracy": scores["test_accuracy"].mean(),
            "Validation_Precision": scores["test_precision"].mean(),
            "Validation_Recall": scores["test_recall"].mean(),
            "Validation_F1": scores["test_f1"].mean(),
            "Validation_ROC_AUC": scores["test_roc_auc"].mean(),

            # Test scores
            "Test_Accuracy": test_accuracy,
            "Test_Precision": test_precision,
            "Test_Recall": test_recall,
            "Test_F1": test_f1,
            "Test_ROC_AUC": test_roc_auc,

            "CV_Time": cv_elapsed_time,
            "Final_Fit_Time": fit_elapsed_time
        }

        results.append(result)

        # --------------------------------------------------
        # 5. PRINT RESULTS AFTER EACH EXPERIMENT
        # --------------------------------------------------

        print("\nTRAINING CV RESULTS")
        print("Accuracy:", result["Train_Accuracy"])
        print("Precision:", result["Train_Precision"])
        print("Recall:", result["Train_Recall"])
        print("F1:", result["Train_F1"])
        print("ROC-AUC:", result["Train_ROC_AUC"])

        print("\nVALIDATION CV RESULTS")
        print("Accuracy:", result["Validation_Accuracy"])
        print("Precision:", result["Validation_Precision"])
        print("Recall:", result["Validation_Recall"])
        print("F1:", result["Validation_F1"])
        print("ROC-AUC:", result["Validation_ROC_AUC"])

        print("\nTEST RESULTS")
        print("Accuracy:", result["Test_Accuracy"])
        print("Precision:", result["Test_Precision"])
        print("Recall:", result["Test_Recall"])
        print("F1:", result["Test_F1"])
        print("ROC-AUC:", result["Test_ROC_AUC"])

        print("\nCV Time:", result["CV_Time"])
        print("Final Fit Time:", result["Final_Fit_Time"])


# --------------------------------------------------
# FINAL RESULTS TABLE
# --------------------------------------------------

results_df = pd.DataFrame(results)

print("\n========== RF FEATURES PREPROCESSORS RESULTS ==========")
print(results_df.to_string(index=False))


# --------------------------------------------------
# EXPORT RESULTS
# --------------------------------------------------

results_df.to_csv(
    "Results/ResultsRandom_Forest_Features_Preprocessors_Results.csv",
    index=False
)

print("\nResults saved successfully.")