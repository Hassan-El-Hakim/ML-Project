import time
import joblib
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold, cross_validate
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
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


# --------------------------------------------------
# 2. MODEL CONFIGURATION
# --------------------------------------------------

LR = LogisticRegression(
    max_iter=2000,
    random_state=42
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
# 3. EXPERIMENT CONFIGURATIONS
# --------------------------------------------------

SCALING_OPTIONS = [
    True,
    False
]

REDUCTIONS = [
    "none",
    "pca",
    "lda"
]


results = []


# --------------------------------------------------
# 4. RUN ALL SIX EXPERIMENTS
# --------------------------------------------------

for scale_numeric in SCALING_OPTIONS:

    for reduction in REDUCTIONS:

        experiment_id = (
            f"Scaling_{scale_numeric}_{reduction.upper()}"
        )

        print("\n" + "=" * 65)
        print("Experiment:", experiment_id)
        print("Scaling:", scale_numeric)
        print("Reduction:", reduction)
        print("=" * 65)


        # --------------------------------------------------
        # BUILD P20 PREPROCESSOR
        # --------------------------------------------------

        preprocessor = build_P20(
            numerical_columns,
            categorical_columns,
            scale_numeric=scale_numeric
        )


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
        # BUILD COMPLETE CLASSIFICATION PIPELINE
        # --------------------------------------------------

        model_pipeline = build_classification_pipeline(
            preprocessor,
            LR,
            reduction=reduction,
            reduction_params=reduction_params
        )


        # --------------------------------------------------
        # 1. CROSS-VALIDATION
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

        cv_time = time.time() - start_time


        # --------------------------------------------------
        # 2. FIT ON COMPLETE TRAINING SET
        # --------------------------------------------------

        start_time = time.time()

        model_pipeline.fit(
            X_train,
            y_train
        )

        fit_time = time.time() - start_time


        # --------------------------------------------------
        # 3. TEST SET EVALUATION
        # --------------------------------------------------

        y_test_pred = model_pipeline.predict(X_test)

        y_test_prob = model_pipeline.predict_proba(X_test)[:, 1]


        test_accuracy = accuracy_score(y_test, y_test_pred)
        test_precision = precision_score(y_test, y_test_pred)
        test_recall = recall_score(y_test, y_test_pred)
        test_f1 = f1_score(y_test, y_test_pred)
        test_roc_auc = roc_auc_score(y_test, y_test_prob)

        conf_matrix = confusion_matrix(
            y_test,
            y_test_pred
        )


        # --------------------------------------------------
        # 4. SAVE THE INDIVIDUAL MODEL
        # --------------------------------------------------

        model_path = f"Saved_Models/Logistic_Regression_{experiment_id}.joblib"

        joblib.dump(
            model_pipeline,
            model_path
        )


        # --------------------------------------------------
        # 5. STORE RESULTS
        # --------------------------------------------------

        result = {

            "Experiment": experiment_id,
            "Scaling": scale_numeric,
            "Reduction": reduction,

            # Training CV results
            "Train_Accuracy": scores["train_accuracy"].mean(),
            "Train_Precision": scores["train_precision"].mean(),
            "Train_Recall": scores["train_recall"].mean(),
            "Train_F1": scores["train_f1"].mean(),
            "Train_ROC_AUC": scores["train_roc_auc"].mean(),

            # Validation CV results
            "Validation_Accuracy": scores["test_accuracy"].mean(),
            "Validation_Precision": scores["test_precision"].mean(),
            "Validation_Recall": scores["test_recall"].mean(),
            "Validation_F1": scores["test_f1"].mean(),
            "Validation_ROC_AUC": scores["test_roc_auc"].mean(),

            # Test results
            "Test_Accuracy": test_accuracy,
            "Test_Precision": test_precision,
            "Test_Recall": test_recall,
            "Test_F1": test_f1,
            "Test_ROC_AUC": test_roc_auc,

            "CV_Time": cv_time,
            "Fit_Time": fit_time,

            "Model_Path": model_path,

            "Confusion_Matrix": conf_matrix.tolist()
        }

        results.append(result)


        # --------------------------------------------------
        # 6. PRINT EXPERIMENT RESULTS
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
        print("Accuracy:", test_accuracy)
        print("Precision:", test_precision)
        print("Recall:", test_recall)
        print("F1:", test_f1)
        print("ROC-AUC:", test_roc_auc)

        print("\nCONFUSION MATRIX")
        print(conf_matrix)

        print("\nCV Time:", cv_time)
        print("Fit Time:", fit_time)

        print("\nModel saved:", model_path)


# --------------------------------------------------
# 5. FINAL COMPARISON TABLE
# --------------------------------------------------

results_df = pd.DataFrame(results)

print("\n========== LOGISTIC REGRESSION COMPARISON ==========")

print(
    results_df.to_string(index=False)
)


# --------------------------------------------------
# 6. EXPORT RESULTS
# --------------------------------------------------

results_df.to_csv(
    "Logistic_Regression_Comparing_Results.csv",
    index=False
)

print("\nAll experiment results saved successfully.")