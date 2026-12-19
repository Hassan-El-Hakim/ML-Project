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
    build_P1,
    build_P2,
    build_P3,
    build_P4,
    build_P5,
    build_P6,
    build_P7,
    build_P8,
    build_P9,
    build_P10,
    build_classification_pipeline
)


(
    X_train, X_test,
    y_train, y_test,
    numerical_columns, categorical_columns
) = load_and_prepare_data()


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


preprocessing_configs = {
    "P1": build_P1,
    "P2": build_P2,
    "P3": build_P3,
    "P4": build_P4,
    "P5": build_P5,
    "P6": build_P6,
    "P7": build_P7,
    "P8": build_P8,
    "P9": build_P9,
    "P10": build_P10
}


combinations = [
    {"scale": False, "reduction": "none"},
    {"scale": False, "reduction": "pca"},
    {"scale": False, "reduction": "lda"},
]


results = []


for preprocessing_name, preprocessing_function in preprocessing_configs.items():

    for i, combination in enumerate(combinations, start=1):

        scale = combination["scale"]
        reduction = combination["reduction"]

        experiment_name = f"{preprocessing_name}_{i}"

        print("\n" + "=" * 60)
        print("Experiment:", experiment_name)
        print("Scaling:", scale)
        print("Reduction:", reduction)
        print("=" * 60)

        preprocessor = preprocessing_function(
            numerical_columns,
            categorical_columns,
            scale_numeric=scale
        )

        reduction_params = None

        if reduction == "pca":
            reduction_params = {"n_components": 0.95}

        elif reduction == "lda":
            reduction_params = {"n_components": 1}

        pipeline = build_classification_pipeline(
            preprocessor=preprocessor,
            classifier=RF,
            reduction=reduction,
            reduction_params=reduction_params
        )

        # --------------------------------------------------
        # 1. CROSS-VALIDATION: TRAINING + VALIDATION SCORES
        # --------------------------------------------------

        start_time = time.time()

        cv_results = cross_validate(
            pipeline,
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

        pipeline.fit(X_train, y_train)
        print("\nChecking fitted pipeline:")

        print("Preprocessor fitted:",
            hasattr(pipeline.named_steps["preprocessing"], "transformers_")
            if hasattr(pipeline.named_steps["preprocessing"], "transformers_")
            else "Nested pipeline")

        print("Pipeline fitted successfully.")

        fit_elapsed_time = time.time() - start_time

        # --------------------------------------------------
        # 3. EVALUATE ON THE TEST SET
        # --------------------------------------------------

        y_test_pred = pipeline.predict(X_test)

        y_test_prob = pipeline.predict_proba(X_test)[:, 1]

        test_accuracy = accuracy_score(y_test, y_test_pred)
        test_precision = precision_score(y_test, y_test_pred)
        test_recall = recall_score(y_test, y_test_pred)
        test_f1 = f1_score(y_test, y_test_pred)
        test_roc_auc = roc_auc_score(y_test, y_test_prob)

        # --------------------------------------------------
        # 4. SAVE ALL RESULTS
        # --------------------------------------------------

        result = {
            "Experiment": experiment_name,
            "Scaling": scale,
            "Reduction": reduction,

            # Mean training CV scores
            "Train_Accuracy": cv_results["train_accuracy"].mean(),
            "Train_Precision": cv_results["train_precision"].mean(),
            "Train_Recall": cv_results["train_recall"].mean(),
            "Train_F1": cv_results["train_f1"].mean(),
            "Train_ROC_AUC": cv_results["train_roc_auc"].mean(),

            # Mean validation CV scores
            "Validation_Accuracy": cv_results["test_accuracy"].mean(),
            "Validation_Precision": cv_results["test_precision"].mean(),
            "Validation_Recall": cv_results["test_recall"].mean(),
            "Validation_F1": cv_results["test_f1"].mean(),
            "Validation_ROC_AUC": cv_results["test_roc_auc"].mean(),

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


# --------------------------------------------------
# FINAL RESULTS TABLE
# --------------------------------------------------

results_df = pd.DataFrame(results)

print("\n========== RANDOM FOREST P1-P10 RESULTS ==========")
print(results_df.to_string(index=False))

results_df.to_csv(
    "Results/random_forest_P1_P10_results.csv",
    index=False
)

print("\nResults saved successfully.")