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
    build_classification_pipeline
)

from preproccesing_mixed_RF import (
    build_P11,
    build_P12,
    build_P13,
    build_P14,
    build_P15,
    build_P16
)


(
    X_train,
    X_test,
    y_train,
    y_test,
    numerical_columns,
    categorical_columns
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


COMBINED_EXPERIMENTS = {
    "P11": build_P11,
    "P12": build_P12,
    "P13": build_P13,
    "P14": build_P14,
    "P15": build_P15,
    "P16": build_P16
}


REDUCTIONS = [
    "none",
    "pca",
    "lda"
]


results = []


for experiment_name, build_function in COMBINED_EXPERIMENTS.items():

    print("\n" + "=" * 60)
    print("Preprocessing experiment:", experiment_name)
    print("=" * 60)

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
        print("Reduction:", reduction)
        print("-" * 60)

        reduction_params = None

        if reduction == "pca":
            reduction_params = {"n_components": 0.95}

        elif reduction == "lda":
            reduction_params = {"n_components": 1}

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

print("\n========== RF MIXED PREPROCESSING P11-P16 RESULTS ==========")
print(results_df.to_string(index=False))

results_df.to_csv(
    "Results/RF_Mixed_Preprocessing_Results(p11 - p16).csv",
    index=False
)

print("\nResults saved successfully.")