
import time
import joblib
import pandas as pd

from sklearn.linear_model import LogisticRegression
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
print("Number of numerical features:", len(numerical_columns))
print("Number of categorical features:", len(categorical_columns))


# --------------------------------------------------
# 2. MODEL CONFIGURATION
# --------------------------------------------------

LR = LogisticRegression(
    max_iter=1000,
    random_state=42
)


# --------------------------------------------------
# 3. BUILD THE FINAL PREPROCESSING PIPELINE
# --------------------------------------------------

print("\n========== BUILDING FINAL PIPELINE ==========")

preprocessor = build_P20(
    numerical_columns,
    categorical_columns,
    scale_numeric=True
)


model_pipeline = build_classification_pipeline(
    preprocessor,
    LR,
    reduction="none"
)


print("Preprocessing: P20")
print("Scaling: True")
print("Dimensionality Reduction: None")
print("Classifier: Logistic Regression")


# --------------------------------------------------
# 4. TRAIN THE FINAL MODEL
# --------------------------------------------------

print("\n========== TRAINING FINAL MODEL ==========")

start_time = time.time()

model_pipeline.fit(X_train, y_train)

training_time = time.time() - start_time

print("Training completed successfully.")
print("Training time:", round(training_time, 2), "seconds")


# --------------------------------------------------
# 5. EVALUATE THE FINAL MODEL
# --------------------------------------------------

print("\n========== FINAL MODEL EVALUATION ==========")

y_test_pred = model_pipeline.predict(X_test)

y_test_prob = model_pipeline.predict_proba(X_test)[:, 1]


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
# 6. DETAILED EVALUATION
# --------------------------------------------------

print("\n========== CLASSIFICATION REPORT ==========")

print(
    classification_report(
        y_test,
        y_test_pred
    )
)


print("\n========== CONFUSION MATRIX ==========")

print(
    confusion_matrix(
        y_test,
        y_test_pred
    )
)


# --------------------------------------------------
# 7. SAVE THE FINAL TRAINED MODEL
# --------------------------------------------------

MODEL_PATH = "Saved_Models/Logistic_Regression_Final.joblib"

joblib.dump(
    model_pipeline,
    MODEL_PATH
)

print("\n========== MODEL SAVED ==========")
print("Model saved successfully as:", MODEL_PATH)


# --------------------------------------------------
# 8. SAVE FINAL TEST RESULTS
# --------------------------------------------------

final_results = pd.DataFrame([{
    "Model": "Logistic Regression",
    "Preprocessing": "P20",
    "Scaling": True,
    "Reduction": "None",
    "Test_Accuracy": test_accuracy,
    "Test_Precision": test_precision,
    "Test_Recall": test_recall,
    "Test_F1": test_f1,
    "Test_ROC_AUC": test_roc_auc,
    "Training_Time": training_time
}])


final_results.to_csv(
    "Logistic_Regression_Final_Results.csv",
    index=False
)

print("\nFinal results saved successfully.")
