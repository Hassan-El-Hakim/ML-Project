import os
import time
import joblib
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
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
# 3. CONFIGURE RANDOM FOREST
# --------------------------------------------------

RF = RandomForestClassifier(
    n_estimators=100,
    max_depth=20,
    min_samples_split=10,
    min_samples_leaf=5,
    random_state=42,
    n_jobs=1
)


# --------------------------------------------------
# 4. BUILD COMPLETE CLASSIFICATION PIPELINE
# --------------------------------------------------

final_model = build_classification_pipeline(
    preprocessor,
    RF,
    reduction="pca",
    reduction_params={"n_components": 0.95}
)


# --------------------------------------------------
# 5. TRAIN FINAL MODEL
# --------------------------------------------------

print("\n========== TRAINING FINAL MODEL ==========")

training_start = time.time()

final_model.fit(
    X_train,
    y_train
)

training_time = time.time() - training_start

print("Training completed successfully.")
print("Training time:", round(training_time, 2), "seconds")


# --------------------------------------------------
# 6. TRAINING SET EVALUATION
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
# 7. FINAL TEST SET EVALUATION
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
# 8. DETAILED TEST EVALUATION
# --------------------------------------------------

print("\n========== CLASSIFICATION REPORT ==========")

print(classification_report(y_test, y_test_pred))


print("\n========== CONFUSION MATRIX ==========")

conf_matrix = confusion_matrix(y_test, y_test_pred)

print(conf_matrix)


# --------------------------------------------------
# 9. SAVE FINAL TRAINED MODEL
# --------------------------------------------------

os.makedirs("Saved_Models", exist_ok=True)

MODEL_PATH = "Saved_Models/Random_Forest_Final.joblib"

joblib.dump(final_model, MODEL_PATH)

print("\nFinal model saved successfully:", MODEL_PATH)


# --------------------------------------------------
# 10. SAVE FINAL RESULTS
# --------------------------------------------------

final_results = pd.DataFrame([{
    "Model": "Random Forest",
    "Preprocessing": "P17",
    "Scaling": True,
    "Reduction": "PCA",
    "PCA_N_Components": 0.95,

    "N_Estimators": 100,
    "Max_Depth": 20,
    "Min_Samples_Split": 10,
    "Min_Samples_Leaf": 5,

    # TRAIN METRICS
    "Train_Accuracy": train_accuracy,
    "Train_Precision": train_precision,
    "Train_Recall": train_recall,
    "Train_F1": train_f1,
    "Train_ROC_AUC": train_roc_auc,

    # TEST METRICS
    "Test_Accuracy": test_accuracy,
    "Test_Precision": test_precision,
    "Test_Recall": test_recall,
    "Test_F1": test_f1,
    "Test_ROC_AUC": test_roc_auc,

    # CONFUSION MATRIX
    "Confusion_Matrix": str(conf_matrix.tolist()),

    # TIMING
    "Training_Time": training_time
}])


final_results.to_csv(
    "Results/Random_Forest_Final_Results.csv",
    index=False
)


print("\n========== ALL RESULTS SAVED ==========")
print("Model:", MODEL_PATH)
print("Results: Random_Forest_Final_Results.csv")
