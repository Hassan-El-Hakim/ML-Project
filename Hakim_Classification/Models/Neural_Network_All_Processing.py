import os
import sys
import gc
import copy
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

# Resolve Hakim_Classification/ regardless of PyCharm working directory
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PARENT_DIR = os.path.dirname(CURRENT_DIR)
if PARENT_DIR not in sys.path:
    sys.path.insert(0, PARENT_DIR)

from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.model_selection import StratifiedKFold, train_test_split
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
    build_reducer
)

from preproccesing_mixed import (
    build_P11,
    build_P12,
    build_P13,
    build_P14,
    build_P15,
    build_P16
)

from Features_Preprocessors import (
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

# Enable Ampere TF32 Tensor Cores on RTX 30-series GPUs
if torch.cuda.is_available():
    torch.set_float32_matmul_precision("high")


# --------------------------------------------------
# 0. FAST IN-VRAM PYTORCH MLP (NO DATALOADER OVERHEAD)
# --------------------------------------------------

class TorchMLPClassifier(ClassifierMixin, BaseEstimator):
    _estimator_type = "classifier"

    def __init__(
        self,
        hidden_layer_sizes=(128, 64),
        lr=2.5e-3,
        weight_decay=1e-4,
        batch_size=2048,
        max_iter=100,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=8,
        random_state=233
    ):
        self.hidden_layer_sizes = hidden_layer_sizes
        self.lr = lr
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.max_iter = max_iter
        self.early_stopping = early_stopping
        self.validation_fraction = validation_fraction
        self.n_iter_no_change = n_iter_no_change
        self.random_state = random_state

    @staticmethod
    def _to_dense_array(X, dtype=np.float32):
        if hasattr(X, "toarray"):
            X = X.toarray()
        return np.asarray(X, dtype=dtype)

    def _build_network(self, input_dim):
        layers = []
        in_dim = input_dim
        for hidden_dim in self.hidden_layer_sizes:
            layers.append(nn.Linear(in_dim, hidden_dim))
            layers.append(nn.ReLU())
            in_dim = hidden_dim
        layers.append(nn.Linear(in_dim, 1))
        return nn.Sequential(*layers)

    def fit(self, X, y):
        torch.manual_seed(self.random_state)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.random_state)

        self.classes_ = np.array([0, 1])
        self.device_ = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Cast to float32 when moving to GPU VRAM
        X_arr = self._to_dense_array(X, dtype=np.float32)
        y_arr = np.asarray(y, dtype=np.float32)

        if self.early_stopping:
            X_tr, X_val, y_tr, y_val = train_test_split(
                X_arr,
                y_arr,
                test_size=self.validation_fraction,
                stratify=y_arr,
                random_state=self.random_state
            )
            X_val_t = torch.from_numpy(X_val).to(self.device_)
            y_val_t = torch.from_numpy(y_val).unsqueeze(1).to(self.device_)
        else:
            X_tr, y_tr = X_arr, y_arr

        X_tr_t = torch.from_numpy(X_tr).to(self.device_)
        y_tr_t = torch.from_numpy(y_tr).unsqueeze(1).to(self.device_)
        n_samples = X_tr_t.shape[0]

        self.model_ = self._build_network(X_arr.shape[1]).to(self.device_)
        optimizer = torch.optim.Adam(
            self.model_.parameters(),
            lr=self.lr,
            weight_decay=self.weight_decay
        )
        criterion = nn.BCEWithLogitsLoss()

        best_val_loss = float("inf")
        best_weights = None
        epochs_without_improvement = 0

        for _ in range(self.max_iter):
            self.model_.train()
            perm = torch.randperm(n_samples, device=self.device_)

            for start in range(0, n_samples, self.batch_size):
                idx = perm[start : start + self.batch_size]
                optimizer.zero_grad(set_to_none=True)
                logits = self.model_(X_tr_t[idx])
                loss = criterion(logits, y_tr_t[idx])
                loss.backward()
                optimizer.step()

            if self.early_stopping:
                self.model_.eval()
                with torch.no_grad():
                    val_loss = criterion(self.model_(X_val_t), y_val_t).item()

                if val_loss < best_val_loss - 1e-4:
                    best_val_loss = val_loss
                    best_weights = copy.deepcopy(self.model_.state_dict())
                    epochs_without_improvement = 0
                else:
                    epochs_without_improvement += 1
                    if epochs_without_improvement >= self.n_iter_no_change:
                        break

        if best_weights is not None:
            self.model_.load_state_dict(best_weights)

        del X_tr_t, y_tr_t, perm
        if self.early_stopping:
            del X_val_t, y_val_t

        return self

    def predict_proba(self, X):
        self.model_.eval()
        X_t = torch.from_numpy(self._to_dense_array(X, dtype=np.float32)).to(self.device_)
        with torch.no_grad():
            probs_pos = torch.sigmoid(self.model_(X_t)).squeeze(1).cpu().numpy()
        del X_t
        return np.column_stack([1.0 - probs_pos, probs_pos])

    def predict(self, X):
        probs_pos = self.predict_proba(X)[:, 1]
        return self.classes_[(probs_pos >= 0.5).astype(int)]


def apply_reduction_safe(X_tr_64, y_tr, X_eval_64, reduction, reduction_params):
    """Run CPU dimensionality reduction in float64 (avoiding float32 LAPACK SVD errors),
    then return float32 arrays for GPU training."""
    if reduction == "passthrough" or reduction == "none":
        return X_tr_64.astype(np.float32), X_eval_64.astype(np.float32)

    reducer = build_reducer(method=reduction, params=reduction_params)
    try:
        X_tr_r = reducer.fit_transform(X_tr_64, y_tr)
        X_eval_r = reducer.transform(X_eval_64)
    except np.linalg.LinAlgError:
        if reduction == "lda":
            fallback_lda = LinearDiscriminantAnalysis(
                n_components=1,
                solver="lsqr",
                shrinkage="auto"
            )
            X_tr_r = fallback_lda.fit_transform(X_tr_64, y_tr)
            X_eval_r = fallback_lda.transform(X_eval_64)
        else:
            raise

    return np.asarray(X_tr_r, dtype=np.float32), np.asarray(X_eval_r, dtype=np.float32)


def compute_metrics(y_true, y_pred, y_prob):
    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred),
        "Recall": recall_score(y_true, y_pred),
        "F1": f1_score(y_true, y_pred),
        "ROC_AUC": roc_auc_score(y_true, y_prob),
    }


# --------------------------------------------------
# 1. LOAD AND PREPARE DATA
# --------------------------------------------------

device_name = (
    torch.cuda.get_device_name(0)
    if torch.cuda.is_available()
    else "CPU (CUDA unavailable)"
)
print(f"\n[PyTorch Execution Device]: {device_name}\n")

(
    X_train,
    X_test,
    y_train,
    y_test,
    numerical_columns,
    categorical_columns
) = load_and_prepare_data(path=os.path.join(PARENT_DIR, "H2.csv"))

y_train_np = y_train.to_numpy()
y_test_np = y_test.to_numpy()


# --------------------------------------------------
# 2. MODEL & VALIDATION CONFIGURATION
# --------------------------------------------------

NN = TorchMLPClassifier(
    hidden_layer_sizes=(128, 64),  # input -> 128 -> 64 -> 1 binary logit
    lr=2.5e-3,                     # scaled for batch_size=2048
    weight_decay=1e-4,
    batch_size=2048,               # 8x fewer CUDA kernel launches per epoch
    max_iter=100,
    early_stopping=True,
    validation_fraction=0.1,
    n_iter_no_change=8,
    random_state=233
)

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42                # matches LR/RF scripts and existing 63-row CSV
)
cv_splits = list(cv.split(X_train, y_train_np))


# --------------------------------------------------
# 3. UNIFIED PREPROCESSING REGISTRY (32 ACTIVE PIPELINES)
# --------------------------------------------------

ALL_PREPROCESSORS = [
    # Single Preprocessing (P1 - P10)
    ("Single", "P1", build_P1),
    ("Single", "P2", build_P2),
    ("Single", "P3", build_P3),
    ("Single", "P4", build_P4),  # Disabled: KNNImputer allocates ~19.2 GB RAM per fold (OOM)
    ("Single", "P5", build_P5),
    ("Single", "P6", build_P6),
    ("Single", "P7", build_P7),
    ("Single", "P8", build_P8),
    ("Single", "P9", build_P9),
    ("Single", "P10", build_P10),

    # Mixed Preprocessing (P11 - P16)
    ("Mixed", "P11", build_P11),
    ("Mixed", "P12", build_P12),
    ("Mixed", "P13", build_P13),
    ("Mixed", "P14", build_P14),
    ("Mixed", "P15", build_P15),
    ("Mixed", "P16", build_P16),

    # Extended Pipelines from Features_Preprocessors (P17 - P20)
    ("Mixed", "P17", build_P17),
    ("Mixed", "P18", build_P18),
    ("Mixed", "P19", build_P19),
    ("Mixed", "P20", build_P20),

    # Feature Engineering Ablations (CX1 - CX13)
    ("Features", "CX1", build_CX1),
    ("Features", "CX2", build_CX2),
    ("Features", "CX3", build_CX3),
    ("Features", "CX4", build_CX4),
    ("Features", "CX5", build_CX5),
    ("Features", "CX6", build_CX6),
    ("Features", "CX7", build_CX7),
    ("Features", "CX8", build_CX8),
    ("Features", "CX9", build_CX9),
    ("Features", "CX10", build_CX10),
    ("Features", "CX11", build_CX11),
    ("Features", "CX12", build_CX12),
    ("Features", "CX13", build_CX13),
]

GROUPS_TO_RUN = ["Single", "Mixed", "Features"]
REDUCTIONS = ["none", "pca", "lda"]
RESUME_FROM_CSV = True

output_path = os.path.join(PARENT_DIR, "neural_network_all_preprocessing_results.csv")
results = []
completed_experiments = set()

if RESUME_FROM_CSV and os.path.exists(output_path):
    existing_df = pd.read_csv(output_path)
    results = existing_df.to_dict(orient="records")
    completed_experiments = set(existing_df["Experiment"].astype(str))
    print(f"Resuming from existing CSV ({len(completed_experiments)} completed runs found).")


# --------------------------------------------------
# 4. RUN ALL PREPROCESSING & REDUCTION COMBINATIONS
# --------------------------------------------------

active_experiments = [
    item for item in ALL_PREPROCESSORS if item[0] in GROUPS_TO_RUN
]
total_runs = len(active_experiments) * len(REDUCTIONS)
current_run = 0

for group_name, exp_name, build_function in active_experiments:

    pending_ids = [
        f"{exp_name}_{idx}"
        for idx in range(1, len(REDUCTIONS) + 1)
        if f"{exp_name}_{idx}" not in completed_experiments
    ]

    if not pending_ids:
        current_run += len(REDUCTIONS)
        continue

    print("\n" + "=" * 65)
    print(f"[{group_name}] Precomputing float64 folds for: {exp_name}")
    print("=" * 65)

    t_prep = time.time()
    base_preprocessor = build_function(
        numerical_columns,
        categorical_columns,
        scale_numeric=True
    )

    # Keep cached matrices in float64 so CPU PCA/LDA SVD stays numerically stable
    cached_folds = []
    for train_idx, val_idx in cv_splits:
        fold_prep = clone(base_preprocessor)
        X_tr_f = TorchMLPClassifier._to_dense_array(
            fold_prep.fit_transform(X_train.iloc[train_idx], y_train_np[train_idx]),
            dtype=np.float64
        )
        X_va_f = TorchMLPClassifier._to_dense_array(
            fold_prep.transform(X_train.iloc[val_idx]),
            dtype=np.float64
        )
        cached_folds.append((X_tr_f, y_train_np[train_idx], X_va_f, y_train_np[val_idx]))

    full_prep = clone(base_preprocessor)
    X_train_full_f = TorchMLPClassifier._to_dense_array(
        full_prep.fit_transform(X_train, y_train_np),
        dtype=np.float64
    )
    X_test_full_f = TorchMLPClassifier._to_dense_array(
        full_prep.transform(X_test),
        dtype=np.float64
    )
    print(f"Cached {exp_name} ({X_train_full_f.shape[1]} cols) in {time.time() - t_prep:.2f}s")

    for idx, reduction in enumerate(REDUCTIONS, start=1):
        current_run += 1
        experiment_id = f"{exp_name}_{idx}"

        if experiment_id in completed_experiments:
            print(f"Skipping Run {current_run}/{total_runs} ({experiment_id}) - already in CSV.")
            continue

        print("\n" + "-" * 65)
        print(f"Run {current_run}/{total_runs} | Experiment: {experiment_id} | Reduction: {reduction}")
        print("-" * 65)

        reduction_params = None
        if reduction == "pca":
            reduction_params = {"n_components": 0.95, "random_state": 42}
        elif reduction == "lda":
            reduction_params = {"n_components": 1}

        # 1. 5-Fold Cross-Validation
        start_time = time.time()
        train_fold_metrics = []
        val_fold_metrics = []

        for X_tr_f, y_tr_f, X_va_f, y_va_f in cached_folds:
            X_tr_r, X_va_r = apply_reduction_safe(
                X_tr_f, y_tr_f, X_va_f, reduction, reduction_params
            )

            clf = clone(NN)
            clf.fit(X_tr_r, y_tr_f)

            tr_prob = clf.predict_proba(X_tr_r)[:, 1]
            tr_pred = (tr_prob >= 0.5).astype(int)
            train_fold_metrics.append(compute_metrics(y_tr_f, tr_pred, tr_prob))

            va_prob = clf.predict_proba(X_va_r)[:, 1]
            va_pred = (va_prob >= 0.5).astype(int)
            val_fold_metrics.append(compute_metrics(y_va_f, va_pred, va_prob))

        cv_elapsed_time = time.time() - start_time

        # 2. Fit on Full Training Set
        start_time = time.time()
        X_tr_full_r, X_te_full_r = apply_reduction_safe(
            X_train_full_f, y_train_np, X_test_full_f, reduction, reduction_params
        )

        final_clf = clone(NN)
        final_clf.fit(X_tr_full_r, y_train_np)
        fit_elapsed_time = time.time() - start_time

        # 3. Evaluate on Holdout Test Set
        y_test_prob = final_clf.predict_proba(X_te_full_r)[:, 1]
        y_test_pred = (y_test_prob >= 0.5).astype(int)
        test_metrics = compute_metrics(y_test_np, y_test_pred, y_test_prob)

        train_df = pd.DataFrame(train_fold_metrics).mean()
        val_df = pd.DataFrame(val_fold_metrics).mean()

        result = {
            "Group": group_name,
            "Preprocessor": exp_name,
            "Experiment": experiment_id,
            "Scaling": True,
            "Reduction": reduction,

            "Train_Accuracy": train_df["Accuracy"],
            "Train_Precision": train_df["Precision"],
            "Train_Recall": train_df["Recall"],
            "Train_F1": train_df["F1"],
            "Train_ROC_AUC": train_df["ROC_AUC"],

            "Validation_Accuracy": val_df["Accuracy"],
            "Validation_Precision": val_df["Precision"],
            "Validation_Recall": val_df["Recall"],
            "Validation_F1": val_df["F1"],
            "Validation_ROC_AUC": val_df["ROC_AUC"],

            "Test_Accuracy": test_metrics["Accuracy"],
            "Test_Precision": test_metrics["Precision"],
            "Test_Recall": test_metrics["Recall"],
            "Test_F1": test_metrics["F1"],
            "Test_ROC_AUC": test_metrics["ROC_AUC"],

            "CV_Time": cv_elapsed_time,
            "Final_Fit_Time": fit_elapsed_time
        }

        results.append(result)
        completed_experiments.add(experiment_id)

        print(
            f"Val ROC-AUC: {result['Validation_ROC_AUC']:.4f} | "
            f"Val F1: {result['Validation_F1']:.4f} | "
            f"Test ROC-AUC: {result['Test_ROC_AUC']:.4f} | "
            f"Test F1: {result['Test_F1']:.4f} | "
            f"CV Time: {cv_elapsed_time:.1f}s"
        )

        pd.DataFrame(results).to_csv(output_path, index=False)

    del cached_folds, X_train_full_f, X_test_full_f
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()


# --------------------------------------------------
# 5. FINAL SUMMARY TABLE (SORTED BY VALIDATION ROC-AUC)
# --------------------------------------------------

results_df = pd.DataFrame(results).sort_values(
    by="Validation_ROC_AUC",
    ascending=False
)

print("\n========== TOP 10 NEURAL NETWORK CONFIGURATIONS ==========")
print(results_df.head(10).to_string(index=False))
print(f"\nAll {len(results_df)} experiment results saved to: {output_path}")
