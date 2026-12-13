import os
import sys
import copy
import time
import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import optuna

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Resolve Hakim_Classification/ regardless of PyCharm working directory
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PARENT_DIR = os.path.dirname(CURRENT_DIR)
if PARENT_DIR not in sys.path:
    sys.path.insert(0, PARENT_DIR)

from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    roc_curve,
    precision_recall_curve,
    average_precision_score,
    confusion_matrix,
    ConfusionMatrixDisplay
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
    build_CX6
)


# ==================================================
# 0. EXPERIMENT CONFIGURATION (EDIT THESE ONLY)
# ==================================================

PREPROCESSOR_NAME = "CX2"   # Any of: "P1".."P16", "CX1".."CX6"
REDUCTION_METHOD = "none"   # Any of: "none", "pca", "lda"
N_TRIALS = 50               # Number of Optuna Bayesian TPE trials


if torch.cuda.is_available():
    torch.set_float32_matmul_precision("high")


# --------------------------------------------------
# 1. PREPROCESSOR REGISTRY
# --------------------------------------------------

PREPROCESSOR_REGISTRY = {
    # Single Preprocessing (P1 - P10)
    "P1": build_P1,
    "P2": build_P2,
    "P3": build_P3,
    "P4": build_P4,
    "P5": build_P5,
    "P6": build_P6,
    "P7": build_P7,
    "P8": build_P8,
    "P9": build_P9,
    "P10": build_P10,

    # Mixed Preprocessing (P11 - P16)
    "P11": build_P11,
    "P12": build_P12,
    "P13": build_P13,
    "P14": build_P14,
    "P15": build_P15,
    "P16": build_P16,

    # Feature Engineering Ablations (CX1 - CX6)
    "CX1": build_CX1,
    "CX2": build_CX2,
    "CX3": build_CX3,
    "CX4": build_CX4,
    "CX5": build_CX5,
    "CX6": build_CX6,
}

if PREPROCESSOR_NAME not in PREPROCESSOR_REGISTRY:
    raise ValueError(
        f"Unknown PREPROCESSOR_NAME='{PREPROCESSOR_NAME}'. "
        f"Valid options: {list(PREPROCESSOR_REGISTRY.keys())}"
    )

if REDUCTION_METHOD not in {"none", "pca", "lda"}:
    raise ValueError(
        f"Unknown REDUCTION_METHOD='{REDUCTION_METHOD}'. "
        f"Valid options: ['none', 'pca', 'lda']"
    )

RUN_TAG = (
    PREPROCESSOR_NAME
    if REDUCTION_METHOD == "none"
    else f"{PREPROCESSOR_NAME}_{REDUCTION_METHOD}"
)


# --------------------------------------------------
# 2. TUNABLE GPU PYTORCH MLP (SKLEARN & JOBLIB SAFE)
# --------------------------------------------------

class TunableTorchMLPClassifier(ClassifierMixin, BaseEstimator):
    _estimator_type = "classifier"

    def __init__(
        self,
        hidden_layer_sizes=(128, 64),
        activation="relu",
        dropout=0.0,
        use_batchnorm=False,
        lr=2.5e-3,
        weight_decay=1e-4,
        batch_size=2048,
        max_iter=120,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=10,
        random_state=233
    ):
        self.hidden_layer_sizes = hidden_layer_sizes
        self.activation = activation
        self.dropout = dropout
        self.use_batchnorm = use_batchnorm
        self.lr = lr
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.max_iter = max_iter
        self.early_stopping = early_stopping
        self.validation_fraction = validation_fraction
        self.n_iter_no_change = n_iter_no_change
        self.random_state = random_state

    @staticmethod
    def _to_float32(X):
        if hasattr(X, "toarray"):
            X = X.toarray()
        return np.asarray(X, dtype=np.float32)

    def _get_activation(self):
        act = self.activation.lower()
        if act == "relu":
            return nn.ReLU()
        if act == "gelu":
            return nn.GELU()
        if act == "silu":
            return nn.SiLU()
        if act == "tanh":
            return nn.Tanh()
        raise ValueError(f"Unsupported activation: {self.activation}")

    def _build_network(self, input_dim):
        layers = []
        in_dim = input_dim
        for hidden_dim in self.hidden_layer_sizes:
            layers.append(nn.Linear(in_dim, hidden_dim))
            if self.use_batchnorm:
                layers.append(nn.BatchNorm1d(hidden_dim))
            layers.append(self._get_activation())
            if self.dropout > 0.0:
                layers.append(nn.Dropout(self.dropout))
            in_dim = hidden_dim
        layers.append(nn.Linear(in_dim, 1))
        return nn.Sequential(*layers)

    def fit(self, X, y):
        torch.manual_seed(self.random_state)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.random_state)

        self.classes_ = np.array([0, 1])
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        X_arr = self._to_float32(X)
        y_arr = np.asarray(y, dtype=np.float32)

        if self.early_stopping:
            X_tr, X_val, y_tr, y_val = train_test_split(
                X_arr,
                y_arr,
                test_size=self.validation_fraction,
                stratify=y_arr,
                random_state=self.random_state
            )
            X_val_t = torch.from_numpy(X_val).to(device)
            y_val_t = torch.from_numpy(y_val).unsqueeze(1).to(device)
        else:
            X_tr, y_tr = X_arr, y_arr

        X_tr_t = torch.from_numpy(X_tr).to(device)
        y_tr_t = torch.from_numpy(y_tr).unsqueeze(1).to(device)
        n_samples = X_tr_t.shape[0]

        self.model_ = self._build_network(X_arr.shape[1]).to(device)
        optimizer = torch.optim.AdamW(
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
            perm = torch.randperm(n_samples, device=device)

            for start in range(0, n_samples, self.batch_size):
                idx = perm[start : start + self.batch_size]
                if self.use_batchnorm and idx.shape[0] < 2:
                    continue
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

    def to_cpu(self):
        """Move weights to CPU before joblib export so machines without CUDA can load it."""
        if hasattr(self, "model_"):
            self.model_ = self.model_.to("cpu")
        return self

    def predict_proba(self, X):
        self.model_.eval()
        device = next(self.model_.parameters()).device
        X_t = torch.from_numpy(self._to_float32(X)).to(device)
        with torch.no_grad():
            probs_pos = torch.sigmoid(self.model_(X_t)).squeeze(1).cpu().numpy()
        del X_t
        return np.column_stack([1.0 - probs_pos, probs_pos])

    def predict(self, X):
        probs_pos = self.predict_proba(X)[:, 1]
        return self.classes_[(probs_pos >= 0.5).astype(int)]


def get_reducer_instance(method):
    if method == "none":
        return None
    if method == "pca":
        return build_reducer(method="pca", params={"n_components": 0.95, "random_state": 42})
    if method == "lda":
        return build_reducer(method="lda", params={"n_components": 1})
    raise ValueError(f"Unsupported reduction method: {method}")


def transform_with_reduction(X_tr_64, y_tr, X_eval_64, method):
    """Fits CPU PCA/LDA in float64 (preventing float32 LAPACK SVD errors) and returns float32."""
    if method == "none":
        return (
            TunableTorchMLPClassifier._to_float32(X_tr_64),
            TunableTorchMLPClassifier._to_float32(X_eval_64),
        )

    reducer = get_reducer_instance(method)
    try:
        X_tr_r = reducer.fit_transform(X_tr_64, y_tr)
        X_eval_r = reducer.transform(X_eval_64)
    except np.linalg.LinAlgError:
        if method == "lda":
            fallback_lda = LinearDiscriminantAnalysis(
                n_components=1,
                solver="lsqr",
                shrinkage="auto"
            )
            X_tr_r = fallback_lda.fit_transform(X_tr_64, y_tr)
            X_eval_r = fallback_lda.transform(X_eval_64)
        else:
            raise

    return (
        TunableTorchMLPClassifier._to_float32(X_tr_r),
        TunableTorchMLPClassifier._to_float32(X_eval_r),
    )


def compute_metrics(y_true, y_prob, threshold=0.5):
    y_pred = (y_prob >= threshold).astype(int)
    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred),
        "Recall": recall_score(y_true, y_pred),
        "F1": f1_score(y_true, y_pred),
        "ROC_AUC": roc_auc_score(y_true, y_prob),
    }


def evaluate_cv_and_holdout(clf_template, cached_folds, X_tr_full, y_tr_full, X_te_full, y_te_full):
    train_metrics_list, val_metrics_list = [], []
    oof_probs = np.zeros(len(y_tr_full), dtype=np.float32)

    t0 = time.time()
    for val_idx, X_tr_f, y_tr_f, X_va_f, y_va_f in cached_folds:
        clf = clone(clf_template)
        clf.fit(X_tr_f, y_tr_f)

        tr_prob = clf.predict_proba(X_tr_f)[:, 1]
        train_metrics_list.append(compute_metrics(y_tr_f, tr_prob, threshold=0.5))

        va_prob = clf.predict_proba(X_va_f)[:, 1]
        oof_probs[val_idx] = va_prob
        val_metrics_list.append(compute_metrics(y_va_f, va_prob, threshold=0.5))
    cv_time = time.time() - t0

    t0 = time.time()
    final_clf = clone(clf_template)
    final_clf.fit(X_tr_full, y_tr_full)
    fit_time = time.time() - t0

    test_probs = final_clf.predict_proba(X_te_full)[:, 1]
    return (
        pd.DataFrame(train_metrics_list).mean().to_dict(),
        pd.DataFrame(val_metrics_list).mean().to_dict(),
        oof_probs,
        test_probs,
        cv_time,
        fit_time
    )


# --------------------------------------------------
# 3. LOAD DATA & PRECOMPUTE SELECTED PREPROCESSOR FOLDS
# --------------------------------------------------

device_name = (
    torch.cuda.get_device_name(0)
    if torch.cuda.is_available()
    else "CPU (CUDA unavailable)"
)
print(f"\n[PyTorch Execution Device]: {device_name}")
print(f"[Target Pipeline]: Preprocessor = {PREPROCESSOR_NAME} | Reduction = {REDUCTION_METHOD}\n")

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

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
build_fn = PREPROCESSOR_REGISTRY[PREPROCESSOR_NAME]
base_preprocessor = build_fn(numerical_columns, categorical_columns, scale_numeric=True)

print(f"Precomputing {RUN_TAG} float32 folds...")
t_prep = time.time()
cached_folds = []
for train_idx, val_idx in cv.split(X_train, y_train_np):
    prep = clone(base_preprocessor)
    X_tr_64 = np.asarray(
        prep.fit_transform(X_train.iloc[train_idx], y_train_np[train_idx]),
        dtype=np.float64
    )
    X_va_64 = np.asarray(
        prep.transform(X_train.iloc[val_idx]),
        dtype=np.float64
    )
    X_tr_f, X_va_f = transform_with_reduction(
        X_tr_64, y_train_np[train_idx], X_va_64, REDUCTION_METHOD
    )
    cached_folds.append((val_idx, X_tr_f, y_train_np[train_idx], X_va_f, y_train_np[val_idx]))

full_prep = clone(base_preprocessor)
X_tr_full_64 = np.asarray(full_prep.fit_transform(X_train, y_train_np), dtype=np.float64)
X_te_full_64 = np.asarray(full_prep.transform(X_test), dtype=np.float64)
X_train_full_f, X_test_full_f = transform_with_reduction(
    X_tr_full_64, y_train_np, X_te_full_64, REDUCTION_METHOD
)
print(f"Cached {RUN_TAG} ({X_train_full_f.shape[1]} features) in {time.time() - t_prep:.2f}s\n")


# --------------------------------------------------
# 4. EVALUATE UNTUNED BASELINE
# --------------------------------------------------

print(f"Evaluating Untuned Baseline ({RUN_TAG})...")
baseline_nn = TunableTorchMLPClassifier(
    hidden_layer_sizes=(128, 64),
    activation="relu",
    dropout=0.0,
    use_batchnorm=False,
    lr=2.5e-3,
    weight_decay=1e-4,
    batch_size=2048,
    max_iter=100,
    early_stopping=True,
    validation_fraction=0.1,
    n_iter_no_change=8,
    random_state=233
)

base_tr, base_val, _, base_test_probs, base_cv_t, base_fit_t = evaluate_cv_and_holdout(
    baseline_nn, cached_folds, X_train_full_f, y_train_np, X_test_full_f, y_test_np
)
base_te = compute_metrics(y_test_np, base_test_probs, threshold=0.5)
print(
    f"Baseline {RUN_TAG} | Val ROC-AUC: {base_val['ROC_AUC']:.4f} | "
    f"Val F1: {base_val['F1']:.4f} | Test ROC-AUC: {base_te['ROC_AUC']:.4f} | "
    f"Test F1: {base_te['F1']:.4f}\n"
)


# --------------------------------------------------
# 5. OPTUNA BAYESIAN HYPERPARAMETER OPTIMIZATION
# --------------------------------------------------

optuna.logging.set_verbosity(optuna.logging.WARNING)


def objective(trial):
    n_layers = trial.suggest_int("n_layers", 1, 3)
    h1 = trial.suggest_categorical("h1", [64, 128, 256])
    layers = [h1]
    if n_layers >= 2:
        h2 = trial.suggest_categorical("h2", [32, 64, 128])
        layers.append(h2)
    if n_layers == 3:
        h3 = trial.suggest_categorical("h3", [16, 32, 64])
        layers.append(h3)

    activation = trial.suggest_categorical("activation", ["relu", "gelu", "silu"])
    dropout = trial.suggest_float("dropout", 0.0, 0.35, step=0.05)
    use_batchnorm = trial.suggest_categorical("use_batchnorm", [False, True])
    lr = trial.suggest_float("lr", 3e-4, 8e-3, log=True)
    weight_decay = trial.suggest_float("weight_decay", 1e-6, 1e-2, log=True)
    batch_size = trial.suggest_categorical("batch_size", [512, 1024, 2048])

    clf_template = TunableTorchMLPClassifier(
        hidden_layer_sizes=tuple(layers),
        activation=activation,
        dropout=dropout,
        use_batchnorm=use_batchnorm,
        lr=lr,
        weight_decay=weight_decay,
        batch_size=batch_size,
        max_iter=120,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=10,
        random_state=233
    )

    fold_aucs = []
    for fold_idx, (_, X_tr_f, y_tr_f, X_va_f, y_va_f) in enumerate(cached_folds):
        clf = clone(clf_template)
        clf.fit(X_tr_f, y_tr_f)
        va_prob = clf.predict_proba(X_va_f)[:, 1]
        fold_auc = roc_auc_score(y_va_f, va_prob)
        fold_aucs.append(fold_auc)

        trial.report(float(np.mean(fold_aucs)), step=fold_idx)
        if trial.should_prune():
            raise optuna.TrialPruned()

    return float(np.mean(fold_aucs))


def progress_callback(study, trial):
    if trial.state == optuna.trial.TrialState.COMPLETE:
        print(
            f"Trial {trial.number + 1:02d}/{N_TRIALS} | "
            f"Val ROC-AUC: {trial.value:.4f} | "
            f"Best So Far: {study.best_value:.4f} | "
            f"Params: {trial.params}"
        )
    elif trial.state == optuna.trial.TrialState.PRUNED:
        print(f"Trial {trial.number + 1:02d}/{N_TRIALS} | PRUNED early (below median)")


print(f"Starting Optuna TPE Study on {RUN_TAG} ({N_TRIALS} trials with MedianPruner)...")
t_study = time.time()
study = optuna.create_study(
    direction="maximize",
    sampler=optuna.samplers.TPESampler(seed=42),
    pruner=optuna.pruners.MedianPruner(n_startup_trials=8, n_warmup_steps=1)
)
study.optimize(objective, n_trials=N_TRIALS, callbacks=[progress_callback])
print(f"\nOptuna study completed in {time.time() - t_study:.1f}s")

tag_lower = RUN_TAG.lower()
trials_csv_path = os.path.join(PARENT_DIR, f"optuna_nn_{tag_lower}_trials.csv")
study.trials_dataframe().to_csv(trials_csv_path, index=False)

importances = optuna.importance.get_param_importances(study)
print("\n========== OPTUNA HYPERPARAMETER IMPORTANCE ==========")
for param_name, imp_val in importances.items():
    print(f"  {param_name:16s}: {imp_val * 100:5.1f}%")


# --------------------------------------------------
# 6. BUILD & EVALUATE BEST TUNED MODEL + THRESHOLD TUNING
# --------------------------------------------------

bp = study.best_params
best_layers = [bp["h1"]]
if bp["n_layers"] >= 2:
    best_layers.append(bp["h2"])
if bp["n_layers"] == 3:
    best_layers.append(bp["h3"])

tuned_nn = TunableTorchMLPClassifier(
    hidden_layer_sizes=tuple(best_layers),
    activation=bp["activation"],
    dropout=bp["dropout"],
    use_batchnorm=bp["use_batchnorm"],
    lr=bp["lr"],
    weight_decay=bp["weight_decay"],
    batch_size=bp["batch_size"],
    max_iter=120,
    early_stopping=True,
    validation_fraction=0.1,
    n_iter_no_change=10,
    random_state=233
)

tuned_tr, tuned_val, tuned_oof_probs, tuned_test_probs, tuned_cv_t, tuned_fit_t = evaluate_cv_and_holdout(
    tuned_nn, cached_folds, X_train_full_f, y_train_np, X_test_full_f, y_test_np
)
tuned_te_default = compute_metrics(y_test_np, tuned_test_probs, threshold=0.5)

# Tune classification threshold on Out-Of-Fold Validation predictions (zero test leakage)
thresholds = np.arange(0.30, 0.71, 0.01)
oof_f1_scores = [f1_score(y_train_np, (tuned_oof_probs >= t).astype(int)) for t in thresholds]
best_threshold = float(thresholds[int(np.argmax(oof_f1_scores))])
tuned_te_opt_thresh = compute_metrics(y_test_np, tuned_test_probs, threshold=best_threshold)

comparison_rows = [
    {
        "Stage": f"Untuned Baseline ({RUN_TAG})",
        "Preprocessor": PREPROCESSOR_NAME,
        "Reduction": REDUCTION_METHOD,
        "Architecture": "(128, 64)",
        "Threshold": 0.50,
        "Train_ROC_AUC": base_tr["ROC_AUC"],
        "Validation_Accuracy": base_val["Accuracy"],
        "Validation_Precision": base_val["Precision"],
        "Validation_Recall": base_val["Recall"],
        "Validation_F1": base_val["F1"],
        "Validation_ROC_AUC": base_val["ROC_AUC"],
        "Test_Accuracy": base_te["Accuracy"],
        "Test_Precision": base_te["Precision"],
        "Test_Recall": base_te["Recall"],
        "Test_F1": base_te["F1"],
        "Test_ROC_AUC": base_te["ROC_AUC"],
        "CV_Time_s": base_cv_t,
        "Final_Fit_Time_s": base_fit_t
    },
    {
        "Stage": "Optuna Tuned (Default 0.50)",
        "Preprocessor": PREPROCESSOR_NAME,
        "Reduction": REDUCTION_METHOD,
        "Architecture": str(tuple(best_layers)),
        "Threshold": 0.50,
        "Train_ROC_AUC": tuned_tr["ROC_AUC"],
        "Validation_Accuracy": tuned_val["Accuracy"],
        "Validation_Precision": tuned_val["Precision"],
        "Validation_Recall": tuned_val["Recall"],
        "Validation_F1": tuned_val["F1"],
        "Validation_ROC_AUC": tuned_val["ROC_AUC"],
        "Test_Accuracy": tuned_te_default["Accuracy"],
        "Test_Precision": tuned_te_default["Precision"],
        "Test_Recall": tuned_te_default["Recall"],
        "Test_F1": tuned_te_default["F1"],
        "Test_ROC_AUC": tuned_te_default["ROC_AUC"],
        "CV_Time_s": tuned_cv_t,
        "Final_Fit_Time_s": tuned_fit_t
    },
    {
        "Stage": f"Optuna Tuned (OOF-Optimal {best_threshold:.2f})",
        "Preprocessor": PREPROCESSOR_NAME,
        "Reduction": REDUCTION_METHOD,
        "Architecture": str(tuple(best_layers)),
        "Threshold": best_threshold,
        "Train_ROC_AUC": tuned_tr["ROC_AUC"],
        "Validation_Accuracy": tuned_val["Accuracy"],
        "Validation_Precision": tuned_val["Precision"],
        "Validation_Recall": tuned_val["Recall"],
        "Validation_F1": max(oof_f1_scores),
        "Validation_ROC_AUC": tuned_val["ROC_AUC"],
        "Test_Accuracy": tuned_te_opt_thresh["Accuracy"],
        "Test_Precision": tuned_te_opt_thresh["Precision"],
        "Test_Recall": tuned_te_opt_thresh["Recall"],
        "Test_F1": tuned_te_opt_thresh["F1"],
        "Test_ROC_AUC": tuned_te_opt_thresh["ROC_AUC"],
        "CV_Time_s": tuned_cv_t,
        "Final_Fit_Time_s": tuned_fit_t
    }
]

comp_df = pd.DataFrame(comparison_rows)
comp_csv_path = os.path.join(PARENT_DIR, f"nn_{tag_lower}_baseline_vs_tuned.csv")
comp_df.to_csv(comp_csv_path, index=False)

print(f"\n========== BASELINE VS. OPTUNA TUNED ({RUN_TAG}) ==========")
print(comp_df.to_string(index=False))


# --------------------------------------------------
# 7. GENERATE EVALUATION PLOTS (ROC, PR, CONFUSION MATRIX)
# --------------------------------------------------

fig, axes = plt.subplots(1, 3, figsize=(18, 5))

fpr_base, tpr_base, _ = roc_curve(y_test_np, base_test_probs)
fpr_tuned, tpr_tuned, _ = roc_curve(y_test_np, tuned_test_probs)
axes[0].plot(fpr_base, tpr_base, linestyle="--", label=f"Baseline {RUN_TAG} (AUC = {base_te['ROC_AUC']:.4f})")
axes[0].plot(fpr_tuned, tpr_tuned, linewidth=2, label=f"Optuna Tuned (AUC = {tuned_te_default['ROC_AUC']:.4f})")
axes[0].plot([0, 1], [0, 1], "k:", alpha=0.5)
axes[0].set_title("Holdout Test ROC Curve")
axes[0].set_xlabel("False Positive Rate")
axes[0].set_ylabel("True Positive Rate")
axes[0].legend(loc="lower right")
axes[0].grid(alpha=0.3)

prec_t, rec_t, _ = precision_recall_curve(y_test_np, tuned_test_probs)
ap_tuned = average_precision_score(y_test_np, tuned_test_probs)
axes[1].plot(rec_t, prec_t, linewidth=2, color="darkorange", label=f"Optuna Tuned (AP = {ap_tuned:.4f})")
axes[1].set_title("Holdout Test Precision-Recall Curve")
axes[1].set_xlabel("Recall")
axes[1].set_ylabel("Precision")
axes[1].legend(loc="lower left")
axes[1].grid(alpha=0.3)

y_test_pred_opt = (tuned_test_probs >= best_threshold).astype(int)
cm = confusion_matrix(y_test_np, y_test_pred_opt)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Not Canceled (0)", "Canceled (1)"])
disp.plot(ax=axes[2], cmap="Blues", colorbar=False)
axes[2].set_title(f"Test Confusion Matrix (Thresh = {best_threshold:.2f})")

plt.tight_layout()
plot_path = os.path.join(PARENT_DIR, f"nn_{tag_lower}_evaluation_plots.png")
plt.savefig(plot_path, dpi=200)
plt.close(fig)


# --------------------------------------------------
# 8. FIT & EXPORT END-TO-END .JOBLIB PIPELINE (CPU-PORTABLE)
# --------------------------------------------------

pipeline_steps = [
    ("preprocessor", build_fn(numerical_columns, categorical_columns, scale_numeric=True))
]
if REDUCTION_METHOD != "none":
    pipeline_steps.append(("reducer", get_reducer_instance(REDUCTION_METHOD)))
pipeline_steps.append(("classifier", clone(tuned_nn)))

export_pipeline = Pipeline(pipeline_steps)
export_pipeline.fit(X_train, y_train_np)
export_pipeline.named_steps["classifier"].to_cpu()

joblib_path = os.path.join(CURRENT_DIR, f"best_neural_network_{RUN_TAG}.joblib")
joblib.dump(export_pipeline, joblib_path)

reloaded_pipeline = joblib.load(joblib_path)
verify_probs = reloaded_pipeline.predict_proba(X_test.iloc[:5])[:, 1]
print(f"\nExported & verified end-to-end pipeline: {joblib_path}")
print(f"Sample raw inference probabilities (first 5 test bookings): {np.round(verify_probs, 4)}")
print(f"Saved comparison table: {comp_csv_path}")
print(f"Saved Optuna trial log: {trials_csv_path}")
print(f"Saved evaluation plots: {plot_path}")