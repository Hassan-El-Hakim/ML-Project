import os
import sys
import copy
import time
import warnings
import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import optuna

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Silence Optuna's ExperimentalWarning for multivariate/grouped TPE if present
if hasattr(optuna.exceptions, "ExperimentalWarning"):
    warnings.filterwarnings("ignore", category=optuna.exceptions.ExperimentalWarning)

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


# ==================================================
# 0. EXPERIMENT CONFIGURATION (EDIT THESE ONLY)
# ==================================================

PREPROCESSOR_NAME = "CX9"     # Any of: "P1".."P20", "CX1".."CX13" (avoid "P4" if KNNImputer OOMs)
REDUCTION_METHOD = "none"     # Any of: "none", "pca", "lda"

N_TRIALS_LEAN = 90            # Phase 1: focused Lean Max-ROI study (~11-13.5 min on RTX 3060)
N_TRIALS_WIDE = 90            # Phase 2: broad open-minded Wide study (~15-19 min on RTX 3060)

RESUME_STUDY = True           # True = resume saved SQLite DBs; False = wipe & start fresh
STUDY_VERSION = "phase12_v1"  # Bump if you ever alter search space definitions

# Fixed reproducibility seeds (locked globally — never tuned or bagged)
CV_SEED = 233                  # Matches LR/RF scripts and original 63-row sweep
MODEL_SEED = 233              # Locked for baseline, all trials, winners, and .joblib export
OPTUNA_SEED = 233              # Identical sampler seed for both Lean and Wide studies


if torch.cuda.is_available():
    torch.set_float32_matmul_precision("high")


# --------------------------------------------------
# 1. PREPROCESSOR REGISTRY (ALL 33 PIPELINES)
# --------------------------------------------------

PREPROCESSOR_REGISTRY = {
    # Single Preprocessing (P1 - P10)
    "P1": build_P1,
    "P2": build_P2,
    "P3": build_P3,
    "P4": build_P4,  # Caution: KNNImputer allocates ~19.2 GB RAM per fold if unchanged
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

    # Extended Pipelines from Features_Preprocessors (P17 - P20)
    "P17": build_P17,
    "P18": build_P18,
    "P19": build_P19,
    "P20": build_P20,

    # Feature Engineering Ablations (CX1 - CX13)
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
# 2. PYTORCH MODULE & SKLEARN/JOBLIB WRAPPER
# --------------------------------------------------

class TabularMLPModule(nn.Module):
    """Feedforward MLP with optional Wide & Deep linear skip bypass (pickle/joblib safe)."""

    def __init__(
        self,
        input_dim,
        hidden_layer_sizes=(128, 64),
        activation="relu",
        input_dropout=0.0,
        dropout=0.0,
        norm_type="none",
        wide_skip=False,
    ):
        super().__init__()
        if norm_type not in {"none", "batchnorm", "layernorm"}:
            raise ValueError(f"Unsupported norm_type: {norm_type}")

        layers = []
        if input_dropout > 0.0:
            layers.append(nn.Dropout(input_dropout))

        in_dim = input_dim
        for hidden_dim in hidden_layer_sizes:
            layers.append(nn.Linear(in_dim, hidden_dim))
            if norm_type == "batchnorm":
                layers.append(nn.BatchNorm1d(hidden_dim))
            elif norm_type == "layernorm":
                layers.append(nn.LayerNorm(hidden_dim))
            layers.append(self._make_activation(activation))
            if dropout > 0.0:
                layers.append(nn.Dropout(dropout))
            in_dim = hidden_dim

        layers.append(nn.Linear(in_dim, 1))
        self.deep = nn.Sequential(*layers)
        # Wide bypass sees raw inputs cleanly (unaffected by input_dropout)
        self.wide = nn.Linear(input_dim, 1) if wide_skip else None

    @staticmethod
    def _make_activation(name):
        act = name.lower()
        if act == "relu":
            return nn.ReLU()
        if act == "gelu":
            return nn.GELU()
        if act == "silu":
            return nn.SiLU()
        if act == "leaky_relu":
            return nn.LeakyReLU(negative_slope=0.1)
        if act == "tanh":
            return nn.Tanh()
        raise ValueError(f"Unsupported activation: {name}")

    def forward(self, x):
        out = self.deep(x)
        if self.wide is not None:
            out = out + self.wide(x)
        return out


class TunableTorchMLPClassifier(ClassifierMixin, BaseEstimator):
    _estimator_type = "classifier"

    def __init__(
        self,
        hidden_layer_sizes=(128, 64),
        activation="relu",
        input_dropout=0.0,
        dropout=0.0,
        norm_type="none",
        wide_skip=False,
        lr=2.5e-3,
        weight_decay=1e-4,
        batch_size=2048,
        lr_scheduler="none",
        label_smoothing=0.0,
        grad_clip=1.0,
        max_iter=180,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=14,
        threshold=0.5,
        random_state=MODEL_SEED
    ):
        self.hidden_layer_sizes = hidden_layer_sizes
        self.activation = activation
        self.input_dropout = input_dropout
        self.dropout = dropout
        self.norm_type = norm_type
        self.wide_skip = wide_skip
        self.lr = lr
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.lr_scheduler = lr_scheduler
        self.label_smoothing = label_smoothing
        self.grad_clip = grad_clip
        self.max_iter = max_iter
        self.early_stopping = early_stopping
        self.validation_fraction = validation_fraction
        self.n_iter_no_change = n_iter_no_change
        self.threshold = threshold
        self.random_state = random_state

    @staticmethod
    def _to_float32(X):
        if hasattr(X, "toarray"):
            X = X.toarray()
        return np.asarray(X, dtype=np.float32)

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

        self.model_ = TabularMLPModule(
            input_dim=X_arr.shape[1],
            hidden_layer_sizes=self.hidden_layer_sizes,
            activation=self.activation,
            input_dropout=self.input_dropout,
            dropout=self.dropout,
            norm_type=self.norm_type,
            wide_skip=self.wide_skip,
        ).to(device)

        optimizer = torch.optim.AdamW(
            self.model_.parameters(),
            lr=self.lr,
            weight_decay=self.weight_decay
        )

        scheduler = None
        if self.lr_scheduler == "cosine":
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer,
                T_max=max(1, self.max_iter),
                eta_min=self.lr * 0.01
            )
        elif self.lr_scheduler == "plateau" and self.early_stopping:
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer,
                mode="min",
                factor=0.5,
                patience=4,
                min_lr=self.lr * 0.01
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
                if self.norm_type == "batchnorm" and idx.shape[0] < 2:
                    continue

                optimizer.zero_grad(set_to_none=True)
                logits = self.model_(X_tr_t[idx])

                targets = y_tr_t[idx]
                if self.label_smoothing > 0.0:
                    targets = targets * (1.0 - self.label_smoothing) + 0.5 * self.label_smoothing

                loss = criterion(logits, targets)
                loss.backward()

                if self.grad_clip is not None and self.grad_clip > 0.0:
                    nn.utils.clip_grad_norm_(self.model_.parameters(), self.grad_clip)

                optimizer.step()

            if self.early_stopping:
                self.model_.eval()
                with torch.no_grad():
                    # Always monitor unsmoothed validation BCE for true log-loss early stopping
                    val_loss = criterion(self.model_(X_val_t), y_val_t).item()

                if not np.isfinite(val_loss):
                    break

                if self.lr_scheduler == "plateau" and scheduler is not None:
                    scheduler.step(val_loss)
                elif self.lr_scheduler == "cosine" and scheduler is not None:
                    scheduler.step()

                if val_loss < best_val_loss - 5e-5:
                    best_val_loss = val_loss
                    best_weights = copy.deepcopy(self.model_.state_dict())
                    epochs_without_improvement = 0
                else:
                    epochs_without_improvement += 1
                    if epochs_without_improvement >= self.n_iter_no_change:
                        break
            elif self.lr_scheduler == "cosine" and scheduler is not None:
                scheduler.step()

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
        return self.classes_[(probs_pos >= self.threshold).astype(int)]


# --------------------------------------------------
# 3. HELPER FUNCTIONS
# --------------------------------------------------

def get_reducer_instance(method):
    if method == "none":
        return None
    if method == "pca":
        return build_reducer(method="pca", params={"n_components": 0.95, "random_state": CV_SEED})
    if method == "lda":
        return build_reducer(method="lda", params={"n_components": 1})
    raise ValueError(f"Unsupported reduction method: {method}")


def _to_float64_dense(X):
    if hasattr(X, "toarray"):
        X = X.toarray()
    return np.asarray(X, dtype=np.float64)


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


def params_to_config(params, mode):
    """Convert Optuna trial params into a unified TunableTorchMLPClassifier kwarg dict."""
    layers = [int(params["h1"])]
    if params["n_layers"] >= 2:
        layers.append(int(params["h2"]))
    if params["n_layers"] >= 3:
        layers.append(int(params["h3"]))
    if params["n_layers"] == 4:
        layers.append(int(params["h4"]))

    is_wide = (mode == "wide")
    return {
        "hidden_layer_sizes": tuple(layers),
        "activation": params["activation"],
        "input_dropout": float(params["input_dropout"]) if is_wide else 0.0,
        "dropout": float(params["dropout"]),
        "norm_type": params["norm_type"],
        "wide_skip": bool(params["wide_skip"]),
        "lr": float(params["lr"]),
        "weight_decay": float(params["weight_decay"]),
        "batch_size": int(params["batch_size"]),
        "lr_scheduler": params["lr_scheduler"],
        "label_smoothing": float(params["label_smoothing"]) if is_wide else 0.0,
        "grad_clip": 1.0,
        "max_iter": 180,
        "early_stopping": True,
        "validation_fraction": 0.1,
        "n_iter_no_change": 14,
    }


def evaluate_cv_and_holdout(cfg, cached_folds, X_tr_full, y_tr_full, X_te_full):
    """Evaluates a config on the fixed CV folds and holdout set using locked MODEL_SEED."""
    train_metrics_list, val_metrics_list = [], []
    oof_probs = np.zeros(len(y_tr_full), dtype=np.float32)

    t0 = time.time()
    for val_idx, X_tr_f, y_tr_f, X_va_f, y_va_f in cached_folds:
        clf = TunableTorchMLPClassifier(**cfg, random_state=MODEL_SEED, threshold=0.5)
        clf.fit(X_tr_f, y_tr_f)

        tr_prob = clf.predict_proba(X_tr_f)[:, 1]
        train_metrics_list.append(compute_metrics(y_tr_f, tr_prob, threshold=0.5))

        va_prob = clf.predict_proba(X_va_f)[:, 1]
        oof_probs[val_idx] = va_prob
        val_metrics_list.append(compute_metrics(y_va_f, va_prob, threshold=0.5))
    cv_time = time.time() - t0

    t0 = time.time()
    final_clf = TunableTorchMLPClassifier(**cfg, random_state=MODEL_SEED, threshold=0.5)
    final_clf.fit(X_tr_full, y_tr_full)
    fit_time = time.time() - t0

    test_probs = final_clf.predict_proba(X_te_full)[:, 1]
    return {
        "train_metrics": pd.DataFrame(train_metrics_list).mean().to_dict(),
        "val_metrics": pd.DataFrame(val_metrics_list).mean().to_dict(),
        "oof_probs": oof_probs,
        "oof_roc_auc": float(roc_auc_score(y_tr_full, oof_probs)),
        "test_probs": test_probs,
        "cv_time": cv_time,
        "fit_time": fit_time,
    }


def make_objective(mode, cached_folds):
    is_wide = (mode == "wide")

    def objective(trial):
        if is_wide:
            n_layers = trial.suggest_int("n_layers", 1, 4)
            trial.suggest_categorical("h1", [64, 128, 256, 512])
            if n_layers >= 2:
                trial.suggest_categorical("h2", [32, 64, 128, 256])
            if n_layers >= 3:
                trial.suggest_categorical("h3", [16, 32, 64, 128])
            if n_layers == 4:
                trial.suggest_categorical("h4", [16, 32, 64])

            trial.suggest_categorical("activation", ["relu", "gelu", "silu", "leaky_relu"])
            trial.suggest_categorical("norm_type", ["none", "batchnorm", "layernorm"])
            trial.suggest_categorical("wide_skip", [False, True])
            trial.suggest_float("input_dropout", 0.0, 0.15, step=0.05)
            trial.suggest_float("dropout", 0.0, 0.40, step=0.05)
            trial.suggest_float("lr", 1e-4, 1e-2, log=True)
            trial.suggest_float("weight_decay", 1e-6, 5e-2, log=True)
            trial.suggest_categorical("batch_size", [256, 512, 1024, 2048])
            trial.suggest_categorical("lr_scheduler", ["none", "cosine", "plateau"])
            trial.suggest_categorical("label_smoothing", [0.0, 0.01, 0.02, 0.05])
        else:
            n_layers = trial.suggest_int("n_layers", 1, 3)
            trial.suggest_categorical("h1", [64, 128, 256])
            if n_layers >= 2:
                trial.suggest_categorical("h2", [32, 64, 128])
            if n_layers == 3:
                trial.suggest_categorical("h3", [16, 32, 64, 128])

            trial.suggest_categorical("activation", ["relu", "gelu", "silu"])
            trial.suggest_categorical("norm_type", ["batchnorm", "layernorm"])
            trial.suggest_categorical("wide_skip", [False, True])
            trial.suggest_float("dropout", 0.0, 0.40, step=0.05)
            trial.suggest_float("lr", 1e-4, 5e-3, log=True)
            trial.suggest_float("weight_decay", 1e-5, 5e-2, log=True)
            trial.suggest_categorical("batch_size", [512, 1024, 2048])
            trial.suggest_categorical("lr_scheduler", ["none", "cosine"])

        cfg = params_to_config(trial.params, mode=mode)
        fold_aucs = []
        for fold_idx, (_, X_tr_f, y_tr_f, X_va_f, y_va_f) in enumerate(cached_folds):
            clf = TunableTorchMLPClassifier(**cfg, random_state=MODEL_SEED, threshold=0.5)
            clf.fit(X_tr_f, y_tr_f)
            va_prob = clf.predict_proba(X_va_f)[:, 1]

            # Safely prune divergent high-LR trials instead of crashing roc_auc_score
            if not np.all(np.isfinite(va_prob)):
                raise optuna.TrialPruned()

            fold_auc = roc_auc_score(y_va_f, va_prob)
            fold_aucs.append(fold_auc)

            trial.report(float(np.mean(fold_aucs)), step=fold_idx)
            if trial.should_prune():
                raise optuna.TrialPruned()

        return float(np.mean(fold_aucs))

    return objective


def run_optuna_study(mode, n_trials_target, cached_folds, tag_lower):
    is_wide = (mode == "wide")
    db_path = os.path.join(PARENT_DIR, f"optuna_nn_{tag_lower}_{STUDY_VERSION}_{mode}.db")
    trials_csv = os.path.join(PARENT_DIR, f"optuna_nn_{tag_lower}_{STUDY_VERSION}_{mode}_trials.csv")
    study_name = f"nn_{tag_lower}_{STUDY_VERSION}_{mode}"

    if not RESUME_STUDY and os.path.exists(db_path):
        os.remove(db_path)

    startup_trials = (
        min(25, max(10, n_trials_target // 3))
        if is_wide
        else min(20, max(10, n_trials_target // 4))
    )
    pruner_startup = min(18, max(8, n_trials_target // 4))
    prior_weight = 1.5 if is_wide else 1.0

    study = optuna.create_study(
        study_name=study_name,
        storage=f"sqlite:///{db_path}",
        load_if_exists=RESUME_STUDY,
        direction="maximize",
        sampler=optuna.samplers.TPESampler(
            seed=OPTUNA_SEED,
            n_startup_trials=startup_trials,
            multivariate=True,
            group=True,
            prior_weight=prior_weight,
            n_ei_candidates=48 if is_wide else 32
        ),
        pruner=optuna.pruners.PercentilePruner(
            percentile=35.0,
            n_startup_trials=pruner_startup,
            n_warmup_steps=1
        )
    )

    def progress_callback(s, trial):
        if trial.state == optuna.trial.TrialState.COMPLETE:
            print(
                f"[{mode.upper():4s}] Trial {trial.number + 1:03d}/{n_trials_target} | "
                f"Val ROC-AUC: {trial.value:.4f} | "
                f"Best: {s.best_value:.4f} | "
                f"Params: {trial.params}"
            )
        elif trial.state == optuna.trial.TrialState.PRUNED:
            print(f"[{mode.upper():4s}] Trial {trial.number + 1:03d}/{n_trials_target} | PRUNED early")

    done_states = (optuna.trial.TrialState.COMPLETE, optuna.trial.TrialState.PRUNED)
    existing_done = sum(1 for t in study.trials if t.state in done_states)
    remaining = max(0, n_trials_target - existing_done)

    print("\n" + "=" * 72)
    print(
        f"PHASE {'2' if is_wide else '1'}: {mode.upper()} OPTUNA STUDY [{study_name}] | "
        f"Existing: {existing_done} | New Trials: {remaining}"
    )
    print(f"DB: {db_path}")
    print("=" * 72)

    t0 = time.time()
    if remaining > 0:
        study.optimize(make_objective(mode, cached_folds), n_trials=remaining, callbacks=[progress_callback])
        print(f"[{mode.upper()}] Completed {remaining} new trials in {time.time() - t0:.1f}s")
    else:
        print(f"[{mode.upper()}] Target {n_trials_target} trials already completed in SQLite DB.")

    study.trials_dataframe().to_csv(trials_csv, index=False)

    completed = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    if len(completed) == 0:
        raise RuntimeError(f"No trials completed in {mode} study.")

    print(f"\n[{mode.upper()}] Best Trial #{study.best_trial.number + 1} | Val ROC-AUC: {study.best_value:.5f}")
    print(f"[{mode.upper()}] Best Params: {study.best_params}")

    if len(completed) >= 2:
        try:
            importances = optuna.importance.get_param_importances(study)
            print(f"\n--- {mode.upper()} Hyperparameter Importance ---")
            for param_name, imp_val in importances.items():
                print(f"  {param_name:18s}: {imp_val * 100:5.1f}%")
        except Exception as exc:
            print(f"[Note] Skipping {mode} importances: {exc}")

    return study, trials_csv, db_path


def format_result_row(stage, selected, cfg, tr_auc, val_metrics, oof_auc, te_metrics, threshold, cv_time, fit_time):
    return {
        "Stage": stage,
        "Selected": selected,
        "Preprocessor": PREPROCESSOR_NAME,
        "Reduction": REDUCTION_METHOD,
        "Architecture": str(cfg["hidden_layer_sizes"]),
        "Wide_Skip": cfg["wide_skip"],
        "Activation": cfg["activation"],
        "Norm_Type": cfg["norm_type"],
        "LR_Scheduler": cfg["lr_scheduler"],
        "Input_Dropout": cfg["input_dropout"],
        "Dropout": cfg["dropout"],
        "Label_Smoothing": cfg["label_smoothing"],
        "Batch_Size": cfg["batch_size"],
        "LR": cfg["lr"],
        "Weight_Decay": cfg["weight_decay"],
        "Threshold": threshold,
        "Train_ROC_AUC": tr_auc,
        "Validation_Accuracy": val_metrics["Accuracy"],
        "Validation_Precision": val_metrics["Precision"],
        "Validation_Recall": val_metrics["Recall"],
        "Validation_F1": val_metrics["F1"],
        "Validation_ROC_AUC": val_metrics["ROC_AUC"],
        "OOF_ROC_AUC": oof_auc,
        "Train_Val_AUC_Gap": tr_auc - val_metrics["ROC_AUC"],
        "Test_Accuracy": te_metrics["Accuracy"],
        "Test_Precision": te_metrics["Precision"],
        "Test_Recall": te_metrics["Recall"],
        "Test_F1": te_metrics["F1"],
        "Test_ROC_AUC": te_metrics["ROC_AUC"],
        "CV_Time_s": cv_time,
        "Final_Fit_Time_s": fit_time,
    }


# --------------------------------------------------
# 4. LOAD DATA & PRECOMPUTE SELECTED PREPROCESSOR FOLDS
# --------------------------------------------------

optuna.logging.set_verbosity(optuna.logging.WARNING)
tag_lower = RUN_TAG.lower()

device_name = (
    torch.cuda.get_device_name(0)
    if torch.cuda.is_available()
    else "CPU (CUDA unavailable)"
)
print(f"\n[PyTorch Execution Device]: {device_name}")
print(f"[Target Pipeline]: Preprocessor = {PREPROCESSOR_NAME} | Reduction = {REDUCTION_METHOD}")
print(f"[Fixed Seeds]: CV_SEED = {CV_SEED} | MODEL_SEED = {MODEL_SEED} | OPTUNA_SEED = {OPTUNA_SEED}")
print(f"[Plan]: Phase 1 Lean({N_TRIALS_LEAN}) + Phase 2 Wide({N_TRIALS_WIDE}) -> Single-Seed Head-to-Head Selection\n")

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

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=CV_SEED)
build_fn = PREPROCESSOR_REGISTRY[PREPROCESSOR_NAME]
base_preprocessor = build_fn(numerical_columns, categorical_columns, scale_numeric=True)

print(f"Precomputing {RUN_TAG} float32 folds...")
t_prep = time.time()
cached_folds = []
for train_idx, val_idx in cv.split(X_train, y_train_np):
    prep = clone(base_preprocessor)
    X_tr_64 = _to_float64_dense(prep.fit_transform(X_train.iloc[train_idx], y_train_np[train_idx]))
    X_va_64 = _to_float64_dense(prep.transform(X_train.iloc[val_idx]))
    X_tr_f, X_va_f = transform_with_reduction(X_tr_64, y_train_np[train_idx], X_va_64, REDUCTION_METHOD)
    cached_folds.append((val_idx, X_tr_f, y_train_np[train_idx], X_va_f, y_train_np[val_idx]))

full_prep = clone(base_preprocessor)
X_tr_full_64 = _to_float64_dense(full_prep.fit_transform(X_train, y_train_np))
X_te_full_64 = _to_float64_dense(full_prep.transform(X_test))
X_train_full_f, X_test_full_f = transform_with_reduction(X_tr_full_64, y_train_np, X_te_full_64, REDUCTION_METHOD)
print(f"Cached {RUN_TAG} ({X_train_full_f.shape[1]} features) in {time.time() - t_prep:.2f}s\n")


# --------------------------------------------------
# 5. BASELINE BENCHMARK (MATCHES ORIGINAL SWEEP)
# --------------------------------------------------

baseline_cfg = {
    "hidden_layer_sizes": (128, 64),
    "activation": "relu",
    "input_dropout": 0.0,
    "dropout": 0.0,
    "norm_type": "none",
    "wide_skip": False,
    "lr": 2.5e-3,
    "weight_decay": 1e-4,
    "batch_size": 2048,
    "lr_scheduler": "none",
    "label_smoothing": 0.0,
    "grad_clip": None,
    "max_iter": 100,
    "early_stopping": True,
    "validation_fraction": 0.1,
    "n_iter_no_change": 8,
}

print(f"Evaluating Untuned Baseline ({RUN_TAG})...")
base_eval = evaluate_cv_and_holdout(baseline_cfg, cached_folds, X_train_full_f, y_train_np, X_test_full_f)
base_te = compute_metrics(y_test_np, base_eval["test_probs"], threshold=0.5)
print(
    f"Baseline {RUN_TAG} | Val ROC-AUC: {base_eval['val_metrics']['ROC_AUC']:.4f} | "
    f"Val F1: {base_eval['val_metrics']['F1']:.4f} | Test ROC-AUC: {base_te['ROC_AUC']:.4f} | "
    f"Test F1: {base_te['F1']:.4f}"
)


# --------------------------------------------------
# 6. PHASE 1 (LEAN) & PHASE 2 (WIDE) OPTUNA STUDIES
# --------------------------------------------------

t_all = time.time()
lean_study, lean_trials_csv, lean_db = run_optuna_study("lean", N_TRIALS_LEAN, cached_folds, tag_lower)
wide_study, wide_trials_csv, wide_db = run_optuna_study("wide", N_TRIALS_WIDE, cached_folds, tag_lower)


# --------------------------------------------------
# 7. HEAD-TO-HEAD SELECTION (FIXED MODEL_SEED, ZERO TEST LEAKAGE)
# --------------------------------------------------

lean_cfg = params_to_config(lean_study.best_params, mode="lean")
wide_cfg = params_to_config(wide_study.best_params, mode="wide")
lean_trial_num = lean_study.best_trial.number + 1
wide_trial_num = wide_study.best_trial.number + 1

print("\n" + "=" * 72)
print(f"FINAL COMPARISON: LEAN #{lean_trial_num} VS. WIDE #{wide_trial_num} (MODEL_SEED={MODEL_SEED})")
print("=" * 72)

lean_eval = evaluate_cv_and_holdout(lean_cfg, cached_folds, X_train_full_f, y_train_np, X_test_full_f)
wide_eval = (
    lean_eval
    if lean_cfg == wide_cfg
    else evaluate_cv_and_holdout(wide_cfg, cached_folds, X_train_full_f, y_train_np, X_test_full_f)
)

# Select strictly by mean 5-fold Validation ROC-AUC; tie-break by smaller Train-Val gap
lean_key = (
    round(lean_eval["val_metrics"]["ROC_AUC"], 7),
    -(lean_eval["train_metrics"]["ROC_AUC"] - lean_eval["val_metrics"]["ROC_AUC"])
)
wide_key = (
    round(wide_eval["val_metrics"]["ROC_AUC"], 7),
    -(wide_eval["train_metrics"]["ROC_AUC"] - wide_eval["val_metrics"]["ROC_AUC"])
)

if wide_key > lean_key:
    champ_source, champ_trial_num, champ_cfg, champ_eval = "WIDE", wide_trial_num, wide_cfg, wide_eval
else:
    champ_source, champ_trial_num, champ_cfg, champ_eval = "LEAN", lean_trial_num, lean_cfg, lean_eval

champ_label = f"{champ_source} #{champ_trial_num}"

# Tune decision threshold strictly on Champion's Out-Of-Fold validation probabilities
thresholds = np.arange(0.25, 0.76, 0.01)
oof_f1_scores = [f1_score(y_train_np, (champ_eval["oof_probs"] >= t).astype(int)) for t in thresholds]
best_threshold = float(thresholds[int(np.argmax(oof_f1_scores))])

champ_val_opt = compute_metrics(y_train_np, champ_eval["oof_probs"], threshold=best_threshold)
# Keep mean 5-fold Validation_ROC_AUC consistent across rows (OOF_ROC_AUC holds pooled value)
champ_val_opt["ROC_AUC"] = champ_eval["val_metrics"]["ROC_AUC"]
champ_te_opt = compute_metrics(y_test_np, champ_eval["test_probs"], threshold=best_threshold)

comparison_rows = [
    format_result_row(
        f"Untuned Baseline ({RUN_TAG})",
        False,
        baseline_cfg,
        base_eval["train_metrics"]["ROC_AUC"],
        base_eval["val_metrics"],
        base_eval["oof_roc_auc"],
        base_te,
        0.50,
        base_eval["cv_time"],
        base_eval["fit_time"],
    ),
    format_result_row(
        f"Lean Winner (#{lean_trial_num}, 0.50)",
        champ_source == "LEAN",
        lean_cfg,
        lean_eval["train_metrics"]["ROC_AUC"],
        lean_eval["val_metrics"],
        lean_eval["oof_roc_auc"],
        compute_metrics(y_test_np, lean_eval["test_probs"], threshold=0.5),
        0.50,
        lean_eval["cv_time"],
        lean_eval["fit_time"],
    ),
    format_result_row(
        f"Wide Winner (#{wide_trial_num}, 0.50)",
        champ_source == "WIDE",
        wide_cfg,
        wide_eval["train_metrics"]["ROC_AUC"],
        wide_eval["val_metrics"],
        wide_eval["oof_roc_auc"],
        compute_metrics(y_test_np, wide_eval["test_probs"], threshold=0.5),
        0.50,
        wide_eval["cv_time"],
        wide_eval["fit_time"],
    ),
    format_result_row(
        f"Champion {champ_label} (OOF-Opt {best_threshold:.2f})",
        True,
        champ_cfg,
        champ_eval["train_metrics"]["ROC_AUC"],
        champ_val_opt,
        champ_eval["oof_roc_auc"],
        champ_te_opt,
        best_threshold,
        champ_eval["cv_time"],
        champ_eval["fit_time"],
    ),
]

comp_df = pd.DataFrame(comparison_rows)
comp_csv_path = os.path.join(PARENT_DIR, f"nn_{tag_lower}_{STUDY_VERSION}_baseline_vs_tuned.csv")
comp_df.to_csv(comp_csv_path, index=False)

print(f"\n>>> CHAMPION SELECTED (by Validation ROC-AUC): {champ_label}")
print(f">>> Champion Config: {champ_cfg}\n")
print(f"========== FINAL COMPARISON ({RUN_TAG}) ==========")
print(comp_df[[
    "Stage", "Selected", "Architecture", "Wide_Skip", "Norm_Type", "Activation",
    "Threshold", "Validation_F1", "Validation_ROC_AUC", "OOF_ROC_AUC",
    "Train_Val_AUC_Gap", "Test_Accuracy", "Test_Precision", "Test_Recall",
    "Test_F1", "Test_ROC_AUC"
]].to_string(index=False))
print(f"\nTotal study & evaluation time: {(time.time() - t_all) / 60:.2f} min")


# --------------------------------------------------
# 8. EVALUATION PLOTS (ROC, PR, CONFUSION MATRIX)
# --------------------------------------------------

fig, axes = plt.subplots(1, 3, figsize=(18, 5))

fpr_base, tpr_base, _ = roc_curve(y_test_np, base_eval["test_probs"])
fpr_lean, tpr_lean, _ = roc_curve(y_test_np, lean_eval["test_probs"])
fpr_wide, tpr_wide, _ = roc_curve(y_test_np, wide_eval["test_probs"])
axes[0].plot(fpr_base, tpr_base, linestyle="--", label=f"Baseline (AUC = {base_te['ROC_AUC']:.4f})")
axes[0].plot(
    fpr_lean,
    tpr_lean,
    linewidth=2 if champ_source == "LEAN" else 1.5,
    linestyle="-" if champ_source == "LEAN" else "-.",
    label=f"Lean #{lean_trial_num} (AUC = {roc_auc_score(y_test_np, lean_eval['test_probs']):.4f})"
)
axes[0].plot(
    fpr_wide,
    tpr_wide,
    linewidth=2 if champ_source == "WIDE" else 1.5,
    linestyle="-" if champ_source == "WIDE" else "-.",
    label=f"Wide #{wide_trial_num} (AUC = {roc_auc_score(y_test_np, wide_eval['test_probs']):.4f})"
)
axes[0].plot([0, 1], [0, 1], "k:", alpha=0.5)
axes[0].set_title("Holdout Test ROC Curve")
axes[0].set_xlabel("False Positive Rate")
axes[0].set_ylabel("True Positive Rate")
axes[0].legend(loc="lower right")
axes[0].grid(alpha=0.3)

prec_t, rec_t, _ = precision_recall_curve(y_test_np, champ_eval["test_probs"])
ap_tuned = average_precision_score(y_test_np, champ_eval["test_probs"])
axes[1].plot(rec_t, prec_t, linewidth=2, color="darkorange", label=f"{champ_label} (AP = {ap_tuned:.4f})")
axes[1].set_title("Holdout Test Precision-Recall Curve")
axes[1].set_xlabel("Recall")
axes[1].set_ylabel("Precision")
axes[1].legend(loc="lower left")
axes[1].grid(alpha=0.3)

y_test_pred_opt = (champ_eval["test_probs"] >= best_threshold).astype(int)
cm = confusion_matrix(y_test_np, y_test_pred_opt)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Not Canceled (0)", "Canceled (1)"])
disp.plot(ax=axes[2], cmap="Blues", colorbar=False)
axes[2].set_title(f"{champ_label} Confusion Matrix (Thresh = {best_threshold:.2f})")

plt.tight_layout()
plot_path = os.path.join(PARENT_DIR, f"nn_{tag_lower}_{STUDY_VERSION}_evaluation_plots.png")
plt.savefig(plot_path, dpi=200)
plt.close(fig)


# --------------------------------------------------
# 9. EXPORT SINGLE-SEED END-TO-END .JOBLIB PIPELINE (CPU-PORTABLE)
# --------------------------------------------------

export_clf = TunableTorchMLPClassifier(
    **champ_cfg,
    random_state=MODEL_SEED,
    threshold=best_threshold
)

pipeline_steps = [
    ("preprocessor", build_fn(numerical_columns, categorical_columns, scale_numeric=True))
]
if REDUCTION_METHOD != "none":
    pipeline_steps.append(("reducer", get_reducer_instance(REDUCTION_METHOD)))
pipeline_steps.append(("classifier", export_clf))

export_pipeline = Pipeline(pipeline_steps)
export_pipeline.fit(X_train, y_train_np)
export_pipeline.named_steps["classifier"].to_cpu()

joblib_path = os.path.join(CURRENT_DIR, f"best_neural_network_{RUN_TAG}.joblib")
joblib.dump(export_pipeline, joblib_path)

reloaded_pipeline = joblib.load(joblib_path)
verify_probs = reloaded_pipeline.predict_proba(X_test.iloc[:5])[:, 1]
verify_preds = reloaded_pipeline.predict(X_test.iloc[:5])

print(f"\nExported Champion ({champ_label}, MODEL_SEED={MODEL_SEED}) -> {joblib_path}")
print(f"Baked-in OOF threshold: {reloaded_pipeline.named_steps['classifier'].threshold:.2f}")
print(f"Sample raw probabilities (first 5 test bookings): {np.round(verify_probs, 4)}")
print(f"Sample thresholded preds (first 5 test bookings): {verify_preds}")
print(f"Saved Lean trials:     {lean_trials_csv} | DB: {lean_db}")
print(f"Saved Wide trials:     {wide_trials_csv} | DB: {wide_db}")
print(f"Saved Comparison CSV:  {comp_csv_path}")
print(f"Saved Evaluation plot: {plot_path}")
