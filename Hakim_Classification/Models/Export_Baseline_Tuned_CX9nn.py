import os
import sys
import time
import joblib
import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.pipeline import Pipeline

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))   # .../Hakim_Classification/Models
PARENT_DIR = os.path.dirname(CURRENT_DIR)                  # .../Hakim_Classification
PROJECT_ROOT = os.path.dirname(PARENT_DIR)                 # .../ML-Project
for p in (CURRENT_DIR, PARENT_DIR, PROJECT_ROOT):
    if p not in sys.path:
        sys.path.insert(0, p)

from preprocessing import load_and_prepare_data
from Features_Preprocessors import build_CX9
from torch_mlp_wrapper import TunableTorchMLPClassifier

MODEL_SEED = 233
DATA_PATH = os.path.join(PROJECT_ROOT, "data/H2.csv")

BASELINE_CFG = {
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

TUNED_WIDE91_CFG = {
    "hidden_layer_sizes": (256, 256, 64, 32),
    "activation": "relu",
    "input_dropout": 0.1,
    "dropout": 0.2,
    "norm_type": "batchnorm",
    "wide_skip": True,
    "lr": 0.0004259342892728647,
    "weight_decay": 0.02316027924658711,
    "batch_size": 256,
    "lr_scheduler": "plateau",
    "label_smoothing": 0.01,
    "grad_clip": 1.0,
    "max_iter": 180,
    "early_stopping": True,
    "validation_fraction": 0.1,
    "n_iter_no_change": 14,
}


def fit_and_export(name, cfg, threshold, out_path, X_train, y_train, X_test, y_test, num_cols, cat_cols):
    pipe = Pipeline([
        ("preprocessor", build_CX9(num_cols, cat_cols, scale_numeric=True)),
        ("classifier", TunableTorchMLPClassifier(**cfg, threshold=threshold, random_state=MODEL_SEED)),
    ])
    t0 = time.time()
    pipe.fit(X_train, y_train)
    fit_s = time.time() - t0

    pipe.named_steps["classifier"].to_cpu()
    joblib.dump(pipe, out_path)

    reloaded = joblib.load(out_path)
    probs = reloaded.predict_proba(X_test)[:, 1]
    preds = reloaded.predict(X_test)

    print(f"\n[{name}] Saved -> {out_path} ({os.path.getsize(out_path) / 1024:.1f} KB, fit {fit_s:.2f}s)")
    print(f"  Classifier module: {reloaded.named_steps['classifier'].__class__.__module__}.{reloaded.named_steps['classifier'].__class__.__name__}")
    print(f"  Threshold: {reloaded.named_steps['classifier'].threshold:.2f}")
    print(
        f"  Test Acc: {accuracy_score(y_test, preds):.6f} | "
        f"Prec: {precision_score(y_test, preds):.6f} | "
        f"Rec: {recall_score(y_test, preds):.6f} | "
        f"F1: {f1_score(y_test, preds):.6f} | "
        f"ROC-AUC: {roc_auc_score(y_test, probs):.6f}"
    )
    print(f"  First 5 raw probs: {np.round(probs[:5], 4)} | preds: {preds[:5]}")


if __name__ == "__main__":
    if torch.cuda.is_available():
        torch.set_float32_matmul_precision("high")

    if not os.path.isfile(DATA_PATH):
        raise FileNotFoundError(f"Expected H2.csv at: {DATA_PATH}")

    X_train, X_test, y_train, y_test, num_cols, cat_cols = load_and_prepare_data(path=DATA_PATH)
    print(f"Loaded H2.csv from: {DATA_PATH}")
    print(f"Expected input columns ({len(X_train.columns)}): {list(X_train.columns)}")

    fit_and_export(
        "BASELINE CX9",
        BASELINE_CFG,
        threshold=0.50,
        out_path=os.path.join(CURRENT_DIR, "baseline_neural_network_CX9.joblib"),
        X_train=X_train, y_train=y_train.to_numpy(), X_test=X_test, y_test=y_test.to_numpy(),
        num_cols=num_cols, cat_cols=cat_cols,
    )
    fit_and_export(
        "TUNED WIDE #91 CX9",
        TUNED_WIDE91_CFG,
        threshold=0.43,
        out_path=os.path.join(CURRENT_DIR, "tuned_neural_network_CX9.joblib"),
        X_train=X_train, y_train=y_train.to_numpy(), X_test=X_test, y_test=y_test.to_numpy(),
        num_cols=num_cols, cat_cols=cat_cols,
    )
