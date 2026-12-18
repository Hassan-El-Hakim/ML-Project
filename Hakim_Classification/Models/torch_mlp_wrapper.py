# this is for generating a clean .joblib file for the application
import copy
import numpy as np
import torch
import torch.nn as nn
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.model_selection import train_test_split


class TabularMLPModule(nn.Module):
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
        random_state=233,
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
                random_state=self.random_state,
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
            weight_decay=self.weight_decay,
        )

        scheduler = None
        if self.lr_scheduler == "cosine":
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=max(1, self.max_iter), eta_min=self.lr * 0.01
            )
        elif self.lr_scheduler == "plateau" and self.early_stopping:
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer, mode="min", factor=0.5, patience=4, min_lr=self.lr * 0.01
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
