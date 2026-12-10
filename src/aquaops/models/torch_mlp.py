"""PyTorch feed-forward regressor with a scikit-learn interface.

It plugs into the same pipeline, backtest and registry as the tree models, so
the comparison against them uses identical features, folds and metrics.
"""

from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin


class TorchMLPRegressor(RegressorMixin, BaseEstimator):
    def __init__(
        self,
        hidden_sizes: tuple[int, ...] = (64, 32),
        dropout: float = 0.1,
        learning_rate: float = 1e-3,
        weight_decay: float = 1e-4,
        epochs: int = 300,
        batch_size: int = 128,
        patience: int = 30,
        validation_fraction: float = 0.15,
        random_state: int = 42,
    ) -> None:
        self.hidden_sizes = hidden_sizes
        self.dropout = dropout
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.epochs = epochs
        self.batch_size = batch_size
        self.patience = patience
        self.validation_fraction = validation_fraction
        self.random_state = random_state

    def _network(self, n_features: int):
        from torch import nn

        layers: list = []
        size = n_features
        for hidden in self.hidden_sizes:
            layers += [nn.Linear(size, hidden), nn.ReLU(), nn.Dropout(self.dropout)]
            size = hidden
        layers.append(nn.Linear(size, 1))
        return nn.Sequential(*layers)

    def fit(self, X, y):
        import torch

        torch.manual_seed(self.random_state)
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y, dtype=np.float32).reshape(-1, 1)
        # Standardise the target: a log-demand of ~17 is far from the output layer's
        # starting point near 0, and Adam's small steps would stall before reaching it.
        self.y_mean_ = float(y.mean())
        self.y_std_ = float(y.std()) or 1.0
        y = (y - self.y_mean_) / self.y_std_
        # Rows arrive in time order, so the newest slice is the early-stopping set.
        n_val = max(1, int(len(X) * self.validation_fraction))
        X_train, y_train = torch.from_numpy(X[:-n_val]), torch.from_numpy(y[:-n_val])
        X_val, y_val = torch.from_numpy(X[-n_val:]), torch.from_numpy(y[-n_val:])

        self.model_ = self._network(X.shape[1])
        optimizer = torch.optim.AdamW(
            self.model_.parameters(), lr=self.learning_rate, weight_decay=self.weight_decay
        )
        loss_fn = torch.nn.L1Loss()
        generator = torch.Generator().manual_seed(self.random_state)
        best_loss, best_state, stale = float("inf"), None, 0

        for _ in range(self.epochs):
            self.model_.train()
            order = torch.randperm(len(X_train), generator=generator)
            for start in range(0, len(order), self.batch_size):
                batch = order[start : start + self.batch_size]
                optimizer.zero_grad()
                loss_fn(self.model_(X_train[batch]), y_train[batch]).backward()
                optimizer.step()

            self.model_.eval()
            with torch.no_grad():
                val_loss = loss_fn(self.model_(X_val), y_val).item()
            if val_loss < best_loss - 1e-6:
                best_loss, stale = val_loss, 0
                best_state = {k: v.clone() for k, v in self.model_.state_dict().items()}
            else:
                stale += 1
                if stale >= self.patience:
                    break

        if best_state is not None:
            self.model_.load_state_dict(best_state)
        self.n_features_in_ = X.shape[1]
        return self

    def predict(self, X):
        import torch

        self.model_.eval()
        with torch.no_grad():
            output = self.model_(torch.from_numpy(np.asarray(X, dtype=np.float32)))
        return output.numpy().ravel() * self.y_std_ + self.y_mean_
