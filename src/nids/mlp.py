"""PyTorch MLP. Separate from models.py so that serving XGBoost does not need torch."""

import numpy as np
import torch
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_class_weight
from torch import nn

from nids.models import WEIGHT_POWER


def build_network(n_features: int, hidden: list[int], n_classes: int, dropout: float) -> nn.Module:
    layers, width = [], n_features
    for size in hidden:
        layers += [nn.Linear(width, size), nn.BatchNorm1d(size), nn.ReLU(), nn.Dropout(dropout)]
        width = size
    return nn.Sequential(*layers, nn.Linear(width, n_classes))


class MLPFlowClassifier(ClassifierMixin, BaseEstimator):
    """MLP with a scikit-learn interface. Expects scaled inputs and accepts text labels.

    The epoch count is fixed. Early stopping on the validation set would give the MLP
    information that the other models did not get.
    """

    def __init__(
        self,
        weighting: str = "none",
        hidden: tuple[int, ...] = (256, 128),
        dropout: float = 0.2,
        epochs: int = 30,
        batch_size: int = 1024,
        learning_rate: float = 1e-3,
        weight_decay: float = 1e-4,
        seed: int = 0,
    ):
        self.weighting = weighting
        self.hidden = hidden
        self.dropout = dropout
        self.epochs = epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.seed = seed

    def fit(self, x, y):
        torch.manual_seed(self.seed)
        encoder = LabelEncoder().fit(y)
        self.classes_ = encoder.classes_
        inputs = torch.as_tensor(np.asarray(x), dtype=torch.float32)
        targets = torch.as_tensor(encoder.transform(y), dtype=torch.long)
        weights = compute_class_weight("balanced", classes=self.classes_, y=np.asarray(y))
        weights = torch.as_tensor(weights ** WEIGHT_POWER[self.weighting], dtype=torch.float32)

        self.network_ = build_network(
            inputs.shape[1], list(self.hidden), len(self.classes_), self.dropout
        )
        loss_fn = nn.CrossEntropyLoss(weight=weights)
        optimizer = torch.optim.AdamW(
            self.network_.parameters(), lr=self.learning_rate, weight_decay=self.weight_decay
        )
        # The learning rate falls to zero, so the last epoch is a sensible place to stop.
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=self.epochs)

        self.loss_history_ = []
        self.network_.train()
        for _ in range(self.epochs):
            total, batches = 0.0, 0
            for batch in torch.randperm(len(inputs)).split(self.batch_size):
                if len(batch) < 2:  # BatchNorm needs at least two rows
                    continue
                optimizer.zero_grad()
                loss = loss_fn(self.network_(inputs[batch]), targets[batch])
                loss.backward()
                optimizer.step()
                total, batches = total + loss.item(), batches + 1
            schedule.step()
            self.loss_history_.append(total / batches)
        self.network_.eval()
        return self

    @torch.no_grad()
    def predict_proba(self, x) -> np.ndarray:
        inputs = torch.as_tensor(np.asarray(x), dtype=torch.float32)
        return torch.cat(
            [self.network_(part).softmax(dim=1) for part in inputs.split(65536)]
        ).numpy()

    def predict(self, x) -> np.ndarray:
        return self.classes_[self.predict_proba(x).argmax(axis=1)]
