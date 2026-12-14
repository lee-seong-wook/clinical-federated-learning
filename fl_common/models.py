"""The two-hidden-layer MLP every task uses.

The tasks differ only in details, which are parameters here:

- ``norm``: ``"layer"`` (CAD, PAOD) or ``"batch"`` (PSCI, stroke outcome)
- ``out_dim``: 1 for binary tasks, 3 for CAD level
- ``sigmoid_head``: the stroke notebooks put a Sigmoid in the model and train with
  ``BCELoss``; every other task outputs logits for ``BCEWithLogitsLoss`` / ``CrossEntropyLoss``.
"""
import torch.nn as nn


class MLP(nn.Module):
    def __init__(self, in_dim: int, hid: int = 64, out_dim: int = 1, norm: str = "layer",
                 dropout: tuple = (0.3, 0.5), sigmoid_head: bool = False):
        super().__init__()
        Norm = {"layer": nn.LayerNorm, "batch": nn.BatchNorm1d}[norm]
        layers = [
            nn.Linear(in_dim, hid), Norm(hid), nn.ReLU(), nn.Dropout(dropout[0]),
            nn.Linear(hid, hid), Norm(hid), nn.ReLU(), nn.Dropout(dropout[1]),
            nn.Linear(hid, out_dim),
        ]
        if sigmoid_head:
            layers.append(nn.Sigmoid())
        self.net = nn.Sequential(*layers)
        # Binary logit models return shape [N]; multiclass and sigmoid-head models keep [N, C].
        self.squeeze = out_dim == 1 and not sigmoid_head

    def forward(self, x):
        out = self.net(x)
        return out.squeeze(1) if self.squeeze else out
