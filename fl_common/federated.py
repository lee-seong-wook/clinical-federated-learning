"""Federated learning building blocks: client splits, local training, FedAvg."""
import copy
from typing import Callable, Dict, List, Optional, Sequence

import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset

StateDict = Dict[str, torch.Tensor]


def split_iid(X: pd.DataFrame, y: pd.Series, num_clients: int, seed: int,
              label_dtype: torch.dtype = torch.float32) -> List[TensorDataset]:
    """Shuffle the training split and cut it into ``num_clients`` equal parts (IID clients).

    The remainder (``len(X) % num_clients`` rows) is left out, as in the original runs.
    """
    df = X.copy()
    df["label"] = y.values
    df = df.sample(frac=1, random_state=seed).reset_index(drop=True)
    size = len(df) // num_clients
    clients = []
    for i in range(num_clients):
        part = df.iloc[i * size:(i + 1) * size]
        clients.append(TensorDataset(
            torch.tensor(part.drop(columns=["label"]).values, dtype=torch.float32),
            torch.tensor(part["label"].values, dtype=label_dtype),
        ))
    return clients


def train_epoch(model: torch.nn.Module, loader: DataLoader, criterion, optimizer,
                device: torch.device) -> None:
    """One pass over ``loader``, updating ``model`` in place."""
    model.train()
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        optimizer.zero_grad()
        loss = criterion(model(xb), yb)
        loss.backward()
        optimizer.step()


def local_train(global_model: torch.nn.Module, loader: DataLoader, criterion,
                make_optimizer: Callable, device: torch.device, epochs: int = 1,
                make_scheduler: Optional[Callable] = None) -> StateDict:
    """Train a copy of the global model on one client's data and return its weights.

    ``make_optimizer(params)`` builds a fresh optimizer for this round, so no optimizer
    state is carried between rounds. ``make_scheduler(optimizer)``, if given, is stepped
    once per local epoch.
    """
    model = copy.deepcopy(global_model)
    optimizer = make_optimizer(model.parameters())
    scheduler = make_scheduler(optimizer) if make_scheduler else None
    for _ in range(epochs):
        train_epoch(model, loader, criterion, optimizer, device)
        if scheduler is not None:
            scheduler.step()
    return model.state_dict()


def fedavg(states: Sequence[StateDict], weights: Optional[Sequence[float]] = None,
           long_buffers: str = "last") -> StateDict:
    """Aggregate client weights (McMahan et al., 2017).

    - ``weights=None``: plain average.
    - ``weights=[w_1, ...]``: weighted sum ``sum_k w_k * theta_k``; for sample-size
      weighting pass ``n_k / n`` (see :func:`size_weights`).
    - ``long_buffers``: integer buffers such as BatchNorm's ``num_batches_tracked``.
      ``"last"`` copies the last client's value; ``"average"`` treats them like any
      other tensor (the stroke-outcome notebooks did this).
    """
    avg = copy.deepcopy(states[0])
    for key in avg:
        if avg[key].dtype == torch.long and long_buffers == "last":
            avg[key] = states[-1][key]
            continue
        if weights is None:
            for s in states[1:]:
                avg[key] += s[key]
            avg[key] = avg[key] / len(states)
        else:
            avg[key] = states[0][key] * weights[0]
            for s, w in zip(states[1:], weights[1:]):
                avg[key] += s[key] * w
    return avg


def size_weights(sizes: Sequence[int]) -> List[float]:
    """Sample-size weights ``n_k / n`` for weighted FedAvg."""
    total = sum(sizes)
    return [n / total for n in sizes]
