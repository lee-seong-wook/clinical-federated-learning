"""Evaluation at a fixed decision threshold.

Sensitivity and specificity are reported next to AUROC because the endpoints are rare:
accuracy and AUROC alone hide how many positives a model misses.
"""
from typing import Dict, Tuple

import numpy as np
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score

EPS = 1e-7


@torch.no_grad()
def _collect(model, loader, device):
    model.eval()
    outs, labels = [], []
    for xb, yb in loader:
        outs.append(model(xb.to(device)).detach().cpu())
        labels.append(yb.detach().cpu())
    return torch.cat(outs, 0), torch.cat(labels, 0).numpy()


def binary_scores(labels: np.ndarray, probs: np.ndarray, threshold: float = 0.5):
    """AUROC, accuracy, sensitivity, specificity and the confusion counts."""
    preds = (probs >= threshold).astype(int)
    try:
        auc = roc_auc_score(labels, probs)
    except ValueError:  # a single class in the evaluation set
        auc = float("nan")
    tn, fp, fn, tp = confusion_matrix(labels, preds, labels=[0, 1]).ravel()
    return auc, accuracy_score(labels, preds), tp / (tp + fn + EPS), tn / (tn + fp + EPS), (tn, fp, fn, tp)


def evaluate_binary(model, loader, device, threshold: float = 0.5) -> Tuple[float, float, float, float]:
    """(AUROC, accuracy, sensitivity, specificity) for a model that outputs logits."""
    logits, labels = _collect(model, loader, device)
    return binary_scores(labels, torch.sigmoid(logits).numpy(), threshold)[:4]


def evaluate_multiclass(model, loader, device, num_classes: int) -> Dict[str, float]:
    """One-vs-rest AUROC and class-averaged sensitivity / specificity / PPV / NPV."""
    logits, labels = _collect(model, loader, device)
    probs = torch.softmax(logits, dim=1).numpy()
    preds = probs.argmax(axis=1)
    try:
        auc = roc_auc_score(labels, probs, multi_class="ovr")
    except ValueError:
        auc = float("nan")
    sen, spec, ppv, npv = [], [], [], []
    for c in range(num_classes):
        tn, fp, fn, tp = confusion_matrix((labels == c).astype(int), (preds == c).astype(int), labels=[0, 1]).ravel()
        sen.append(tp / (tp + fn + EPS)); spec.append(tn / (tn + fp + EPS))
        ppv.append(tp / (tp + fp + EPS)); npv.append(tn / (tn + fn + EPS))
    return {"auc": float(auc), "acc": float(accuracy_score(labels, preds)),
            "sensitivity": float(np.mean(sen)), "specificity": float(np.mean(spec)),
            "ppv": float(np.mean(ppv)), "npv": float(np.mean(npv))}


def evaluate_probs(model, loader, criterion, device) -> Tuple[float, float, float]:
    """(AUROC, loss, accuracy) for a model whose output is already a probability (stroke notebooks)."""
    probs, labels = _collect(model, loader, device)
    probs, labels = probs.numpy().flatten(), labels.flatten()
    auc = roc_auc_score(labels, probs)
    loss = criterion(torch.tensor(probs), torch.tensor(labels)).item()
    acc = accuracy_score(labels, np.where(probs > 0.5, 1, 0))
    return auc, loss, acc


def format_binary(auc, acc, sen, spec) -> str:
    return f"AUC={auc:.4f}, ACC={acc:.4f}, SEN={sen:.4f}, SPEC={spec:.4f}"
