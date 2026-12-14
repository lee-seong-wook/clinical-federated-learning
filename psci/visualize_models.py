"""Figures for the PSCI checkpoints written by ``psci_train.py``.

Rebuilds the same pooled test split, reloads the centralized and FedAvg models and draws
a ROC comparison, both confusion matrices and a bar chart of AUROC / accuracy /
sensitivity / specificity at threshold 0.5. Figures go to ``saved_models/psci/figures/``.

    python psci/visualize_models.py
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from sklearn.metrics import roc_curve

from fl_common import paths
from fl_common.checkpoints import load_ckpt
from fl_common.metrics import binary_scores
from fl_common.models import MLP

import psci_train as cfg  # same files, label, split and model settings as training

THRESHOLD = 0.5

plt.style.use("seaborn-v0_8-whitegrid")
plt.rcParams.update({"font.family": "serif", "font.size": 12, "axes.labelsize": 12, "axes.titlesize": 14,
                     "xtick.labelsize": 10, "ytick.labelsize": 10, "legend.fontsize": 10})


def pooled_test():
    splits = cfg.load_splits()
    X = pd.concat([splits[s]["test"][0] for s in splits])
    y = pd.concat([splits[s]["test"][1] for s in splits])
    return torch.tensor(X.values, dtype=torch.float32), y.to_numpy().astype(np.float32)


def score(model, X, y):
    with torch.no_grad():
        probs = torch.sigmoid(model(X)).numpy()
    auc, acc, sen, spec, cm = binary_scores(y, probs, THRESHOLD)
    return {"probs": probs, "auc": auc, "acc": acc, "sen": sen, "spec": spec, "cm": cm}


def main():
    device = torch.device("cpu")
    ckpt_dir = paths.save_dir("psci")
    out = paths.save_dir("psci", "figures")
    rebuild = lambda ck: MLP(int(ck["in_dim"]), hid=int(ck.get("hid", cfg.HID)), norm="batch", dropout=cfg.DROPOUT)
    X, y = pooled_test()
    models = {"Central": load_ckpt(ckpt_dir / f"{cfg.TAG}_central.pth", rebuild, device),
              "FedAvg": load_ckpt(ckpt_dir / f"{cfg.TAG}_fedavg.pth", rebuild, device)}
    res = {name: score(m, X, y) for name, m in models.items()}
    colors = {"Central": "#1f77b4", "FedAvg": "#d62728"}

    # 1. ROC curves
    fig, ax = plt.subplots(figsize=(7, 6))
    for name, r in res.items():
        fpr, tpr, _ = roc_curve(y, r["probs"])
        ax.plot(fpr, tpr, label=f"{name} (AUC = {r['auc']:.3f})", color=colors[name], linewidth=2)
    ax.plot([0, 1], [0, 1], "k--", alpha=0.5)
    ax.set(xlabel="False Positive Rate", ylabel="True Positive Rate", title="ROC Curve Comparison (Pooled Test Set)")
    ax.legend(loc="lower right"); ax.grid(True, alpha=0.3)
    fig.tight_layout(); fig.savefig(out / "roc_curve_comparison.png", dpi=300, bbox_inches="tight"); plt.close(fig)

    # 2. Confusion matrices
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    ticks = ["Negative (0)", "Positive (1)"]
    for ax, (name, r), cmap in zip(axes, res.items(), ["Blues", "Reds"]):
        tn, fp, fn, tp = r["cm"]
        sns.heatmap([[tn, fp], [fn, tp]], annot=True, fmt="d", cmap=cmap, ax=ax, cbar=False,
                    xticklabels=ticks, yticklabels=ticks, annot_kws={"size": 16})
        ax.set(title=f"{name} Model Confusion Matrix", xlabel="Predicted Label", ylabel="True Label")
    fig.tight_layout(); fig.savefig(out / "confusion_matrices.png", dpi=300, bbox_inches="tight"); plt.close(fig)

    # 3. Metric bars
    metrics = [("AUC", "auc"), ("Accuracy", "acc"), ("Sensitivity", "sen"), ("Specificity", "spec")]
    x, width = np.arange(len(metrics)), 0.35
    fig, ax = plt.subplots(figsize=(8, 5))
    for offset, (name, r) in zip((-width / 2, width / 2), res.items()):
        bars = ax.bar(x + offset, [r[k] for _, k in metrics], width, label="Centralized" if name == "Central" else name,
                      color=colors[name], alpha=0.85)
        for bar in bars:
            ax.annotate(f"{bar.get_height():.3f}", xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
                        xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=10)
    ax.set(ylabel="Score", title="Metrics Comparison (Pooled Test Set)", ylim=(0, 1.1))
    ax.set_xticks(x); ax.set_xticklabels([m for m, _ in metrics])
    ax.legend(loc="upper right"); ax.grid(axis="y", alpha=0.3)
    fig.tight_layout(); fig.savefig(out / "metrics_comparison_bar.png", dpi=300, bbox_inches="tight"); plt.close(fig)

    print("Figures written to", out)


if __name__ == "__main__":
    main()
