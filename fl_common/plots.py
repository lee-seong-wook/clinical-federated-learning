"""Training-curve figures and SHAP summaries."""
import copy
from pathlib import Path
from typing import Dict, Optional, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from .checkpoints import unique_path


def save_auc_comparison(central_auc: Sequence[float], federated_auc: Sequence[float], labels: np.ndarray,
                        out_dir: Path, tag: str) -> None:
    """Write ``<tag>_result_combined.png`` (AUROC per round + class counts) and
    ``<tag>_result_data.csv`` (one row per round) to ``out_dir``."""
    out_dir = Path(out_dir)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    ax1.plot(central_auc, label="Centralized", color="blue", linewidth=2)
    ax1.plot(federated_auc, label="Federated (FedAvg)", color="red", linewidth=2)
    ax1.set(title=f"Performance Comparison: {tag}", xlabel="Rounds / Epochs", ylabel="AUC Score")
    ax1.legend(); ax1.grid(True, linestyle=":", alpha=0.6)

    counts = pd.Series(labels).value_counts().sort_index()
    bars = ax2.bar(counts.index.astype(int).astype(str), counts.values,
                   color=plt.cm.Set2(np.arange(len(counts))), alpha=0.8, edgecolor="black")
    ax2.set(title=f"Class Distribution: {tag}", xlabel="Class Label", ylabel="Count")
    ax2.grid(True, axis="y", linestyle=":", alpha=0.3)
    for bar in bars:
        ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f"{int(bar.get_height())}",
                 ha="center", va="bottom", fontsize=10, fontweight="bold")
    fig.tight_layout()
    png = unique_path(out_dir / f"{tag}_result_combined.png")
    fig.savefig(png, dpi=300, bbox_inches="tight")
    plt.close(fig)

    n = max(len(central_auc), len(federated_auc))
    pad = lambda xs: list(xs) + [None] * (n - len(xs))
    csv = unique_path(out_dir / f"{tag}_result_data.csv")
    pd.DataFrame({"Round": range(1, n + 1), "Central_AUC": pad(central_auc),
                  "Federated_AUC": pad(federated_auc)}).to_csv(csv, index=False)
    print("[Saved]", png, "|", csv)


def plot_curves(series: Dict[str, Sequence[float]], ylabel: str, title: str,
                ylim: Optional[tuple] = None, path: Optional[Path] = None) -> None:
    """One line per series against the round number."""
    plt.figure(figsize=(10, 6))
    for name, values in series.items():
        plt.plot(range(1, len(values) + 1), values, label=name)
    plt.xlabel("Rounds"); plt.ylabel(ylabel); plt.title(title)
    if ylim:
        plt.ylim(*ylim)
    plt.legend(); plt.grid(True)
    if path:
        plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.show()


class _PositiveProb(nn.Module):
    """Wrap a binary logit model so SHAP sees one probability column."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        return torch.sigmoid(self.model(x).view(-1, 1))


def shap_summary(model: nn.Module, X_background: pd.DataFrame, X_explain: pd.DataFrame, device: torch.device,
                 title: str, seed: int, background_n: int = 50, max_display: int = 7,
                 out_dir: Optional[Path] = None, tag: str = "") -> np.ndarray:
    """DeepExplainer SHAP values for a binary model: prints the top features and draws a
    beeswarm and a bar summary (saved to ``out_dir`` when given).

    SHAP's DeepExplainer attaches tensors to the modules it explains, which would end up in
    a checkpoint saved afterwards; it therefore works on a copy of ``model``."""
    import shap

    bg = X_background.values.astype(np.float32)
    if background_n is not None and background_n < len(bg):
        bg = bg[np.random.default_rng(seed).choice(len(bg), size=background_n, replace=False)]
    explainer = shap.DeepExplainer(_PositiveProb(copy.deepcopy(model)).to(device).eval(),
                                   torch.tensor(bg, dtype=torch.float32, device=device))
    values = explainer.shap_values(torch.tensor(X_explain.values.astype(np.float32), device=device),
                                   check_additivity=False)
    values = np.asarray(values[0] if isinstance(values, list) else values)
    if values.ndim == 3 and values.shape[-1] == 1:
        values = values[:, :, 0]

    mean_abs = np.abs(values).mean(axis=0)
    print(f"[{title}] Top-{max_display} features by mean |SHAP|:")
    for j in np.argsort(mean_abs)[::-1][:max_display]:
        print(f"  {X_explain.columns[j]}: {mean_abs[j]:.6f}")

    for kind, label in (("dot", "beeswarm"), ("bar", "bar")):
        shap.summary_plot(values, X_explain, plot_type=kind, max_display=max_display, show=False)
        plt.title(f"SHAP Summary ({label}) - {title}")
        plt.tight_layout()
        if out_dir:
            plt.savefig(Path(out_dir) / f"{tag}_shap_{label}_{title.lower()}.png", dpi=200, bbox_inches="tight")
        plt.show()
    return values
