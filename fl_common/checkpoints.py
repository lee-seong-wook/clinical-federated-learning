"""Saving, reloading and spot-checking trained models."""
import os
from pathlib import Path
from typing import Callable

import numpy as np
import torch
from torch.utils.data import DataLoader


def ckpt_name(tag: str, which: str, lr: float, rounds: int, local_epochs: int) -> str:
    """``paod_fedavg_lr0p0005_gr200_le1.pth``: task, model, learning rate, rounds, local epochs."""
    lr_s = f"{float(lr):g}".replace(".", "p")
    return f"{tag}_{which}_lr{lr_s}_gr{int(rounds)}_le{int(local_epochs)}.pth"


def unique_path(path: Path) -> Path:
    """``path``, or ``path_v2``, ``path_v3``… if it already exists: earlier runs are never overwritten."""
    path = Path(path)
    if not path.exists():
        return path
    i = 2
    while (candidate := path.with_name(f"{path.stem}_v{i}{path.suffix}")).exists():
        i += 1
    return candidate


def save_ckpt(model: torch.nn.Module, path: Path, **meta) -> Path:
    """Save weights plus whatever is needed to rebuild the model (``in_dim``, ``hid``…)."""
    torch.save({"model_state_dict": model.state_dict(), **meta}, path)
    print("[Saved]", path)
    return path


def load_ckpt(path: Path, build: Callable[[dict], torch.nn.Module], device: torch.device) -> torch.nn.Module:
    """Rebuild a model with ``build(ckpt)`` and load its weights (strict: every key must match)."""
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = build(ckpt).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    return model.eval()


@torch.no_grad()
def print_random_prediction(model: torch.nn.Module, loader: DataLoader, device: torch.device,
                            threshold: float = 0.5) -> None:
    """Predict one random test row and print true label, model output and prediction."""
    model.eval()
    x_all, y_all = loader.dataset.tensors
    idx = int(np.random.randint(0, len(y_all)))
    out = model(x_all[idx:idx + 1].to(device))
    if out.ndim == 2 and out.shape[1] > 1:  # multiclass logits
        probs = torch.softmax(out, dim=1).squeeze(0).cpu().numpy()
        print(f"true value: {int(y_all[idx].item())}")
        print("output value: [" + ", ".join(f"{p:.6f}" for p in probs) + "]")
        print(f"predicted value: {int(np.argmax(probs))}")
    else:
        prob = float(torch.sigmoid(out.view(-1))[0].item())
        print(f"true value: {y_all[idx].item():.0f}")
        print(f"output value: {prob:.6f}")
        print(f"predicted value: {int(prob >= threshold)}")
