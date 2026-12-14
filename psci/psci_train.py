"""PSCI across two hospitals: centralized vs sample-size weighted FedAvg, with early stopping.

Bundang and Hallym are the two clients. Both models train for up to MAX_EPOCHS /
GLOBAL_ROUNDS, keep the state with the best pooled-test AUROC, and stop after PATIENCE
rounds without improvement. The loss uses ``pos_weight`` (negatives / positives in the
training rows) for the class imbalance. Checkpoints go to ``saved_models/psci/`` and are
read by ``visualize_models.py``.

Because the stopping point is chosen on the test set, the reported AUROC is optimistic;
``psci_train_and_infer.ipynb`` is the held-out version.

    python psci/psci_train.py
"""
import copy

import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import train_test_split

from fl_common import paths
from fl_common.checkpoints import save_ckpt
from fl_common.data import clean_inf, fit_impute_scale, load_psci, make_loader
from fl_common.federated import fedavg, local_train, size_weights, train_epoch
from fl_common.metrics import evaluate_binary, format_binary
from fl_common.models import MLP
from fl_common.runtime import get_device, rounds, set_seed

# ===== Config =====
BUNDANG_FILE = "PSCI_Bundang_Stroke_VCI.xlsx"
HALLYM_FILE = "PSCI_Hallym_Stroke_VCI.xlsx"
LABEL = "PSCI_raw"

TEST_SIZE = 0.2
RANDOM_STATE = 1
BATCH_SIZE = 16

MAX_EPOCHS = rounds(1000)
GLOBAL_ROUNDS = rounds(1000)
LOCAL_EPOCHS = 1
PATIENCE = 100  # early-stopping patience, in epochs / rounds

CENTRAL_LR = 1e-3
FL_LR = 1e-3
WEIGHT_DECAY = 1e-5
STEP_SIZE = 100  # StepLR for the centralized optimizer
GAMMA = 0.9

HID = 64
DROPOUT = (0.3, 0.5)
THRESHOLD = 0.5
PRINT_EVERY = 10
SEED = 42
TAG = "psci_v2"


def build_model(in_dim: int) -> nn.Module:
    return MLP(in_dim, hid=HID, norm="batch", dropout=DROPOUT).to(device)


def load_splits():
    """Per-site train/test splits, imputed and scaled with statistics from both training splits."""
    splits = {}
    for site, (X, y) in load_psci(paths.data_path(BUNDANG_FILE), paths.data_path(HALLYM_FILE), LABEL).items():
        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y)
        splits[site] = {"train": (clean_inf(X_tr), y_tr), "test": (clean_inf(X_te), y_te)}
        print(f"{site}: train/test", X_tr.shape, X_te.shape)
    transform = fit_impute_scale([splits[s]["train"][0] for s in splits])
    return {s: {part: (transform(X), y) for part, (X, y) in parts.items()} for s, parts in splits.items()}


def run(name, model, step, max_rounds):
    """Call ``step()`` once per round; keep the best pooled-test AUROC; stop after PATIENCE flat rounds."""
    best_auc, best_state, flat = 0.0, None, 0
    print(f"\n===== {name} (max {max_rounds}, patience {PATIENCE}) =====")
    for i in range(max_rounds):
        step()
        scores = evaluate_binary(model, test_loaders["pooled"], device, THRESHOLD)
        improved = scores[0] > best_auc
        if improved:
            best_auc, best_state, flat = scores[0], copy.deepcopy(model.state_dict()), 0
        else:
            flat += 1
        if (i + 1) % PRINT_EVERY == 0 or i == 0 or improved:
            per_site = " ".join(f"{s}={evaluate_binary(model, test_loaders[s], device, THRESHOLD)[0]:.4f}"
                                for s in ("bundang", "hallym"))
            print(f"[{name} {i}] {format_binary(*scores)} | {per_site}{' * best' if improved else ''}")
        if flat >= PATIENCE:
            print(f"  -> early stop at {i} (no improvement for {PATIENCE})")
            break
    model.load_state_dict(best_state)
    print(f"  -> best {name} AUROC: {best_auc:.4f}")
    return best_auc


if __name__ == "__main__":
    set_seed(SEED)
    device = get_device()
    print("device:", device)

    splits = load_splits()
    X_train = pd.concat([splits[s]["train"][0] for s in splits])
    y_train = pd.concat([splits[s]["train"][1] for s in splits])
    X_test = pd.concat([splits[s]["test"][0] for s in splits])
    y_test = pd.concat([splits[s]["test"][1] for s in splits])

    client_loaders = [make_loader(*splits[s]["train"], BATCH_SIZE, shuffle=True, drop_last=True) for s in splits]
    train_loader = make_loader(X_train, y_train, BATCH_SIZE, shuffle=True, drop_last=True)
    test_loaders = {"pooled": make_loader(X_test, y_test, BATCH_SIZE, shuffle=False),
                    **{s: make_loader(*splits[s]["test"], BATCH_SIZE, shuffle=False) for s in splits}}
    in_dim = X_train.shape[1]
    print("in_dim:", in_dim)

    n_pos = float(y_train.sum())
    pos_weight = torch.tensor([(len(y_train) - n_pos) / n_pos], device=device)
    print(f"pos {int(n_pos)}, neg {len(y_train) - int(n_pos)}, pos_weight {pos_weight.item():.2f}")
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    # 1. Centralized
    central_model = build_model(in_dim)
    central_opt = optim.Adam(central_model.parameters(), lr=CENTRAL_LR, weight_decay=WEIGHT_DECAY)
    central_sched = optim.lr_scheduler.StepLR(central_opt, step_size=STEP_SIZE, gamma=GAMMA)

    def central_step():
        train_epoch(central_model, train_loader, criterion, central_opt, device)
        central_sched.step()

    best_central = run("Central", central_model, central_step, MAX_EPOCHS)

    # 2. Federated, weighted by each site's number of training rows
    global_model = build_model(in_dim)
    weights = size_weights([len(loader.dataset) for loader in client_loaders])
    make_opt = lambda params: optim.Adam(params, lr=FL_LR, weight_decay=WEIGHT_DECAY)

    def fl_step():
        states = [local_train(global_model, loader, criterion, make_opt, device, LOCAL_EPOCHS) for loader in client_loaders]
        global_model.load_state_dict(fedavg(states, weights))

    best_fl = run("FedAvg", global_model, fl_step, GLOBAL_ROUNDS)

    out = paths.save_dir("psci")
    save_ckpt(central_model, out / f"{TAG}_central.pth", in_dim=in_dim, hid=HID, tag=TAG, which="central", best_auc=best_central)
    save_ckpt(global_model, out / f"{TAG}_fedavg.pth", in_dim=in_dim, hid=HID, tag=TAG, which="fedavg", best_auc=best_fl)
