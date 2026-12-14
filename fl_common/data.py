"""Loading, cleaning and splitting each cohort.

The cleaning steps are part of the experimental protocol (see the README), so each
cohort keeps its own function. Shared steps (imputation, scaling, loaders) are generic.
"""
from pathlib import Path
from typing import Callable, List, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

ID_COL = "고유번호"  # patient identifier, always dropped


# ---------------------------------------------------------------- generic helpers
def drop_existing(df: pd.DataFrame, cols: Sequence[str]) -> pd.DataFrame:
    return df.drop(columns=[c for c in cols if c in df.columns])


def clean_inf(df: pd.DataFrame) -> pd.DataFrame:
    return df.replace([np.inf, -np.inf], np.nan)


def _numeric_hx_ca(df: pd.DataFrame) -> pd.DataFrame:
    """Rows whose ``hx_ca`` is ``'?'`` are dropped, then every column is cast to float."""
    df = df[df["hx_ca"].astype(str).str.strip() != "?"].copy()
    df["hx_ca"] = pd.to_numeric(df["hx_ca"], errors="coerce")
    return df.astype("float64")


def make_loader(X, y, batch_size: int, shuffle: bool, label_dtype: torch.dtype = torch.float32,
                drop_last: bool = False) -> DataLoader:
    X_t = torch.tensor(np.asarray(X, dtype=np.float32), dtype=torch.float32)
    y_t = torch.tensor(np.asarray(y).reshape(-1), dtype=label_dtype)
    return DataLoader(TensorDataset(X_t, y_t), batch_size=batch_size, shuffle=shuffle, drop_last=drop_last)


def impute_scale_then_split(X: pd.DataFrame, y: pd.Series, test_size: float, seed: int):
    """Median-impute and standardise on the WHOLE table, then split.

    This is the shortcut used in the early 1,000-round sweeps: the test rows influence the
    imputer and scaler, so their AUROC values are optimistic (see README). Kept so those
    runs stay reproducible; new experiments should use :func:`split_then_impute_scale`.
    """
    X_imp = pd.DataFrame(SimpleImputer(strategy="median").fit_transform(X), columns=X.columns)
    X_scaled = pd.DataFrame(StandardScaler().fit_transform(X_imp), columns=X.columns)
    return train_test_split(X_scaled, y, test_size=test_size, random_state=seed, stratify=y)


def split_then_impute_scale(X: pd.DataFrame, y: pd.Series, test_size: float, val_size: float, seed: int):
    """Hold out a test split, carve a validation split from the rest, and fit the
    imputer and scaler on the training rows only.

    Returns ``(X_train, X_val, X_test, y_train, y_val, y_test)``.
    """
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=test_size, random_state=seed, stratify=y)
    X_tr, X_va, y_tr, y_va = train_test_split(X_tr, y_tr, test_size=val_size, random_state=seed, stratify=y_tr)
    transform = fit_impute_scale([X_tr])
    return transform(X_tr), transform(X_va), transform(X_te), y_tr, y_va, y_te


def fit_impute_scale(train_frames: List[pd.DataFrame], strategy: str = "median") -> Callable:
    """Fit a median imputer and a scaler on the concatenated training frames and return
    a function that applies both to any frame with the same columns."""
    imp = SimpleImputer(strategy=strategy)
    scaler = StandardScaler().fit(imp.fit_transform(pd.concat(train_frames, axis=0)))

    def transform(df: pd.DataFrame) -> pd.DataFrame:
        return pd.DataFrame(scaler.transform(imp.transform(df)), columns=df.columns, index=df.index)

    return transform


# ---------------------------------------------------------------- CAD
CAD_DROP = ["on_d", "lnt", "fat", "arrival", ID_COL, "mrs3mo", "hospital_num", "onset-id"]
CAD_LABELS = ["no_cad", "mild_cad", "obs_cad", "any_cad"]
CAD_LESION = ["VDs", "LM", "LAD", "LCX", "RCA"]


def load_cad(path: Path) -> pd.DataFrame:
    """CAD cohort: drop zero height/weight, add BMI, drop identifiers and dates, cast to float, drop NA."""
    df = pd.read_excel(path, header=0)
    df = df.loc[~((df["ht"] == 0) | (df["wt"] == 0))].copy()
    df["BMI"] = df["wt"] / (df["ht"] / 100) ** 2
    df = df.drop(columns=CAD_DROP)
    return _numeric_hx_ca(df).dropna(axis=0)


def cad_binary_xy(df: pd.DataFrame, target: str, drop_lesion: bool = False) -> Tuple[pd.DataFrame, pd.Series]:
    """Features and label for ``any_cad`` or ``obs_cad``. The other label columns are
    removed so they cannot leak the answer; ``drop_lesion`` also removes vessel-location columns."""
    others = [c for c in CAD_LABELS if c != target]
    df = clean_inf(df.drop(columns=others + (CAD_LESION if drop_lesion else [])))
    return df.drop(columns=[target]), df[target].astype("int64")


def cad_level_xy(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """Features and the 3-class label ``cad_level`` (0 none, 1 mild, 2 obstructive),
    built from the one-hot ``no_cad / mild_cad / obs_cad`` columns."""
    df = df.copy()
    onehot_cols = ["no_cad", "mild_cad", "obs_cad"]
    onehot = df[onehot_cols].sum(axis=1) == 1
    level = df[onehot_cols].mul([0, 1, 2], axis=1).sum(axis=1)
    df["cad_level"] = pd.Series(np.where(onehot, level, pd.NA), index=df.index).astype("Int64")
    df = clean_inf(df.drop(columns=CAD_LABELS).dropna(axis=0))
    return df.drop(columns=["cad_level"]), df["cad_level"].astype("int64")


# ---------------------------------------------------------------- PAOD
PAOD_DROP = ["on_d", "lnt", "fat", "arrival", ID_COL, "mrs3mo", "hospital_num"]


def load_paod(path: Path, drop_abi: bool) -> Tuple[pd.DataFrame, pd.Series]:
    """PAOD cohort. ``drop_abi=True`` removes the ankle-brachial index columns
    (``abi_rt``, ``abi_lt``), the measurement PAOD is diagnosed from; the early
    1,000-round sweep kept them (``drop_abi=False``)."""
    df = pd.read_excel(path, header=0)
    df = df.loc[~((df["ht.x"] == 0) | (df["wt.x"] == 0))].copy()
    df["BMI"] = (df["wt.x"] / (df["ht.x"] / 100) ** 2).round(4)
    df = df.drop(columns=PAOD_DROP + (["abi_rt", "abi_lt"] if drop_abi else []))
    df = clean_inf(_numeric_hx_ca(df).dropna(axis=0))
    return df.drop(columns=["paod"]), df["paod"].astype("int64")


# ---------------------------------------------------------------- PSCI (two sites)
PSCI_DROP = {
    "bundang": [ID_COL, "on_d", "LNT", "FAT", "arrival", "crp", "hx_ca", "mrs3mo", "PoorOutcome", "mmse", "cdr", "euro", "mmse_P"],
    "hallym": [ID_COL, "on_d", "lnt", "fat", "arrival", "crp", "hx_ca", "mrs3mo", "Pooroutcome", "mmse", "CDR", "mmse_P", "hx_af"],
}


def load_psci_site(path: Path, site: str, label: str) -> pd.DataFrame:
    """One PSCI site: drop identifiers and other outcomes, add BMI, unify column names, keep complete numeric rows."""
    if not Path(path).exists():
        raise FileNotFoundError(f"{site} data not found: {path}")
    df = drop_existing(pd.read_excel(path, header=0), PSCI_DROP[site])
    if "wt" in df.columns and "ht" in df.columns:
        df["bmi"] = df["wt"] / (df["ht"] / 100.0) ** 2
    elif "wt.x" in df.columns and "ht.x" in df.columns:
        df["bmi"] = df["wt.x"] / (df["ht.x"] / 100.0) ** 2
    if "ind_stroke" in df.columns and "ind_str" not in df.columns:
        df = df.rename(columns={"ind_stroke": "ind_str"})
    if label not in df.columns:
        raise KeyError(f"Label column {label!r} not found in {site} data")
    df = df.dropna(axis=0).apply(pd.to_numeric, errors="coerce").dropna(axis=0)
    return df.astype(float)


def load_psci(bundang_path: Path, hallym_path: Path, label: str):
    """Both PSCI sites restricted to their shared columns.

    Returns ``{site: (X, y)}`` for ``"bundang"`` and ``"hallym"``.
    """
    sites = {"bundang": load_psci_site(bundang_path, "bundang", label),
             "hallym": load_psci_site(hallym_path, "hallym", label)}
    common = sorted(set(sites["bundang"].columns) & set(sites["hallym"].columns))
    return {s: (df[common].drop(columns=[label]), df[label].astype(int)) for s, df in sites.items()}


# ---------------------------------------------------------------- stroke outcome (two sites)
def stroke_sites(path: Path) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """The pooled table and its two sites (``hospital`` 0 = Chuncheon, 1 = Hallym).
    ``hospital`` stays in the features, as in the original runs."""
    df = pd.read_csv(path, header=0)
    groups = df.groupby("hospital")
    return df, groups.get_group(0), groups.get_group(1)


def stroke_split(df: pd.DataFrame, label: str, test_size: float = 0.2, seed: int = 3):
    X, y = df.drop(columns=[label]), df[label]
    return train_test_split(X, y, test_size=test_size, random_state=seed, stratify=y)


def stroke_loaders(X_train, X_test, y_train, y_test, batch_size: int = 64):
    """Standardise on the training rows and build loaders with ``[N, 1]`` float labels
    (the stroke models end in a Sigmoid and train with ``BCELoss``)."""
    scaler = StandardScaler()
    X_tr = torch.tensor(scaler.fit_transform(X_train), dtype=torch.float32)
    X_te = torch.tensor(scaler.transform(X_test), dtype=torch.float32)
    y_tr = torch.tensor(np.asarray(y_train), dtype=torch.float32).view(-1, 1)
    y_te = torch.tensor(np.asarray(y_test), dtype=torch.float32).view(-1, 1)
    return (DataLoader(TensorDataset(X_tr, y_tr), batch_size=batch_size, shuffle=True),
            DataLoader(TensorDataset(X_te, y_te), batch_size=batch_size, shuffle=False))
