"""Where input tables and outputs live.

Paths are resolved from the repository root, so a notebook in ``cad/any_cad/`` and a
script run from anywhere read the same ``data/`` folder. Two environment variables
override the defaults without touching the code:

- ``CFL_DATA_DIR``  folder holding the input tables (default: ``<repo>/data``)
- ``CFL_SAVE_DIR``  folder for checkpoints and figures (default: ``<repo>/saved_models``)
"""
import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def data_dir() -> Path:
    return Path(os.environ.get("CFL_DATA_DIR", REPO_ROOT / "data"))


def data_path(name: str) -> Path:
    """Path of an input table, e.g. ``data_path('DB_PAOD_hallym.xlsx')``."""
    return data_dir() / name


def save_dir(*parts: str) -> Path:
    """Output folder under ``saved_models/``, created on first use."""
    p = Path(os.environ.get("CFL_SAVE_DIR", REPO_ROOT / "saved_models")).joinpath(*parts)
    p.mkdir(parents=True, exist_ok=True)
    return p
