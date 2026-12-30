"""Configuration models for CohortMint."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel


class DatasetConfig(BaseModel):
    name: str
    url: str
    download_url: str
    doi: str
    license: str
    currency: str = "GBP"


class SnapshotsConfig(BaseModel):
    horizon_days: int = 90
    train_cutoff: str
    val_cutoff: str
    test_cutoff: str


class CohortMintConfig(BaseModel):
    seed: int = 42
    dataset: DatasetConfig
    snapshots: SnapshotsConfig
    modeling: dict[str, Any]


def get_project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def load_config(config_path: str | Path | None = None) -> CohortMintConfig:
    root = get_project_root()
    path = Path(config_path or os.getenv("COHORTMINT_CONFIG_PATH") or (root / "config" / "default.yaml"))
    if not path.is_absolute():
        path = root / path
    with path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    return CohortMintConfig.model_validate(raw)
