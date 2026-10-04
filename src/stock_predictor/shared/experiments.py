"""Helpers for experiment and dataset version routing."""

from __future__ import annotations

import re
from pathlib import Path


_DATASET_VERSION_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")


def normalize_dataset_version(dataset_version: str | None) -> str | None:
    """Return a safe dataset version label, or None for the default baseline."""

    if dataset_version is None:
        return None
    normalized = str(dataset_version).strip()
    if not normalized:
        return None
    if not _DATASET_VERSION_PATTERN.fullmatch(normalized):
        raise ValueError(
            "dataset_version must start with a letter or number and only contain letters, "
            "numbers, underscore, dash, or dot"
        )
    return normalized


def append_dataset_version(path: Path, dataset_version: str | None) -> Path:
    """Append a dataset-version directory when a non-default version is provided."""

    normalized = normalize_dataset_version(dataset_version)
    return path / normalized if normalized else path
