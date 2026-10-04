"""Configuration for phase 6 final reporting and demo generation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Phase06Config:
    """Runtime configuration for phase 6."""

    symbol: str = "NVDA"
    dataset_version: str = "nvda_5y_enhanced"
    output_dir: Path = Path("outputs")

    @property
    def report_dir(self) -> Path:
        return self.output_dir / "reports"

    @property
    def demo_dir(self) -> Path:
        return self.output_dir / "demo"
