from __future__ import annotations

import re
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]

REQUIRED_DIRECTORIES = [
    "docs",
    "reports",
    "experiments",
    "data",
    "src/stock_predictor/phase_01_data_preparation",
    "src/stock_predictor/phase_02_statistical_models",
    "src/stock_predictor/phase_03_machine_learning",
    "src/stock_predictor/phase_04_deep_learning",
    "src/stock_predictor/phase_05_comparison_fusion",
    "src/stock_predictor/phase_06_reporting_demo",
    "src/stock_predictor/shared",
    "tests/phase_01_data_preparation",
    "tests/phase_02_statistical_models",
    "tests/phase_03_machine_learning",
    "tests/phase_04_deep_learning",
    "tests/phase_05_comparison_fusion",
    "tests/phase_06_reporting_demo",
]

FORBIDDEN_REFERENCE_PATTERNS = [
    re.compile(r"stock_predictor\.(data|features|pipeline|models|evaluation|visualization)"),
    re.compile(r"pipeline\.phase_01_data"),
    re.compile(r"src[/\\]stock_predictor[/\\](data|features|pipeline|models|evaluation|visualization)"),
    re.compile(r"tests[/\\]test_"),
]

TEXT_PATHS = ["README.md", "docs", "src", "tests", "experiments", "data"]


class ProjectStructureTests(unittest.TestCase):
    def test_research_navigation_exists(self) -> None:
        paths = ["README.md", "docs/01_problem.md", "docs/02_formulation.md", "docs/03_methods.md", "docs/04_evaluation.md", "reports/README.md", "data/README.md", "experiments/README.md"]
        self.assertEqual([path for path in paths if not (ROOT / path).is_file()], [])

    def test_required_stage_directories_exist(self) -> None:
        missing = [path for path in REQUIRED_DIRECTORIES if not (ROOT / path).is_dir()]

        self.assertEqual(missing, [])

    def test_docs_and_code_do_not_reference_old_flat_layout(self) -> None:
        offenders: list[str] = []

        for path in _iter_text_files():
            text = path.read_text(encoding="utf-8")
            for pattern in FORBIDDEN_REFERENCE_PATTERNS:
                if pattern.search(text):
                    offenders.append(str(path.relative_to(ROOT)))
                    break

        self.assertEqual(offenders, [])


def _iter_text_files() -> list[Path]:
    files: list[Path] = []
    for relative in TEXT_PATHS:
        path = ROOT / relative
        if path.is_file():
            files.append(path)
        elif path.is_dir():
            files.extend(
                child
                for child in path.rglob("*")
                if child.is_file()
                and child.suffix.lower() in {".md", ".py", ".toml", ".yaml", ".yml", ".json"}
                and "__pycache__" not in child.parts
            )
    return files


if __name__ == "__main__":
    unittest.main()
