"""Phase 6 final report and demo pipeline."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

from stock_predictor.phase_06_reporting_demo.collectors import collect_phase_06_evidence
from stock_predictor.phase_06_reporting_demo.config import Phase06Config
from stock_predictor.phase_06_reporting_demo.report_builder import (
    build_artifact_index,
    build_demo_html,
    build_demo_script,
    build_final_research_report,
    build_reproducibility_guide,
)


@dataclass(frozen=True)
class Phase06Artifacts:
    final_report_path: Path
    demo_script_path: Path
    reproducibility_guide_path: Path
    artifact_index_path: Path
    demo_html_path: Path


def run_phase_06(config: Phase06Config) -> Phase06Artifacts:
    """Run phase 6 final reporting pipeline."""

    evidence = collect_phase_06_evidence(config)
    config.report_dir.mkdir(parents=True, exist_ok=True)
    config.demo_dir.mkdir(parents=True, exist_ok=True)

    final_report_path = config.report_dir / "phase_06_final_research_report.md"
    demo_script_path = config.report_dir / "phase_06_demo_script.md"
    reproducibility_guide_path = config.report_dir / "phase_06_reproducibility_guide.md"
    artifact_index_path = config.report_dir / "phase_06_artifact_index.md"
    demo_html_path = config.demo_dir / "phase_06_demo.html"

    final_report_path.write_text(build_final_research_report(evidence), encoding="utf-8")
    demo_script_path.write_text(build_demo_script(evidence), encoding="utf-8")
    reproducibility_guide_path.write_text(build_reproducibility_guide(evidence), encoding="utf-8")
    artifact_index_path.write_text(build_artifact_index(evidence), encoding="utf-8")
    demo_html_path.write_text(build_demo_html(evidence), encoding="utf-8")

    return Phase06Artifacts(
        final_report_path=final_report_path,
        demo_script_path=demo_script_path,
        reproducibility_guide_path=reproducibility_guide_path,
        artifact_index_path=artifact_index_path,
        demo_html_path=demo_html_path,
    )


def main(argv: list[str] | None = None) -> Phase06Artifacts:
    parser = argparse.ArgumentParser(description="Run phase 6 final reporting pipeline.")
    parser.add_argument("--symbol", default="NVDA")
    parser.add_argument("--dataset-version", default="nvda_5y_enhanced")
    parser.add_argument("--output-dir", default="outputs")
    args = parser.parse_args(argv)
    artifacts = run_phase_06(
        Phase06Config(
            symbol=args.symbol,
            dataset_version=args.dataset_version,
            output_dir=Path(args.output_dir),
        )
    )
    for field_name, path in artifacts.__dict__.items():
        print(f"{field_name}={path}")
    return artifacts


if __name__ == "__main__":
    main()
