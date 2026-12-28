"""Thin CLI wrapper for deterministic CHANGE-seq evaluation report comparison."""

from __future__ import annotations

import argparse
import sys
from typing import List, Optional

from geneweaver.evaluation.report_comparator import (
    DEFAULT_FLOAT_TOLERANCE,
    ReportInputError,
    compare_evaluation_reports,
    write_comparison_outputs,
)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="compare-evaluation-reports",
        description="Compare two GeneWeaver CHANGE-seq evaluation reports (JSON or Markdown).",
    )
    parser.add_argument("baseline", help="Path to baseline/historical evaluation report (.json or .md).")
    parser.add_argument("candidate", help="Path to candidate/reproduction evaluation report (.json or .md).")
    parser.add_argument(
        "--float-tolerance",
        type=float,
        default=DEFAULT_FLOAT_TOLERANCE,
        help=f"Absolute tolerance for floating-point metrics (default: {DEFAULT_FLOAT_TOLERANCE:g}).",
    )
    parser.add_argument("--json-out", default=None, help="Destination path for JSON diff (must not exist).")
    parser.add_argument("--md-out", default=None, help="Destination path for Markdown diff (must not exist).")
    args = parser.parse_args(argv)

    try:
        result = compare_evaluation_reports(
            baseline_path=args.baseline,
            candidate_path=args.candidate,
            float_tolerance=args.float_tolerance,
        )
        write_comparison_outputs(
            result=result,
            json_output_path=args.json_out,
            markdown_output_path=args.md_out,
        )
    except (ReportInputError, FileExistsError, OSError, ValueError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 2

    print(result.format_markdown())
    return result.exit_code


if __name__ == "__main__":
    raise SystemExit(main())
