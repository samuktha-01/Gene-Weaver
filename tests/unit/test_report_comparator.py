"""Unit tests for deterministic CHANGE-seq evaluation report comparison.

All synthetic JSON/Markdown fixtures in this file are small hand-made inputs
used solely to test `report_comparator`.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys
from typing import Any, Dict

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from geneweaver.evaluation.report_comparator import (
    compare_evaluation_reports,
    write_comparison_outputs,
)
from scripts.compare_evaluation_reports import main as cli_main


def _synthetic_json_report(
    *,
    recovered_strict: int = 10,
    recall_k1: float = 0.5,
    spearman_rho: Any = 0.42,
    guides: tuple[str, ...] = ("G1", "G2"),
    elapsed_s: float = 12.5,
    extra_macro_k10: float | None = None,
    omit_parity: bool = False,
) -> Dict[str, Any]:
    val_block: Dict[str, Any] = {
        "total_records": 100,
        "classification_counts": {"valid_gapless": 20, "out_of_region": 80},
    }
    if not omit_parity:
        val_block["parity_checked"] = 20
        val_block["parity_matched"] = 20
        val_block["parity_mismatch_count"] = 0

    macro_map: Dict[str, float] = {"1": 0.5}
    if extra_macro_k10 is not None:
        macro_map["10"] = extra_macro_k10

    return {
        "metadata": {
            "guides_discovered": len(guides),
            "guides_succeeded": len(guides),
            "guides_failed": 0,
            "total_elapsed_seconds": elapsed_s,
            "peak_rss_mb": 128.0,
            "peak_python_tracemalloc_mb": 64.0,
        },
        "validation_report": val_block,
        "strict_report": {
            "out_of_profile_gapless_count": 10,
            "recoverable_count": 10,
            "recovered_count": recovered_strict,
            "missed_count": 10 - recovered_strict,
            "overall_recall": recovered_strict / 10.0,
            "recall_at_k": {"1": recall_k1},
            "macro_recall_at_k": macro_map,
            "macro_recall_guide_count": len(guides),
            "spearman_rho": spearman_rho,
            "spearman_sample_size": 10,
            "within_guide_spearman": {
                "eligible_guide_count": 1,
                "median": 0.5,
                "mean": 0.5,
            },
            "by_guide": {g: {"recoverable_count": 5, "recovered_count": 5} for g in guides},
        },
        "relaxed_report": {
            "out_of_profile_gapless_count": 0,
            "recoverable_count": 20,
            "recovered_count": 20,
            "missed_count": 0,
            "overall_recall": 1.0,
            "recall_at_k": {"1": 0.25},
            "macro_recall_at_k": {"1": 0.25},
            "macro_recall_guide_count": len(guides),
            "spearman_rho": 0.3,
            "spearman_sample_size": 20,
            "by_guide": {g: {"recoverable_count": 10, "recovered_count": 10} for g in guides},
        },
    }


def _synthetic_markdown_summary(
    *,
    recovered_strict: int = 10,
    spearman_str: str = "N/A",
    crlf: bool = False,
) -> str:
    sep = "\r\n" if crlf else "\n"
    lines = [
        "# GeneWeaver CHANGE-seq Evaluation Report",
        "",
        "- **Guides Discovered / Succeeded / Failed**: 2 / 2 / 0",
        "- **Total Elapsed Time**: 10.00 s",
        "- **Peak Process RSS**: 120.00 MB",
        "",
        "## Dataset Classification & Exclusions",
        "",
        "- **Total Table 3 Records**: 100",
        "- `valid_gapless`: 20",
        "- `out_of_region`: 80",
        "- **FASTA Sequence Parity**: 20 / 20 matched",
        "",
        "## STRICT Profile Metrics",
        "",
        "- **Recoverable Denominator**: 10",
        f"- **Recovered / Missed**: {recovered_strict} / {10 - recovered_strict}",
        f"- **Overall Recall**: {recovered_strict / 10.0:.6f}",
        "- **Out-of-Profile Gapless Excluded**: 10",
        "- **Recall@K (micro)**: R@1=0.5000",
        "- **Recall@K (macro, n=2 guides)**: R@1=0.5000",
        f"- **Spearman Correlation (exploratory pooled; clustered by guide)**: rho={spearman_str} (n=10, p=N/A)",
        "- **Within-Guide Spearman (n>=5)**: eligible=0, median=N/A, mean=N/A",
    ]
    return sep.join(lines) + sep


def test_identical_json_ignores_informational_runtime_differences(tmp_path: Path) -> None:
    p1 = tmp_path / "base.json"
    p2 = tmp_path / "cand.json"
    p1.write_text(json.dumps(_synthetic_json_report(elapsed_s=10.0)), encoding="utf-8")
    p2.write_text(json.dumps(_synthetic_json_report(elapsed_s=999.0)), encoding="utf-8")

    res = compare_evaluation_reports(p1, p2)
    assert res.exit_code == 0
    assert res.is_identical_within_tolerance
    assert res.diffs == ()
    assert res.informational["metadata.total_elapsed_seconds"] == {
        "baseline": 10.0,
        "candidate": 999.0,
    }


def test_integer_count_and_guide_set_mismatches_fail(tmp_path: Path) -> None:
    p1 = tmp_path / "base.json"
    p2 = tmp_path / "cand.json"
    p1.write_text(json.dumps(_synthetic_json_report(recovered_strict=10, guides=("G1", "G2"))), encoding="utf-8")
    p2.write_text(json.dumps(_synthetic_json_report(recovered_strict=9, guides=("G1", "G3"))), encoding="utf-8")

    res = compare_evaluation_reports(p1, p2)
    assert res.exit_code == 1
    diff_paths = {c.field_path for c in res.diffs}
    assert "profile.STRICT.recovered_count" in diff_paths
    assert "profile.STRICT.guide_set" in diff_paths


def test_float_drift_inside_and_outside_tolerance(tmp_path: Path) -> None:
    p1 = tmp_path / "base.json"
    p_in = tmp_path / "inside.json"
    p_out = tmp_path / "outside.json"
    p1.write_text(json.dumps(_synthetic_json_report(recall_k1=0.5)), encoding="utf-8")
    p_in.write_text(json.dumps(_synthetic_json_report(recall_k1=0.5 + 5e-10)), encoding="utf-8")
    p_out.write_text(json.dumps(_synthetic_json_report(recall_k1=0.5 + 1e-5)), encoding="utf-8")

    res_in = compare_evaluation_reports(p1, p_in, float_tolerance=1e-9)
    assert res_in.exit_code == 0
    k1_cmp = next(c for c in res_in.comparisons if c.field_path == "profile.STRICT.micro_recall_at_k.K1")
    assert k1_cmp.status == "MATCH"
    assert k1_cmp.exact_match is False

    res_out = compare_evaluation_reports(p1, p_out, float_tolerance=1e-9)
    assert res_out.exit_code == 1
    assert any(c.field_path == "profile.STRICT.micro_recall_at_k.K1" and c.status == "DIFF" for c in res_out.comparisons)


def test_missing_field_fails_while_added_field_passes(tmp_path: Path) -> None:
    p_base = tmp_path / "base.json"
    p_missing = tmp_path / "missing.json"
    p_added = tmp_path / "added.json"

    p_base.write_text(json.dumps(_synthetic_json_report()), encoding="utf-8")
    p_missing.write_text(json.dumps(_synthetic_json_report(omit_parity=True)), encoding="utf-8")
    p_added.write_text(json.dumps(_synthetic_json_report(extra_macro_k10=0.9)), encoding="utf-8")

    res_missing = compare_evaluation_reports(p_base, p_missing)
    assert res_missing.exit_code == 1
    assert any(c.status == "MISSING_IN_CANDIDATE" for c in res_missing.comparisons)

    res_added = compare_evaluation_reports(p_base, p_added)
    assert res_added.exit_code == 0
    assert any(c.field_path == "profile.STRICT.macro_recall_at_k.K10" and c.status == "ADDED" for c in res_added.comparisons)


def test_crlf_markdown_and_nan_spearman(tmp_path: Path) -> None:
    p_lf = tmp_path / "lf.md"
    p_crlf = tmp_path / "crlf.md"
    p_lf.write_bytes(_synthetic_markdown_summary(spearman_str="NaN", crlf=False).encode("utf-8"))
    p_crlf.write_bytes(_synthetic_markdown_summary(spearman_str="NaN", crlf=True).encode("utf-8"))

    res = compare_evaluation_reports(p_lf, p_crlf)
    assert res.exit_code == 0
    rho_cmp = next(c for c in res.comparisons if c.field_path == "profile.STRICT.spearman_rho")
    assert rho_cmp.status == "MATCH"
    assert isinstance(rho_cmp.baseline_value, float) and math.isnan(rho_cmp.baseline_value)


def test_refuses_existing_output_path_and_cli_exit_codes(tmp_path: Path) -> None:
    p1 = tmp_path / "a.json"
    p2 = tmp_path / "b.json"
    p1.write_text(json.dumps(_synthetic_json_report()), encoding="utf-8")
    p2.write_text(json.dumps(_synthetic_json_report(recovered_strict=8)), encoding="utf-8")

    res_same = compare_evaluation_reports(p1, p1)
    existing_out = tmp_path / "already_here.json"
    existing_out.write_text("{}", encoding="utf-8")

    with pytest.raises(FileExistsError):
        write_comparison_outputs(res_same, json_output_path=existing_out)

    assert cli_main([str(p1), str(p1)]) == 0
    assert cli_main([str(p1), str(p2)]) == 1
    assert cli_main([str(p1), str(tmp_path / "missing_file.json")]) == 2
    assert cli_main([str(p1), str(p1), "--json-out", str(existing_out)]) == 2

    new_json = tmp_path / "diff.json"
    new_md = tmp_path / "diff.md"
    assert cli_main([str(p1), str(p2), "--json-out", str(new_json), "--md-out", str(new_md)]) == 1
    assert new_json.exists() and new_md.exists()


def test_historical_summary_self_comparison_readonly() -> None:
    hist_md = REPO_ROOT / "outputs" / "evaluations" / "changeseq_97guide_eval_20261205_204256_summary.md"
    if not hist_md.exists():
        pytest.skip(f"Historical summary not present locally: {hist_md}")

    res = compare_evaluation_reports(hist_md, hist_md)
    assert res.exit_code == 0
    assert res.is_identical_within_tolerance
    assert len(res.compared_fields) >= 20
