"""Unit and batch-workflow tests for full CHANGE-seq evaluation runner."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, List, Optional

import openpyxl
import pytest

from geneweaver.alignment.reverse_complement import reverse_complement
from geneweaver.evaluation.batch_runner import (
    BatchEvaluationResult,
    main as eval_cli_main,
    run_batch_changeseq_evaluation,
)
from geneweaver.evaluation.changeseq_loader import DEFAULT_TABLE3_SHEET, load_changeseq_table3
from geneweaver.evaluation.dataset_models import (
    RELAXED_PROFILE,
    STRICT_PROFILE,
    RecordClassification,
)
from geneweaver.evaluation.prediction_comparator import run_pipeline_evaluation
from geneweaver.pipeline.cpu_pipeline import CPUPipeline


def _write_synthetic_changeseq_fixture(
    tmp_path: Path,
    include_bad_guide: bool = False,
) -> tuple[Path, Path]:
    """Create a realistic synthetic chr1 region FASTA and Table 3 workbook."""
    spacer_g1 = "GTCACCAATCCTGTCCCTAG"  # AAVS1_site_01 (normalized: AAVS1_site_1)
    spacer_g2 = "GAGTCCGAGCAGAAGAAGAA"  # EMX1
    spacer_g3 = "GGGTGGGGGGAGTTTGCTCC"  # LAG3_site_6 (shares locus with g4)
    spacer_g4 = "GGGTGGGGGGAGTTTGCTCA"  # LAG3_site_9 (1 mm from g3 at pos 20)

    # Sites inside 1-based reference slice [1001, 2000]:
    # 1) g1 exact match fwd at 0-based [50, 73) -> 1-based [1051, 1073], TGG PAM
    s1_site = spacer_g1 + "TGG"
    # 2) g1 5-mismatch fwd (non-seed pos 1..5 -> RELAXED only, excluded from STRICT!) at [150, 173) -> [1151, 1173]
    s1_relaxed = "ACAGT" + spacer_g1[5:] + "AGG"
    # 3) g2 exact match rev at [300, 323) -> [1301, 1323]
    s2_site_rev = spacer_g2 + "CGG"
    # 4) g3 + g4 shared reverse locus at [500, 523) -> [1501, 1523]
    s3_shared_rev = spacer_g3 + "TGG"

    seq = ["A"] * 1000
    seq[50:73] = list(s1_site)
    seq[150:173] = list(s1_relaxed)
    seq[300:323] = list(reverse_complement(s2_site_rev))
    seq[500:523] = list(reverse_complement(s3_shared_rev))

    fasta_path = tmp_path / "chr1_synth.fa"
    fasta_path.write_text(
        ">ref|NC_000001.11|:1001-2000 synthetic chr1 slice\n" + "".join(seq) + "\n",
        encoding="utf-8",
    )

    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = DEFAULT_TABLE3_SHEET
    ws.append(
        [
            "chrom",
            "chromStart",
            "chromEnd",
            "name",
            "CHANGEseq_reads",
            "strand",
            "offtarget_sequence",
            None,
            "chromStart:chromEnd",
            "distance",
            "target",
        ]
    )

    rows: List[List[Any]] = [
        # Valid gapless STRICT + RELAXED
        ["chr1", 1050, 1073, "AAVS1_site_01", 500, "+", s1_site, None, "chr1:1051-1073:+", 0, spacer_g1 + "NGG"],
        # Valid gapless RELAXED only (5 mm, seed 0)
        ["chr1", 1150, 1173, "AAVS1_site_01", 120, "+", s1_relaxed, None, "chr1:1151-1173:+", 5, spacer_g1 + "NGG"],
        # Valid gapless reverse strand EMX1 STRICT + RELAXED
        ["chr1", 1300, 1323, "EMX1", 340, "-", s2_site_rev, None, "chr1:1301-1323:-", 0, spacer_g2 + "NGG"],
        # Shared locus cross-guide identity check: LAG3_site_6 (0 mm) & LAG3_site_9 (1 seed mm)
        ["chr1", 1500, 1523, "LAG3_site_6", 200, "-", s3_shared_rev, None, "chr1:1501-1523:-", 0, spacer_g3 + "NGG"],
        ["chr1", 1500, 1523, "LAG3_site_9", 90, "-", s3_shared_rev, None, "chr1:1501-1523:-", 1, spacer_g4 + "NGG"],
        # Bulge / corrupted / out-of-region exclusions (never false negatives)
        ["chr1", 1600, 1622, "AAVS1_site_01", 40, "+", "GTCACCAATC-TGTCCCTAGTGG", None, "chr1:1601-1622:+", 1, spacer_g1 + "NGG"],
        ["chr1", 1700, 1724, "AAVS1_site_01", 30, "+", "GTCACCAATCCTGTCCCTAAGTGG", None, "chr1:1701-1724:+", 1, spacer_g1 + "NGG"],
        ["chr1", 1800, 1824, "EMX1", 20, "+", "#NAME?", None, "chr1:1801-1824:+", 2, spacer_g2 + "NGG"],
        ["chr2", 1050, 1073, "EMX1", 80, "+", s2_site_rev, None, "chr2:1051-1073:+", 0, spacer_g2 + "NGG"],
    ]
    if include_bad_guide:
        rows.append(
            ["chr1", 1900, 1923, "BAD_GUIDE", 15, "+", spacer_g1 + "TGG", None, "chr1:1901-1923:+", 0, spacer_g1 + "NGG"]
        )

    for r in rows:
        ws.append(r)

    xlsx_path = tmp_path / "synth_table3.xlsx"
    wb.save(xlsx_path)
    wb.close()
    return xlsx_path, fasta_path


def test_batch_evaluation_denominators_parity_and_reports(tmp_path: Path) -> None:
    xlsx_path, fasta_path = _write_synthetic_changeseq_fixture(tmp_path)
    out_dir = tmp_path / "eval_out"

    batch: BatchEvaluationResult = run_batch_changeseq_evaluation(
        xlsx_path=xlsx_path,
        reference_fasta=fasta_path,
        output_dir=out_dir,
        filename_prefix="synth_eval",
    )

    assert batch.guides_discovered == 4
    assert batch.guides_succeeded == 4
    assert batch.guides_failed == 0
    assert batch.validation_report.is_parity_clean

    # Check guide identity normalization preserved separately from raw guide_id
    g_map = {g.guide_id: g for g in batch.guide_records}
    assert g_map["AAVS1_site_01"].normalized_guide_id == "AAVS1_site_1"
    assert g_map["LAG3_site_6"].status == "SUCCESS"
    assert g_map["LAG3_site_9"].status == "SUCCESS"

    # STRICT denominator: 4 records (g1 exact, g2 exact, g3 exact, g4 1-mm shared locus);
    # the 5-mm g1 site is out-of-profile for STRICT, and bulges/#NAME?/chr2 are excluded!
    srep = batch.strict_report
    assert srep.recoverable_count == 4
    assert srep.recovered_count == 4
    assert srep.missed_count == 0
    assert srep.overall_recall == pytest.approx(1.0)
    assert srep.out_of_profile_gapless_count == 1
    assert srep.structural_exclusion_counts[RecordClassification.DNA_BULGE.value] == 1
    assert srep.structural_exclusion_counts[RecordClassification.RNA_BULGE.value] == 1
    assert srep.structural_exclusion_counts[RecordClassification.CORRUPTED_NAME_ERROR.value] == 1
    assert srep.structural_exclusion_counts[RecordClassification.OUT_OF_REGION.value] == 1

    # RELAXED denominator: includes the 5-mm g1 site (total 5)
    rrep = batch.relaxed_report
    assert rrep.recoverable_count == 5
    assert rrep.recovered_count == 5
    assert rrep.missed_count == 0
    assert rrep.overall_recall == pytest.approx(1.0)
    assert rrep.spearman_rho is not None

    # Denominator consistency invariants across stratifications
    assert sum(m.recoverable_count for m in rrep.by_mismatch_count.values()) == rrep.recoverable_count
    assert sum(m.recoverable_count for m in rrep.by_pam_category.values()) == rrep.recoverable_count
    assert sum(m.recoverable_count for m in rrep.by_guide.values()) == rrep.recoverable_count
    assert (
        rrep.recoverable_count
        + rrep.out_of_profile_gapless_count
        + sum(rrep.structural_exclusion_counts.values())
        == rrep.total_experimental_records
    )

    # Shared-scan STRICT results must match separate CPUPipeline STRICT evaluation identically
    dataset = load_changeseq_table3(xlsx_path, reference_fasta=fasta_path)
    standalone_strict = run_pipeline_evaluation(dataset, fasta_path, STRICT_PROFILE)
    assert [p.experimental.site_key for p in batch.strict_comparison.matched_pairs] == [
        p.experimental.site_key for p in standalone_strict.matched_pairs
    ]
    assert [p.prediction for p in batch.strict_comparison.matched_pairs] == [
        p.prediction for p in standalone_strict.matched_pairs
    ]

    # Verify exported JSON, per-guide CSV, and Markdown files on disk
    assert batch.report_json_path is not None and batch.report_json_path.is_file()
    assert batch.report_csv_path is not None and batch.report_csv_path.is_file()
    assert batch.report_md_path is not None and batch.report_md_path.is_file()

    payload = json.loads(batch.report_json_path.read_text(encoding="utf-8"))
    assert payload["metadata"]["guides_discovered"] == 4
    assert payload["strict_report"]["recoverable_count"] == 4
    assert payload["relaxed_report"]["recoverable_count"] == 5
    assert "precision" not in payload["strict_report"]
    assert "f1" not in payload["strict_report"]

    with open(batch.report_csv_path, mode="rt", encoding="utf-8", newline="") as handle:
        csv_rows = list(csv.DictReader(handle))
    assert len(csv_rows) == 4


def test_batch_evaluation_records_partial_failure_without_silent_skip(tmp_path: Path) -> None:
    xlsx_path, fasta_path = _write_synthetic_changeseq_fixture(tmp_path, include_bad_guide=True)

    class _PartialFailPipeline:
        def __init__(self) -> None:
            self._real = CPUPipeline()

        def run(self, config: Any, progress_callback: Optional[Any] = None) -> Any:
            if config.guide_sequence == "GGGTGGGGGGAGTTTGCTCA":  # LAG3_site_9
                raise RuntimeError("Simulated per-guide pipeline failure")
            return self._real.run(config, progress_callback=progress_callback)

    batch = run_batch_changeseq_evaluation(
        xlsx_path=xlsx_path,
        reference_fasta=fasta_path,
        pipeline_factory=_PartialFailPipeline,  # type: ignore[arg-type]
    )

    assert batch.guides_discovered == 5
    assert batch.guides_succeeded == 4
    assert batch.guides_failed == 1

    rec_by_guide = {r.guide_id: r for r in batch.guide_records}
    assert rec_by_guide["LAG3_site_9"].status == "FAILED"
    assert "Simulated per-guide pipeline failure" in (rec_by_guide["LAG3_site_9"].error_message or "")

    # Failed guide remains in the recoverable denominator as missed rather than silently dropped
    assert batch.strict_report.recoverable_count == 5
    assert batch.strict_report.missed_count >= 1
    assert any("failed during execution" in lim for lim in batch.limitations)


def test_batch_cli_returns_zero_on_success_and_writes_outputs(tmp_path: Path) -> None:
    xlsx_path, fasta_path = _write_synthetic_changeseq_fixture(tmp_path)
    out_dir = tmp_path / "cli_eval"
    exit_code = eval_cli_main(
        [
            "--xlsx",
            str(xlsx_path),
            "--fasta",
            str(fasta_path),
            "--output-dir",
            str(out_dir),
            "--prefix",
            "cli_synth",
        ]
    )
    assert exit_code == 0
    assert len(list(out_dir.glob("cli_synth_*.json"))) == 1
    assert len(list(out_dir.glob("cli_synth_*_per_guide.csv"))) == 1
    assert len(list(out_dir.glob("cli_synth_*_summary.md"))) == 1


def test_batch_evaluation_checkpoint_and_resume(tmp_path: Path) -> None:
    xlsx_path, fasta_path = _write_synthetic_changeseq_fixture(tmp_path)
    ckpt = tmp_path / "resume_ckpt.jsonl"
    calls: List[str] = []

    class _AbortAfterTwoPipeline:
        def __init__(self) -> None:
            self._real = CPUPipeline()

        def run(self, config: Any, progress_callback: Optional[Any] = None) -> Any:
            calls.append(config.guide_sequence)
            if len(calls) == 3:
                raise KeyboardInterrupt("Simulated interruption after 2 guides")
            return self._real.run(config, progress_callback=progress_callback)

    with pytest.raises(KeyboardInterrupt):
        run_batch_changeseq_evaluation(
            xlsx_path=xlsx_path,
            reference_fasta=fasta_path,
            checkpoint_path=ckpt,
            pipeline_factory=_AbortAfterTwoPipeline,  # type: ignore[arg-type]
        )

    assert ckpt.is_file()
    assert len(ckpt.read_text(encoding="utf-8").strip().splitlines()) == 2

    resumed_calls: List[str] = []

    class _CountingPipeline:
        def __init__(self) -> None:
            self._real = CPUPipeline()

        def run(self, config: Any, progress_callback: Optional[Any] = None) -> Any:
            resumed_calls.append(config.guide_sequence)
            return self._real.run(config, progress_callback=progress_callback)

    resumed = run_batch_changeseq_evaluation(
        xlsx_path=xlsx_path,
        reference_fasta=fasta_path,
        checkpoint_path=ckpt,
        resume=True,
        pipeline_factory=_CountingPipeline,  # type: ignore[arg-type]
    )
    assert resumed.guides_discovered == 4
    assert resumed.guides_succeeded == 4
    assert len(resumed_calls) == 2  # Only the 2 unfinished guides executed on resume
    assert resumed.strict_report.recoverable_count == 4
    assert resumed.strict_report.recovered_count == 4
    assert resumed.relaxed_report.recoverable_count == 5
    assert resumed.relaxed_report.recovered_count == 5


def test_batch_evaluation_handles_tracemalloc_interruption_and_missing_memory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import tracemalloc
    import geneweaver.evaluation.batch_runner as batch_mod

    xlsx_path, fasta_path = _write_synthetic_changeseq_fixture(tmp_path)

    # Ensure outer tracemalloc is stopped if active at test start
    if tracemalloc.is_tracing():
        tracemalloc.stop()

    class _StoppingZeroPeakPipeline:
        def __init__(self) -> None:
            self._real = CPUPipeline()

        def run(self, config: Any, progress_callback: Optional[Any] = None) -> Any:
            res = self._real.run(config, progress_callback=progress_callback)
            # Simulate interrupted/unavailable tracemalloc statistics (e.g. external stop + 0 peak)
            if tracemalloc.is_tracing():
                tracemalloc.stop()
            object.__setattr__(res.statistics, "peak_memory_mb", 0.0)
            return res

    monkeypatch.setattr(batch_mod, "_sample_rss_mb", lambda: None)

    batch = run_batch_changeseq_evaluation(
        xlsx_path=xlsx_path,
        reference_fasta=fasta_path,
        pipeline_factory=_StoppingZeroPeakPipeline,  # type: ignore[arg-type]
    )

    assert batch.peak_rss_mb is None
    assert batch.peak_python_tracemalloc_mb is None  # Never reports fake 0.00 MB
    md = batch.format_markdown_summary()
    assert "0.00 MB" not in md
    assert "Unavailable" in md
    payload = batch.to_dict()
    assert payload["metadata"]["peak_rss_mb"] is None
    assert payload["metadata"]["peak_python_tracemalloc_mb"] is None


def test_batch_evaluation_real_pipeline_captures_valid_peak_memory_despite_stop(tmp_path: Path) -> None:
    import tracemalloc

    xlsx_path, fasta_path = _write_synthetic_changeseq_fixture(tmp_path)
    if tracemalloc.is_tracing():
        tracemalloc.stop()

    batch_legacy = run_batch_changeseq_evaluation(
        xlsx_path=xlsx_path,
        reference_fasta=fasta_path,
        use_shared_scan=False,
    )
    assert batch_legacy.peak_python_tracemalloc_mb is not None
    assert batch_legacy.peak_python_tracemalloc_mb > 0.0
    assert "CPUPipeline.run()" in batch_legacy.memory_telemetry_note
    if tracemalloc.is_tracing():
        tracemalloc.stop()

    batch_shared = run_batch_changeseq_evaluation(
        xlsx_path=xlsx_path,
        reference_fasta=fasta_path,
        use_shared_scan=True,
    )
    assert batch_shared.peak_python_tracemalloc_mb is not None
    assert batch_shared.peak_python_tracemalloc_mb > 0.0
    assert "continuous" in batch_shared.memory_telemetry_note
    if tracemalloc.is_tracing():
        tracemalloc.stop()


def test_batch_evaluation_multichromosome_and_whole_chromosome_fasta(tmp_path: Path) -> None:
    spacer_g1 = "GTCACCAATCCTGTCCCTAG"
    spacer_g2 = "GAGTCCGAGCAGAAGAAGAA"

    s1_chr1 = spacer_g1 + "TGG"
    s1_chr2_rev = spacer_g1 + "AGG"
    s2_chrm = spacer_g2 + "CGG"

    seq_chr1 = ["A"] * 120
    seq_chr1[20:43] = list(s1_chr1)  # chr1:21-43 (+)

    seq_chr2 = ["C"] * 120
    seq_chr2[50:73] = list(reverse_complement(s1_chr2_rev))  # chr2:51-73 (-)

    seq_chrm = ["G"] * 120
    seq_chrm[30:53] = list(s2_chrm)  # chrM:31-53 (+)

    fasta_path = tmp_path / "whole_multichrom.fa"
    fasta_path.write_text(
        ">chr1\n"
        + "".join(seq_chr1)
        + "\n>NC_000002.12\n"
        + "".join(seq_chr2)
        + "\n>chrM\n"
        + "".join(seq_chrm)
        + "\n>NW_003315950.1 unplaced contig\n"
        + ("T" * 80)
        + "\n",
        encoding="utf-8",
    )

    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = DEFAULT_TABLE3_SHEET
    ws.append(
        [
            "chrom",
            "chromStart",
            "chromEnd",
            "name",
            "CHANGEseq_reads",
            "strand",
            "offtarget_sequence",
            None,
            "chromStart:chromEnd",
            "distance",
            "target",
        ]
    )
    rows: List[List[Any]] = [
        ["chr1", 20, 43, "AAVS1_site_01", 400, "+", s1_chr1, None, "chr1:21-43:+", 0, spacer_g1 + "NGG"],
        ["chr2", 50, 73, "AAVS1_site_01", 250, "-", s1_chr2_rev, None, "chr2:51-73:-", 0, spacer_g1 + "NGG"],
        ["chrM", 30, 53, "EMX1", 150, "+", s2_chrm, None, "chrM:31-53:+", 0, spacer_g2 + "NGG"],
        # Excluded chromosome not present in FASTA & unsupported contig
        ["chr3", 10, 33, "EMX1", 40, "+", s2_chrm, None, "chr3:11-33:+", 0, spacer_g2 + "NGG"],
        ["chrUn_GL000220v1", 10, 33, "EMX1", 20, "+", s2_chrm, None, "chrUn_GL000220v1:11-33:+", 0, spacer_g2 + "NGG"],
    ]
    for r in rows:
        ws.append(r)

    xlsx_path = tmp_path / "multichrom_changeseq.xlsx"
    wb.save(xlsx_path)

    out_dir = tmp_path / "batch_out"
    batch = run_batch_changeseq_evaluation(
        xlsx_path=xlsx_path,
        reference_fasta=fasta_path,
        output_dir=out_dir,
        filename_prefix="multichrom_eval",
    )

    assert batch.guides_discovered == 2
    assert batch.guides_succeeded == 2
    assert batch.guides_failed == 0
    assert batch.reference_region_label == "multi-chromosome (3 chromosomes: chr1, chr2, chrM)"
    assert batch.validation_report.unsupported_reference_contigs == ("NW_003315950.1",)
    assert batch.validation_report.parity_checked == 3
    assert batch.validation_report.parity_matched == 3

    assert batch.strict_report.recoverable_count == 3
    assert batch.strict_report.recovered_count == 3
    assert batch.strict_report.missed_count == 0
    assert batch.relaxed_report.recoverable_count == 3
    assert batch.relaxed_report.recovered_count == 3
    assert any("Unsupported contigs" in lim for lim in batch.limitations)

    payload = json.loads(batch.report_json_path.read_text(encoding="utf-8"))
    assert payload["metadata"]["reference_region"] == "multi-chromosome (3 chromosomes: chr1, chr2, chrM)"
    assert payload["validation_report"]["unsupported_reference_contigs"] == ["NW_003315950.1"]
