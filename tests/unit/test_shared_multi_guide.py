"""Correctness, parity, boundary, cancellation, memory, and checkpoint tests for shared multi-guide scanning."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import openpyxl
import pytest

from geneweaver.alignment.cpu_aligner import CPUAligner
from geneweaver.alignment.multi_guide_aligner import MultiGuideChunkAligner
from geneweaver.alignment.reverse_complement import reverse_complement
from geneweaver.evaluation.batch_runner import run_batch_changeseq_evaluation
from geneweaver.evaluation.changeseq_loader import DEFAULT_TABLE3_SHEET
from geneweaver.pipeline.cpu_pipeline import CPUPipeline, PipelineConfig
from geneweaver.pipeline.shared_pipeline import (
    SharedMultiGuidePipeline,
    SharedScanCancelledError,
)
from geneweaver.result_manager.exporter import ResultExporter
from geneweaver.scoring.pam_evaluator import NucleaseConfig, PAMLocation, PAMPattern


def _assert_pipeline_results_exact_parity(
    ref_res: Any,
    shared_res: Any,
    fasta_records: Dict[str, Any],
) -> None:
    """Verifies bit-for-bit equality of coordinates, strands, sequences, mismatches, PAM, scores, and ranking."""
    assert len(ref_res.hits) == len(shared_res.hits)
    assert shared_res.statistics.raw_candidates_detected == ref_res.statistics.raw_candidates_detected
    assert shared_res.statistics.pam_compatible_candidates == ref_res.statistics.pam_compatible_candidates
    assert shared_res.statistics.pam_incompatible_candidates == ref_res.statistics.pam_incompatible_candidates
    assert shared_res.statistics.total_scored_candidates == ref_res.statistics.total_scored_candidates
    assert shared_res.statistics.retained_candidates == ref_res.statistics.retained_candidates
    assert shared_res.statistics.mismatch_distribution == ref_res.statistics.mismatch_distribution
    assert shared_res.statistics.total_windows_evaluated == ref_res.statistics.total_windows_evaluated
    assert shared_res.statistics.total_chunks == ref_res.statistics.total_chunks
    assert shared_res.statistics.total_base_pairs == ref_res.statistics.total_base_pairs

    ref_rows = ResultExporter._generate_rows(ref_res.ranking_result, fasta_records=fasta_records)
    shared_rows = ResultExporter._generate_rows(shared_res.ranking_result, fasta_records=fasta_records)
    assert len(shared_rows) == len(ref_rows)
    for r_ref, r_sh in zip(ref_rows, shared_rows):
        assert r_sh == r_ref


def _build_multi_chrom_boundary_fasta(tmp_path: Path) -> Path:
    """Creates a multi-chromosome FASTA exercising chunk boundaries, reverse strand, and IUPAC 'N'."""
    g1 = "GTCACCAATCCTGTCCCTAG"
    g2 = "GAGTCCGAGCAGAAGAAGAA"

    # Chunk size = 120, halo = 22 -> chunk 0 core [0, 120), chunk 1 core [120, 240)
    seq1 = ["A"] * 300
    # 1) Forward exact match inside chunk 0 core: [15, 38)
    seq1[15:38] = list(g1 + "TGG")
    # 2) Forward 1-mm straddling chunk boundary at core_end - 1 = 119 -> [119, 142)
    seq1[119:142] = list("A" + g1[1:] + "AGG")
    # 3) Reverse 2-mm straddling chunk 1 boundary at [235, 258) -> starts inside core 1 (235 < 240)
    seq1[235:258] = list(reverse_complement("CC" + g1[2:] + "CGG"))
    # 4) Reverse 0-mm g2 with ambiguous 'N' in PAM (must be excluded when allow_ambiguity=True!)
    seq1[60:83] = list("T" * 3 + reverse_complement(g2) + "")
    seq1[60:63] = list("CCN")  # RC -> NGG PAM!
    seq1[63:83] = list(reverse_complement(g2))
    # 5) Forward g2 clean NAG PAM at [180, 203)
    seq1[180:203] = list(g2 + "AAG")
    # 6) Ambiguous N inside protospacer at [270, 293)
    seq1[270:293] = list(g1[:10] + "N" + g1[11:] + "TGG")

    # Second chromosome: sliced header with genomic offset, both strands
    seq2 = ["C"] * 220
    seq2[20:43] = list(reverse_complement(g1 + "GGG"))
    seq2[130:153] = list("TTT" + g2[3:] + "TGG")

    fasta_path = tmp_path / "shared_test_multichrom.fa"
    fasta_path.write_text(
        ">NC_000001.11 whole chr1\n"
        + "".join(seq1)
        + "\n>NC_000002.12:1001-1220 sliced chr2\n"
        + "".join(seq2)
        + "\n",
        encoding="utf-8",
    )
    return fasta_path


@pytest.mark.parametrize("use_numba", [True, False])
def test_shared_pipeline_exact_parity_across_strands_boundaries_and_duplicates(
    tmp_path: Path,
    use_numba: bool,
) -> None:
    fasta_path = _build_multi_chrom_boundary_fasta(tmp_path)
    g1 = "GTCACCAATCCTGTCCCTAG"
    g2 = "GAGTCCGAGCAGAAGAAGAA"
    g_empty = "ACGTACGTACGTACGTACGT"  # 0 matches against poly-A / poly-C backgrounds

    custom_nuclease = NucleaseConfig(
        name="SpCas9-Custom",
        canonical_motif="NGG",
        alternate_motifs=(
            PAMPattern("NAG", is_canonical=False, cleavage_multiplier=0.25, name="Non-canonical NAG"),
        ),
        pam_location=PAMLocation.THREE_PRIME,
        protospacer_length=20,
    )

    # Include duplicate guide sequences with distinct guide_ids & isolated settings,
    # forward-only vs dual-strand, mixed thresholds, experimental positional scoring, and empty-hit guide.
    guide_configs = {
        "g1_strict": PipelineConfig(
            fasta_path=fasta_path,
            guide_sequence=g1,
            nuclease=custom_nuclease,
            max_mismatches=4,
            max_seed_mismatches=2,
            canonical_pam_only=True,
            filter_incompatible_pam=True,
            chunk_size=120,
            halo_size=22,
            batch_size=64,
        ),
        "g1_dup_relaxed": PipelineConfig(
            fasta_path=fasta_path,
            guide_sequence=g1,
            nuclease=custom_nuclease,
            max_mismatches=6,
            max_seed_mismatches=4,
            scoring_model="experimental_positional",
            search_reverse_strand=True,
            target_chromosome="NC_000001.11",
            target_start=16,
            chunk_size=120,
            halo_size=22,
            batch_size=64,
            top_k=5,
        ),
        "g2_fwd_only": PipelineConfig(
            fasta_path=fasta_path,
            guide_sequence=g2 + "AGG",
            max_mismatches=5,
            max_seed_mismatches=3,
            search_reverse_strand=False,
            chunk_size=120,
            halo_size=22,
            batch_size=64,
        ),
        "g_empty": PipelineConfig(
            fasta_path=fasta_path,
            guide_sequence=g_empty,
            max_mismatches=2,
            max_seed_mismatches=1,
            chunk_size=120,
            halo_size=22,
            batch_size=64,
        ),
    }

    cpu_pipeline = CPUPipeline()
    ref_results = {gid: cpu_pipeline.run(cfg) for gid, cfg in guide_configs.items()}

    shared_pipeline = SharedMultiGuidePipeline(use_numba=use_numba)
    shared_bundle = shared_pipeline.run(guide_configs=guide_configs)

    assert shared_bundle.telemetry.fasta_read_count == 1
    assert shared_bundle.telemetry.guides_requested == 4
    assert shared_bundle.telemetry.guides_succeeded == 4
    assert shared_bundle.telemetry.guides_failed == 0
    assert len(shared_bundle.errors_by_guide) == 0
    assert len(shared_bundle.results_by_guide["g_empty"].hits) == 0

    for gid in guide_configs:
        _assert_pipeline_results_exact_parity(
            ref_results[gid],
            shared_bundle.results_by_guide[gid],
            fasta_records=shared_bundle.fasta_records,
        )

    # Duplicate guides retained distinct isolated outputs (top_k=5 vs unfiltered)
    assert len(shared_bundle.results_by_guide["g1_dup_relaxed"].hits) <= 5
    assert shared_bundle.results_by_guide["g1_strict"].config.scoring_model == "hsu_zhang"
    assert shared_bundle.results_by_guide["g1_dup_relaxed"].config.scoring_model == "experimental_positional"
    assert shared_bundle.results_by_guide["g1_dup_relaxed"].statistics.on_target_candidates == 1


def test_shared_pipeline_tracks_fasta_read_count_memory_batching_and_errors(tmp_path: Path) -> None:
    fasta_path = _build_multi_chrom_boundary_fasta(tmp_path)
    g1 = "GTCACCAATCCTGTCCCTAG"
    g2 = "GAGTCCGAGCAGAAGAAGAA"

    # Mixed valid guides + 1 invalid guide (length error) + 1 strict ambiguity=False guide
    configs = [
        ("g1", PipelineConfig(fasta_path=fasta_path, guide_sequence=g1, chunk_size=120, halo_size=22)),
        ("bad_len", PipelineConfig(fasta_path=fasta_path, guide_sequence="ACGT", chunk_size=120, halo_size=22)),
        ("g2", PipelineConfig(fasta_path=fasta_path, guide_sequence=g2, chunk_size=120, halo_size=22)),
        ("g3_dup", PipelineConfig(fasta_path=fasta_path, guide_sequence=g1, chunk_size=120, halo_size=22)),
        (
            "g4_no_ambig",
            PipelineConfig(
                fasta_path=fasta_path,
                guide_sequence=g2,
                allow_ambiguity=False,
                chunk_size=120,
                halo_size=22,
            ),
        ),
    ]

    # guide_batch_size=2 bounds active guides per FASTA pass
    res = SharedMultiGuidePipeline().run(configs, guide_batch_size=2, fail_fast=False)
    assert res.telemetry.guides_requested == 5
    assert res.telemetry.guides_succeeded == 3
    assert res.telemetry.guides_failed == 2
    assert "bad_len" in res.errors_by_guide
    assert "g4_no_ambig" in res.errors_by_guide
    assert set(res.results_by_guide.keys()) == {"g1", "g2", "g3_dup"}
    # Group 1 ([g1, bad_len] -> 1 active guide) + Group 2 ([g2, g3_dup]) + Group 3 ([g4_no_ambig]) = 3 passes
    assert res.telemetry.fasta_read_count == 3
    assert res.telemetry.peak_memory_mb >= 0.0


def test_shared_pipeline_cooperative_cancellation(tmp_path: Path) -> None:
    fasta_path = _build_multi_chrom_boundary_fasta(tmp_path)
    g1 = "GTCACCAATCCTGTCCCTAG"
    g2 = "GAGTCCGAGCAGAAGAAGAA"

    checks = {"n": 0}

    def _cancel_after_first_chunk() -> bool:
        checks["n"] += 1
        return checks["n"] >= 3

    configs = {
        "g1": PipelineConfig(fasta_path=fasta_path, guide_sequence=g1, chunk_size=120, halo_size=22),
        "g2": PipelineConfig(fasta_path=fasta_path, guide_sequence=g2, chunk_size=120, halo_size=22),
    }

    with pytest.raises(SharedScanCancelledError):
        SharedMultiGuidePipeline().run(configs, cancel_check=_cancel_after_first_chunk)


def test_batch_runner_shared_scan_parity_and_checkpoint_recovery(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from geneweaver.genomic_parser.fasta_reader import FastaReader

    spacer_g1 = "GTCACCAATCCTGTCCCTAG"
    spacer_g2 = "GAGTCCGAGCAGAAGAAGAA"
    spacer_g3 = "GGGTGGGGGGAGTTTGCTCC"

    seq1 = ["A"] * 260
    seq1[30:53] = list(spacer_g1 + "TGG")
    seq1[150:173] = list(reverse_complement(spacer_g2 + "AGG"))
    seq2 = ["C"] * 220
    seq2[40:63] = list("AGT" + spacer_g3[3:] + "CGG")

    fasta_path = tmp_path / "batch_shared.fa"
    fasta_path.write_text(
        ">chr1\n"
        + "".join(seq1)
        + "\n>NC_000002.12\n"
        + "".join(seq2)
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
    ws.append(["chr1", 30, 53, "AAVS1_site_01", 400, "+", spacer_g1 + "TGG", None, "chr1:31-53:+", 0, spacer_g1 + "NGG"])
    ws.append(["chr1", 150, 173, "EMX1", 250, "-", spacer_g2 + "AGG", None, "chr1:151-173:-", 0, spacer_g2 + "NGG"])
    ws.append(["chr2", 40, 63, "LAG3_site_6", 120, "+", "AGT" + spacer_g3[3:] + "CGG", None, "chr2:41-63:+", 3, spacer_g3 + "NGG"])
    xlsx_path = tmp_path / "batch_shared.xlsx"
    wb.save(xlsx_path)

    # Track FastaReader.stream_record_streams invocations across shared vs per-guide
    open_calls = {"n": 0}
    orig_stream = FastaReader.stream_record_streams

    def _counting_stream(self: FastaReader, segment_size: int = 65_536):
        open_calls["n"] += 1
        return orig_stream(self, segment_size=segment_size)

    monkeypatch.setattr(FastaReader, "stream_record_streams", _counting_stream)

    baseline = run_batch_changeseq_evaluation(
        xlsx_path=xlsx_path,
        reference_fasta=fasta_path,
        chunk_size=120,
        halo_size=22,
        batch_size=64,
        use_shared_scan=False,
    )
    per_guide_streams = open_calls["n"]

    open_calls["n"] = 0
    ckpt = tmp_path / "shared_ckpt.jsonl"
    shared = run_batch_changeseq_evaluation(
        xlsx_path=xlsx_path,
        reference_fasta=fasta_path,
        chunk_size=120,
        halo_size=22,
        batch_size=64,
        checkpoint_path=ckpt,
        resume=True,
        use_shared_scan=True,
    )
    shared_streams = open_calls["n"]

    # Shared scan must read FASTA fewer times than per-guide (only 1 scan instead of 3 guides)
    # Note: load_changeseq_table3 (1) + validate_changeseq_dataset (1) + _extract_lightweight_fasta_metadata (1) = 3 setup reads,
    # plus 1 shared scan (total 4) vs 3 setup reads + 3 per-guide scans (total 6)
    assert shared_streams == per_guide_streams - 2
    assert shared.shared_scan_telemetry is not None
    assert shared.shared_scan_telemetry["fasta_read_count"] == 1
    assert shared.guides_succeeded == 3
    assert shared.strict_report.recoverable_count == baseline.strict_report.recoverable_count == 3
    assert shared.strict_report.recovered_count == baseline.strict_report.recovered_count == 3
    assert shared.relaxed_report.recovered_count == baseline.relaxed_report.recovered_count == 3
    assert shared.strict_comparison.matched_pairs == baseline.strict_comparison.matched_pairs
    assert shared.relaxed_comparison.matched_pairs == baseline.relaxed_comparison.matched_pairs

    # Simulate partial checkpoint recovery: keep first 2 lines of ckpt and resume 3rd guide via shared scan
    ckpt_lines = ckpt.read_text(encoding="utf-8").strip().splitlines()
    assert len(ckpt_lines) == 3
    ckpt.write_text("\n".join(ckpt_lines[:2]) + "\n", encoding="utf-8")

    open_calls["n"] = 0
    resumed = run_batch_changeseq_evaluation(
        xlsx_path=xlsx_path,
        reference_fasta=fasta_path,
        chunk_size=120,
        halo_size=22,
        batch_size=64,
        checkpoint_path=ckpt,
        resume=True,
        use_shared_scan=True,
    )
    assert resumed.guides_succeeded == 3
    assert resumed.shared_scan_telemetry is not None
    assert resumed.shared_scan_telemetry["guides_requested"] == 1
    assert resumed.strict_comparison.matched_pairs == baseline.strict_comparison.matched_pairs
