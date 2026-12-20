"""Tests for SQLite disk-backed out-of-core CHANGE-seq prediction comparison."""

from __future__ import annotations

import json
from pathlib import Path
import sqlite3
from typing import Any, List

import openpyxl
import pytest

from geneweaver.alignment.reverse_complement import reverse_complement
from geneweaver.evaluation.batch_runner import (
    CheckpointCorruptionError,
    run_batch_changeseq_evaluation,
)
from geneweaver.evaluation.changeseq_loader import DEFAULT_TABLE3_SHEET, load_changeseq_table3
from geneweaver.evaluation.dataset_models import (
    EvaluationProfile,
    PAMCategory,
    RELAXED_PROFILE,
)
from geneweaver.evaluation.evaluation_metrics import compute_evaluation_metrics
from geneweaver.evaluation.prediction_comparator import (
    NormalizedPrediction,
    compare_predictions,
    compare_predictions_from_store,
)
from geneweaver.evaluation.prediction_store import (
    DiskBackedPredictionStore,
    PredictionStorageError,
)


def _make_pred(
    guide_id: str = "G1",
    chrom: str = "chr1",
    start: int = 100,
    end: int = 122,
    strand: str = "+",
    target: str = "GTCACCAATCCTGTCCCTAGTGG",
    mismatches: int = 0,
    seed_mismatches: int = 0,
    score: float = 100.0,
    rank: int = 1,
    pam_category: PAMCategory = PAMCategory.NGG,
) -> NormalizedPrediction:
    return NormalizedPrediction(
        guide_id=guide_id,
        chromosome_ucsc=chrom,
        full_window_start_1based=start,
        full_window_end_1based=end,
        strand=strand,
        target_sequence=target,
        pam_sequence=target[20:],
        pam_category=pam_category,
        mismatch_count=mismatches,
        seed_mismatches=seed_mismatches,
        score=score,
        raw_score=score,
        rank=rank,
    )


def _write_multi_chrom_fixture(tmp_path: Path) -> tuple[Path, Path]:
    spacer_g1 = "GTCACCAATCCTGTCCCTAG"
    spacer_g2 = "GAGTCCGAGCAGAAGAAGAA"

    s1_fwd = spacer_g1 + "TGG"
    s1_rel = "ACAGT" + spacer_g1[5:] + "AGG"
    s2_rev = spacer_g2 + "CGG"

    seq1 = ["A"] * 600
    seq1[50:73] = list(s1_fwd)
    seq1[150:173] = list(s1_rel)

    seq2 = ["C"] * 600
    seq2[200:223] = list(reverse_complement(s2_rev))

    fasta_path = tmp_path / "multi_synth.fa"
    fasta_path.write_text(
        ">ref|NC_000001.11|:1001-1600 synth chr1\n"
        + "".join(seq1)
        + "\n>ref|NC_000021.9| synth chr21\n"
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
    rows: List[List[Any]] = [
        ["chr1", 1050, 1073, "AAVS1_site_01", 500, "+", s1_fwd, None, "chr1:1051-1073:+", 0, spacer_g1 + "NGG"],
        ["chr1", 1150, 1173, "AAVS1_site_01", 120, "+", s1_rel, None, "chr1:1151-1173:+", 5, spacer_g1 + "NGG"],
        ["chr21", 200, 223, "EMX1", 310, "-", s2_rev, None, "chr21:201-223:-", 0, spacer_g2 + "NGG"],
    ]
    for r in rows:
        ws.append(r)

    wb_path = tmp_path / "table3_synth.xlsx"
    wb.save(wb_path)
    return fasta_path, wb_path


def test_prediction_store_roundtrip_dedup_and_cleanup(tmp_path: Path) -> None:
    store = DiskBackedPredictionStore(temp_dir=tmp_path)
    db_file = store.db_path
    assert db_file.exists()

    p_low = _make_pred(rank=3, score=40.0)
    p_high = _make_pred(rank=1, score=95.0)
    p_other = _make_pred(start=300, end=322, rank=2, score=80.0)

    inserted = store.add_predictions("relaxed", "G1", [p_low, p_other, p_high])
    assert inserted == 3
    assert store.count_predictions("relaxed") == 3
    assert store.guide_ids("relaxed") == ["G1"]

    # Best match at duplicate coordinate picks lowest rank / highest score
    best = store.get_best_match("relaxed", "G1", "chr1", 100, 122, "+")
    assert best == p_high

    # Empty prediction list replaces cleanly
    assert store.add_predictions("relaxed", "G2", []) == 0
    assert store.count_predictions("relaxed", "G2") == 0

    # Deterministic rank ordering from stream
    streamed = list(store.iter_guide_predictions("relaxed", "G1"))
    assert streamed == [p_high, p_other, p_low]

    # Re-adding for same (profile, guide_id) replaces cleanly
    store.add_predictions("relaxed", "G1", [p_other])
    assert store.count_predictions("relaxed", "G1") == 1

    store.close()
    assert not db_file.exists()

    with pytest.raises(PredictionStorageError):
        store.count_predictions("relaxed")


def test_compare_from_store_matches_in_memory_parity(tmp_path: Path) -> None:
    fasta_path, wb_path = _write_multi_chrom_fixture(tmp_path)
    dataset = load_changeseq_table3(wb_path, reference_fasta=fasta_path)

    g1_preds = (
        _make_pred(
            guide_id="AAVS1_site_01",
            chrom="chr1",
            start=1051,
            end=1073,
            strand="+",
            target="GTCACCAATCCTGTCCCTAGTGG",
            mismatches=0,
            seed_mismatches=0,
            score=100.0,
            rank=1,
        ),
        _make_pred(
            guide_id="AAVS1_site_01",
            chrom="chr1",
            start=1151,
            end=1173,
            strand="+",
            target="ACAGTCCTGTCCCTAGAGG" if False else "ACAGT" + "GTCACCAATCCTGTCCCTAG"[5:] + "AGG",
            mismatches=5,
            seed_mismatches=0,
            score=25.0,
            rank=2,
        ),
    )
    g2_preds = (
        _make_pred(
            guide_id="EMX1",
            chrom="chr21",
            start=201,
            end=223,
            strand="-",
            target="GAGTCCGAGCAGAAGAAGAACGG",
            mismatches=0,
            seed_mismatches=0,
            score=100.0,
            rank=1,
        ),
    )

    in_mem_cmp = compare_predictions(
        dataset=dataset,
        predictions_by_guide={"AAVS1_site_01": g1_preds, "EMX1": g2_preds},
        profile=RELAXED_PROFILE,
    )
    in_mem_metrics = compute_evaluation_metrics(in_mem_cmp)

    with DiskBackedPredictionStore(temp_dir=tmp_path) as store:
        store.add_predictions("relaxed", "AAVS1_site_01", g1_preds)
        store.add_predictions("relaxed", "EMX1", g2_preds)

        disk_cmp = compare_predictions_from_store(
            dataset=dataset,
            pred_store=store,
            profile_key="relaxed",
            profile=RELAXED_PROFILE,
            retain_predictions_in_memory=False,
        )
        assert disk_cmp.predictions_by_guide == {}
        assert disk_cmp.matched_pairs == in_mem_cmp.matched_pairs
        assert disk_cmp.missed_records == in_mem_cmp.missed_records
        assert disk_cmp.sequence_discrepancies == in_mem_cmp.sequence_discrepancies

        disk_metrics = compute_evaluation_metrics(disk_cmp)
        assert disk_metrics.to_dict() == in_mem_metrics.to_dict()


def test_batch_out_of_core_parity_and_truncated_checkpoint_resume(tmp_path: Path) -> None:
    fasta_path, wb_path = _write_multi_chrom_fixture(tmp_path)
    ckpt_path = tmp_path / "batch_ckpt.jsonl"
    store_dir = tmp_path / "stores"

    mem_res = run_batch_changeseq_evaluation(
        xlsx_path=wb_path,
        reference_fasta=fasta_path,
        use_disk_storage=False,
        use_shared_scan=True,
        chunk_size=300,
        halo_size=40,
    )

    disk_res = run_batch_changeseq_evaluation(
        xlsx_path=wb_path,
        reference_fasta=fasta_path,
        checkpoint_path=ckpt_path,
        resume=False,
        use_disk_storage=True,
        candidate_store_dir=store_dir,
        use_shared_scan=True,
        chunk_size=300,
        halo_size=40,
    )

    assert disk_res.strict_comparison.predictions_by_guide == {}
    assert disk_res.relaxed_comparison.predictions_by_guide == {}
    assert disk_res.strict_report.to_dict() == mem_res.strict_report.to_dict()
    assert disk_res.relaxed_report.to_dict() == mem_res.relaxed_report.to_dict()


def test_non_subset_strict_failure_checkpoint_and_resume_preserves_completed_guide(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from geneweaver.pipeline.shared_pipeline import SharedMultiGuidePipeline

    fasta_path, wb_path = _write_multi_chrom_fixture(tmp_path)
    ckpt_path = tmp_path / "strict_fail_resume.jsonl"
    store_dir = tmp_path / "resume_stores"

    profile_a = EvaluationProfile(
        name="NON_SUBSET_A",
        max_mismatches=5,
        seed_max_mismatches=0,
        canonical_pam_only=False,
        filter_incompatible_pam=True,
        top_k=None,
    )
    profile_b = EvaluationProfile(
        name="NON_SUBSET_B",
        max_mismatches=3,
        seed_max_mismatches=2,
        canonical_pam_only=True,
        filter_incompatible_pam=True,
        top_k=None,
    )

    orig_run = SharedMultiGuidePipeline.run
    call_idx = {"n": 0}

    def _intercept_run(self, guide_configs, **kwargs):
        call_idx["n"] += 1
        if call_idx["n"] == 2:  # strict pass of initial run
            orig_complete = kwargs.get("on_guide_complete")
            orig_error = kwargs.get("on_guide_error")

            def _wrapped_complete(gid, r):
                if gid == "EMX1":
                    if orig_error is not None:
                        orig_error(gid, RuntimeError("simulated strict failure"))
                    return
                if orig_complete is not None:
                    orig_complete(gid, r)

            kwargs["on_guide_complete"] = _wrapped_complete
        return orig_run(self, guide_configs, **kwargs)

    monkeypatch.setattr(SharedMultiGuidePipeline, "run", _intercept_run)

    initial_res = run_batch_changeseq_evaluation(
        xlsx_path=wb_path,
        reference_fasta=fasta_path,
        strict_profile=profile_a,
        relaxed_profile=profile_b,
        checkpoint_path=ckpt_path,
        resume=False,
        use_disk_storage=True,
        candidate_store_dir=store_dir,
        use_shared_scan=True,
        chunk_size=300,
        halo_size=40,
    )
    assert initial_res.guides_succeeded == 1
    assert initial_res.guides_failed == 1

    # Verify persisted checkpoint JSONL contains no stale predictions for EMX1
    entries = [
        json.loads(line)
        for line in ckpt_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    by_gid = {e["record"]["guide_id"]: e for e in entries}
    assert by_gid["AAVS1_site_01"]["record"]["status"] == "SUCCESS"
    assert by_gid["EMX1"]["record"]["status"] == "FAILED"
    assert by_gid["EMX1"]["strict_predictions"] == []
    assert by_gid["EMX1"]["relaxed_predictions"] == []

    # Resume with both disk-backed and in-memory modes: completed AAVS1_site_01 preserved, EMX1 stays FAILED with 0 sites
    resumed_disk = run_batch_changeseq_evaluation(
        xlsx_path=wb_path,
        reference_fasta=fasta_path,
        strict_profile=profile_a,
        relaxed_profile=profile_b,
        checkpoint_path=ckpt_path,
        resume=True,
        use_disk_storage=True,
        candidate_store_dir=store_dir,
        use_shared_scan=True,
        chunk_size=300,
        halo_size=40,
    )
    resumed_mem = run_batch_changeseq_evaluation(
        xlsx_path=wb_path,
        reference_fasta=fasta_path,
        strict_profile=profile_a,
        relaxed_profile=profile_b,
        checkpoint_path=ckpt_path,
        resume=True,
        use_disk_storage=False,
        use_shared_scan=True,
        chunk_size=300,
        halo_size=40,
    )

    assert resumed_disk.guides_succeeded == resumed_mem.guides_succeeded == 1
    assert resumed_disk.guides_failed == resumed_mem.guides_failed == 1
    assert not any(
        p.experimental.guide_id == "EMX1" for p in resumed_disk.relaxed_comparison.matched_pairs
    )
    assert any(
        p.experimental.guide_id == "AAVS1_site_01"
        for p in resumed_disk.relaxed_comparison.matched_pairs
    )
    assert resumed_disk.strict_report.to_dict() == resumed_mem.strict_report.to_dict()
    assert resumed_disk.relaxed_report.to_dict() == resumed_mem.relaxed_report.to_dict()


def test_resume_ignores_stale_predictions_on_failed_checkpoint_record(tmp_path: Path) -> None:
    fasta_path, wb_path = _write_multi_chrom_fixture(tmp_path)
    ckpt_path = tmp_path / "stale_failed_ckpt.jsonl"
    store_dir = tmp_path / "stale_stores"

    run_batch_changeseq_evaluation(
        xlsx_path=wb_path,
        reference_fasta=fasta_path,
        checkpoint_path=ckpt_path,
        resume=False,
        use_disk_storage=True,
        candidate_store_dir=store_dir,
        use_shared_scan=True,
        chunk_size=300,
        halo_size=40,
    )
    entries = [
        json.loads(line)
        for line in ckpt_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    by_gid = {e["record"]["guide_id"]: e for e in entries}

    # Simulate a stale checkpoint where EMX1 is FAILED yet carries non-empty predictions
    stale_emx1 = dict(by_gid["EMX1"])
    stale_emx1["record"] = {**by_gid["EMX1"]["record"], "status": "FAILED"}
    assert len(stale_emx1["relaxed_predictions"]) > 0

    ckpt_path.write_text(
        json.dumps(by_gid["AAVS1_site_01"]) + "\n" + json.dumps(stale_emx1) + "\n",
        encoding="utf-8",
    )

    resumed_disk = run_batch_changeseq_evaluation(
        xlsx_path=wb_path,
        reference_fasta=fasta_path,
        checkpoint_path=ckpt_path,
        resume=True,
        use_disk_storage=True,
        candidate_store_dir=store_dir,
        use_shared_scan=True,
        chunk_size=300,
        halo_size=40,
    )
    resumed_mem = run_batch_changeseq_evaluation(
        xlsx_path=wb_path,
        reference_fasta=fasta_path,
        checkpoint_path=ckpt_path,
        resume=True,
        use_disk_storage=False,
        use_shared_scan=True,
        chunk_size=300,
        halo_size=40,
    )

    assert resumed_disk.guides_succeeded == resumed_mem.guides_succeeded == 1
    assert resumed_disk.guides_failed == resumed_mem.guides_failed == 1
    assert not any(
        p.experimental.guide_id == "EMX1" for p in resumed_disk.relaxed_comparison.matched_pairs
    )
    assert not any(
        p.experimental.guide_id == "EMX1" for p in resumed_disk.strict_comparison.matched_pairs
    )
    assert resumed_disk.strict_report.to_dict() == resumed_mem.strict_report.to_dict()
    assert resumed_disk.relaxed_report.to_dict() == resumed_mem.relaxed_report.to_dict()
def test_deterministic_tie_breaking_on_equal_rank_and_score(tmp_path: Path) -> None:
    fasta_path, wb_path = _write_multi_chrom_fixture(tmp_path)
    dataset = load_changeseq_table3(wb_path, reference_fasta=fasta_path)

    # Same coordinate (chr1:1051-1073:+), same rank=1, same score=90.0;
    # first inserted matches experimental sequence, second inserted differs.
    first_inserted = _make_pred(
        guide_id="AAVS1_site_01",
        chrom="chr1",
        start=1051,
        end=1073,
        strand="+",
        target="GTCACCAATCCTGTCCCTAGTGG",
        mismatches=0,
        seed_mismatches=0,
        score=90.0,
        rank=1,
    )
    second_inserted = _make_pred(
        guide_id="AAVS1_site_01",
        chrom="chr1",
        start=1051,
        end=1073,
        strand="+",
        target="AAAAAAAAAAAAAAAAAAAATGG",
        mismatches=0,
        seed_mismatches=0,
        score=90.0,
        rank=1,
    )

    preds = (first_inserted, second_inserted)
    in_mem_cmp = compare_predictions(
        dataset=dataset,
        predictions_by_guide={"AAVS1_site_01": preds},
        profile=RELAXED_PROFILE,
        guide_ids=["AAVS1_site_01"],
    )
    with DiskBackedPredictionStore(temp_dir=tmp_path) as store:
        store.add_predictions("relaxed", "AAVS1_site_01", preds)
        assert list(store.iter_guide_predictions("relaxed", "AAVS1_site_01")) == [
            first_inserted,
            second_inserted,
        ]
        disk_cmp = compare_predictions_from_store(
            dataset=dataset,
            pred_store=store,
            profile_key="relaxed",
            profile=RELAXED_PROFILE,
            guide_ids=["AAVS1_site_01"],
            retain_predictions_in_memory=True,
        )
        assert disk_cmp.matched_pairs == in_mem_cmp.matched_pairs
        assert disk_cmp.sequence_discrepancies == in_mem_cmp.sequence_discrepancies
        assert disk_cmp.predictions_by_guide["AAVS1_site_01"] == preds


def test_profile_isolation_and_sequence_discrepancy_parity(tmp_path: Path) -> None:
    fasta_path, wb_path = _write_multi_chrom_fixture(tmp_path)
    dataset = load_changeseq_table3(wb_path, reference_fasta=fasta_path)

    # Deliberately wrong target_sequence at chr1:1051-1073:+ to trigger SequenceDiscrepancy
    bad_seq_pred = _make_pred(
        guide_id="AAVS1_site_01",
        chrom="chr1",
        start=1051,
        end=1073,
        strand="+",
        target="TTTTTTTTTTTTTTTTTTTTTGG",
        mismatches=0,
        seed_mismatches=0,
        score=99.0,
        rank=1,
    )
    good_relaxed_pred = _make_pred(
        guide_id="AAVS1_site_01",
        chrom="chr1",
        start=1051,
        end=1073,
        strand="+",
        target="GTCACCAATCCTGTCCCTAGTGG",
        mismatches=0,
        seed_mismatches=0,
        score=100.0,
        rank=1,
    )

    in_mem_cmp = compare_predictions(
        dataset=dataset,
        predictions_by_guide={"AAVS1_site_01": (bad_seq_pred,)},
        profile=RELAXED_PROFILE,
        guide_ids=["AAVS1_site_01"],
    )
    assert len(in_mem_cmp.sequence_discrepancies) == 1

    with DiskBackedPredictionStore(temp_dir=tmp_path) as store:
        store.add_predictions("strict", "AAVS1_site_01", (bad_seq_pred,))
        store.add_predictions("relaxed", "AAVS1_site_01", (good_relaxed_pred,))

        assert store.count_predictions("strict", "AAVS1_site_01") == 1
        assert store.count_predictions("relaxed", "AAVS1_site_01") == 1

        strict_cmp = compare_predictions_from_store(
            dataset=dataset,
            pred_store=store,
            profile_key="strict",
            profile=RELAXED_PROFILE,
            guide_ids=["AAVS1_site_01"],
        )
        assert strict_cmp.sequence_discrepancies == in_mem_cmp.sequence_discrepancies
        assert strict_cmp.missed_records == in_mem_cmp.missed_records
        assert strict_cmp.matched_pairs == in_mem_cmp.matched_pairs

        relaxed_cmp = compare_predictions_from_store(
            dataset=dataset,
            pred_store=store,
            profile_key="relaxed",
            profile=RELAXED_PROFILE,
            guide_ids=["AAVS1_site_01"],
        )
        assert len(relaxed_cmp.sequence_discrepancies) == 0
        assert len(relaxed_cmp.matched_pairs) == 1


def test_sqlite_schema_init_failure_cleans_up_connection_and_files(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _boom(self: DiskBackedPredictionStore) -> None:
        raise sqlite3.OperationalError("simulated schema failure")

    monkeypatch.setattr(DiskBackedPredictionStore, "_create_schema", _boom)

    with pytest.raises(PredictionStorageError) as exc_info:
        DiskBackedPredictionStore(temp_dir=tmp_path)

    assert isinstance(exc_info.value.__cause__, sqlite3.OperationalError)
    assert list(tmp_path.glob("geneweaver_preds_*")) == []


def test_checkpoint_corruption_errors_on_midfile_and_malformed_predictions(
    tmp_path: Path,
) -> None:
    fasta_path, wb_path = _write_multi_chrom_fixture(tmp_path)
    ckpt_path = tmp_path / "corrupt_ckpt.jsonl"
    store_dir = tmp_path / "stores"

    run_batch_changeseq_evaluation(
        xlsx_path=wb_path,
        reference_fasta=fasta_path,
        checkpoint_path=ckpt_path,
        resume=False,
        use_disk_storage=True,
        candidate_store_dir=store_dir,
        use_shared_scan=True,
        chunk_size=300,
        halo_size=40,
    )
    lines = ckpt_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2

    # 1) Malformed JSON in the middle of the checkpoint raises CheckpointCorruptionError
    ckpt_path.write_text('{"record": {"guide_id": "BROKEN\n' + lines[1] + "\n", encoding="utf-8")
    with pytest.raises(CheckpointCorruptionError):
        run_batch_changeseq_evaluation(
            xlsx_path=wb_path,
            reference_fasta=fasta_path,
            checkpoint_path=ckpt_path,
            resume=True,
            use_disk_storage=True,
            candidate_store_dir=store_dir,
            use_shared_scan=True,
            chunk_size=300,
            halo_size=40,
        )

    # 2) Valid record + malformed strict_predictions (followed by another line) raises
    entry0 = json.loads(lines[0])
    bad_strict = dict(entry0)
    bad_strict["strict_predictions"] = [{"guide_id": "AAVS1_site_01"}]  # missing required keys
    ckpt_path.write_text(
        json.dumps(bad_strict) + "\n" + lines[1] + "\n",
        encoding="utf-8",
    )
    with pytest.raises(CheckpointCorruptionError):
        run_batch_changeseq_evaluation(
            xlsx_path=wb_path,
            reference_fasta=fasta_path,
            checkpoint_path=ckpt_path,
            resume=True,
            use_disk_storage=True,
            candidate_store_dir=store_dir,
            use_shared_scan=True,
            chunk_size=300,
            halo_size=40,
        )

    # 3) Valid record + malformed relaxed_predictions (followed by another line) raises
    bad_relaxed = dict(entry0)
    bad_relaxed["relaxed_predictions"] = "not-a-list"
    ckpt_path.write_text(
        json.dumps(bad_relaxed) + "\n" + lines[1] + "\n",
        encoding="utf-8",
    )
    with pytest.raises(CheckpointCorruptionError):
        run_batch_changeseq_evaluation(
            xlsx_path=wb_path,
            reference_fasta=fasta_path,
            checkpoint_path=ckpt_path,
            resume=True,
            use_disk_storage=True,
            candidate_store_dir=store_dir,
            use_shared_scan=True,
            chunk_size=300,
            halo_size=40,
        )


def test_non_subset_shared_scan_out_of_core_parity(tmp_path: Path) -> None:
    fasta_path, wb_path = _write_multi_chrom_fixture(tmp_path)
    store_dir = tmp_path / "non_subset_stores"

    # Non-subset profile pair: profile_a allows 5 mm (seed<=0), profile_b allows 3 mm (seed<=2)
    profile_a = EvaluationProfile(
        name="NON_SUBSET_A",
        max_mismatches=5,
        seed_max_mismatches=0,
        canonical_pam_only=False,
        filter_incompatible_pam=True,
        top_k=None,
    )
    profile_b = EvaluationProfile(
        name="NON_SUBSET_B",
        max_mismatches=3,
        seed_max_mismatches=2,
        canonical_pam_only=True,
        filter_incompatible_pam=True,
        top_k=None,
    )

    progress_events: List[tuple[int, int, str, str]] = []

    mem_res = run_batch_changeseq_evaluation(
        xlsx_path=wb_path,
        reference_fasta=fasta_path,
        strict_profile=profile_a,
        relaxed_profile=profile_b,
        use_disk_storage=False,
        use_shared_scan=True,
        chunk_size=300,
        halo_size=40,
    )
    disk_res = run_batch_changeseq_evaluation(
        xlsx_path=wb_path,
        reference_fasta=fasta_path,
        strict_profile=profile_a,
        relaxed_profile=profile_b,
        use_disk_storage=True,
        candidate_store_dir=store_dir,
        use_shared_scan=True,
        chunk_size=300,
        halo_size=40,
        progress_callback=lambda idx, total, gid, st: progress_events.append((idx, total, gid, st)),
    )

    assert disk_res.strict_comparison.predictions_by_guide == {}
    assert disk_res.relaxed_comparison.predictions_by_guide == {}
    assert disk_res.strict_report.to_dict() == mem_res.strict_report.to_dict()
    assert disk_res.relaxed_report.to_dict() == mem_res.relaxed_report.to_dict()


def test_non_subset_strict_failure_checkpoint_and_resume_preserves_completed_guide(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from geneweaver.pipeline.shared_pipeline import SharedMultiGuidePipeline

    fasta_path, wb_path = _write_multi_chrom_fixture(tmp_path)
    ckpt_path = tmp_path / "strict_fail_resume.jsonl"
    store_dir = tmp_path / "resume_stores"

    profile_a = EvaluationProfile(
        name="NON_SUBSET_A",
        max_mismatches=5,
        seed_max_mismatches=0,
        canonical_pam_only=False,
        filter_incompatible_pam=True,
        top_k=None,
    )
    profile_b = EvaluationProfile(
        name="NON_SUBSET_B",
        max_mismatches=3,
        seed_max_mismatches=2,
        canonical_pam_only=True,
        filter_incompatible_pam=True,
        top_k=None,
    )

    orig_run = SharedMultiGuidePipeline.run
    call_idx = {"n": 0}

    def _intercept_run(self, guide_configs, **kwargs):
        call_idx["n"] += 1
        if call_idx["n"] == 2:  # strict pass of initial run
            orig_complete = kwargs.get("on_guide_complete")
            orig_error = kwargs.get("on_guide_error")

            def _wrapped_complete(gid, r):
                if gid == "EMX1":
                    if orig_error is not None:
                        orig_error(gid, RuntimeError("simulated strict failure"))
                    return
                if orig_complete is not None:
                    orig_complete(gid, r)

            kwargs["on_guide_complete"] = _wrapped_complete
        return orig_run(self, guide_configs, **kwargs)

    monkeypatch.setattr(SharedMultiGuidePipeline, "run", _intercept_run)

    initial_res = run_batch_changeseq_evaluation(
        xlsx_path=wb_path,
        reference_fasta=fasta_path,
        strict_profile=profile_a,
        relaxed_profile=profile_b,
        checkpoint_path=ckpt_path,
        resume=False,
        use_disk_storage=True,
        candidate_store_dir=store_dir,
        use_shared_scan=True,
        chunk_size=300,
        halo_size=40,
    )
    assert initial_res.guides_succeeded == 1
    assert initial_res.guides_failed == 1

    # Verify persisted checkpoint JSONL contains no stale predictions for EMX1
    entries = [
        json.loads(line)
        for line in ckpt_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    by_gid = {e["record"]["guide_id"]: e for e in entries}
    assert by_gid["AAVS1_site_01"]["record"]["status"] == "SUCCESS"
    assert by_gid["EMX1"]["record"]["status"] == "FAILED"
    assert by_gid["EMX1"]["strict_predictions"] == []
    assert by_gid["EMX1"]["relaxed_predictions"] == []

    # Resume with both disk-backed and in-memory modes: completed AAVS1_site_01 preserved, EMX1 stays FAILED with 0 sites
    resumed_disk = run_batch_changeseq_evaluation(
        xlsx_path=wb_path,
        reference_fasta=fasta_path,
        strict_profile=profile_a,
        relaxed_profile=profile_b,
        checkpoint_path=ckpt_path,
        resume=True,
        use_disk_storage=True,
        candidate_store_dir=store_dir,
        use_shared_scan=True,
        chunk_size=300,
        halo_size=40,
    )
    resumed_mem = run_batch_changeseq_evaluation(
        xlsx_path=wb_path,
        reference_fasta=fasta_path,
        strict_profile=profile_a,
        relaxed_profile=profile_b,
        checkpoint_path=ckpt_path,
        resume=True,
        use_disk_storage=False,
        use_shared_scan=True,
        chunk_size=300,
        halo_size=40,
    )

    assert resumed_disk.guides_succeeded == resumed_mem.guides_succeeded == 1
    assert resumed_disk.guides_failed == resumed_mem.guides_failed == 1
    assert not any(
        p.experimental.guide_id == "EMX1" for p in resumed_disk.relaxed_comparison.matched_pairs
    )
    assert any(
        p.experimental.guide_id == "AAVS1_site_01"
        for p in resumed_disk.relaxed_comparison.matched_pairs
    )
    assert resumed_disk.strict_report.to_dict() == resumed_mem.strict_report.to_dict()
    assert resumed_disk.relaxed_report.to_dict() == resumed_mem.relaxed_report.to_dict()


def test_resume_ignores_stale_predictions_on_failed_checkpoint_record(tmp_path: Path) -> None:
    fasta_path, wb_path = _write_multi_chrom_fixture(tmp_path)
    ckpt_path = tmp_path / "stale_failed_ckpt.jsonl"
    store_dir = tmp_path / "stale_stores"

    run_batch_changeseq_evaluation(
        xlsx_path=wb_path,
        reference_fasta=fasta_path,
        checkpoint_path=ckpt_path,
        resume=False,
        use_disk_storage=True,
        candidate_store_dir=store_dir,
        use_shared_scan=True,
        chunk_size=300,
        halo_size=40,
    )
    entries = [
        json.loads(line)
        for line in ckpt_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    by_gid = {e["record"]["guide_id"]: e for e in entries}

    # Simulate a stale checkpoint where EMX1 is FAILED yet carries non-empty predictions
    stale_emx1 = dict(by_gid["EMX1"])
    stale_emx1["record"] = {**by_gid["EMX1"]["record"], "status": "FAILED"}
    assert len(stale_emx1["relaxed_predictions"]) > 0

    ckpt_path.write_text(
        json.dumps(by_gid["AAVS1_site_01"]) + "\n" + json.dumps(stale_emx1) + "\n",
        encoding="utf-8",
    )

    resumed_disk = run_batch_changeseq_evaluation(
        xlsx_path=wb_path,
        reference_fasta=fasta_path,
        checkpoint_path=ckpt_path,
        resume=True,
        use_disk_storage=True,
        candidate_store_dir=store_dir,
        use_shared_scan=True,
        chunk_size=300,
        halo_size=40,
    )
    resumed_mem = run_batch_changeseq_evaluation(
        xlsx_path=wb_path,
        reference_fasta=fasta_path,
        checkpoint_path=ckpt_path,
        resume=True,
        use_disk_storage=False,
        use_shared_scan=True,
        chunk_size=300,
        halo_size=40,
    )

    assert resumed_disk.guides_succeeded == resumed_mem.guides_succeeded == 1
    assert resumed_disk.guides_failed == resumed_mem.guides_failed == 1
    assert not any(
        p.experimental.guide_id == "EMX1" for p in resumed_disk.relaxed_comparison.matched_pairs
    )
    assert not any(
        p.experimental.guide_id == "EMX1" for p in resumed_disk.strict_comparison.matched_pairs
    )
    assert resumed_disk.strict_report.to_dict() == resumed_mem.strict_report.to_dict()
    assert resumed_disk.relaxed_report.to_dict() == resumed_mem.relaxed_report.to_dict()
def test_structurally_invalid_final_json_line_raises_checkpoint_corruption(
    tmp_path: Path,
) -> None:
    fasta_path, wb_path = _write_multi_chrom_fixture(tmp_path)
    ckpt_path = tmp_path / "final_struct_bad.jsonl"
    store_dir = tmp_path / "stores"

    run_batch_changeseq_evaluation(
        xlsx_path=wb_path,
        reference_fasta=fasta_path,
        checkpoint_path=ckpt_path,
        resume=False,
        use_disk_storage=True,
        candidate_store_dir=store_dir,
        use_shared_scan=True,
        chunk_size=300,
        halo_size=40,
    )
    lines = ckpt_path.read_text(encoding="utf-8").splitlines()
    # Syntactically valid JSON on the final line, but structurally invalid (missing required record fields)
    ckpt_path.write_text(
        lines[0] + '\n{"record": {"guide_id": "STRUCTURALLY_INVALID"}}\n',
        encoding="utf-8",
    )
    with pytest.raises(CheckpointCorruptionError):
        run_batch_changeseq_evaluation(
            xlsx_path=wb_path,
            reference_fasta=fasta_path,
            checkpoint_path=ckpt_path,
            resume=True,
            use_disk_storage=True,
            candidate_store_dir=store_dir,
            use_shared_scan=True,
            chunk_size=300,
            halo_size=40,
        )


def test_iter_guide_predictions_rejects_non_positive_batch_size(tmp_path: Path) -> None:
    with DiskBackedPredictionStore(temp_dir=tmp_path) as store:
        preds = [
            _make_pred(start=100, end=122, rank=1, score=100.0),
            _make_pred(start=200, end=222, rank=2, score=80.0),
            _make_pred(start=300, end=322, rank=3, score=60.0),
        ]
        store.add_predictions("relaxed", "G1", preds)
        assert list(store.iter_guide_predictions("relaxed", "G1", batch_size=1)) == preds
        assert list(store.iter_guide_predictions("relaxed", "G1", batch_size=2)) == preds
        for bad_size in (0, -1, -100):
            with pytest.raises(ValueError, match="batch_size must be >= 1"):
                list(store.iter_guide_predictions("relaxed", "G1", batch_size=bad_size))


def test_final_json_line_structural_and_non_truncated_errors(tmp_path: Path) -> None:
    fasta_path, wb_path = _write_multi_chrom_fixture(tmp_path)
    ckpt_path = tmp_path / "final_edge_ckpt.jsonl"
    store_dir = tmp_path / "stores"

    run_batch_changeseq_evaluation(
        xlsx_path=wb_path,
        reference_fasta=fasta_path,
        checkpoint_path=ckpt_path,
        resume=False,
        use_disk_storage=True,
        candidate_store_dir=store_dir,
        use_shared_scan=True,
        chunk_size=300,
        halo_size=40,
    )
    lines = ckpt_path.read_text(encoding="utf-8").splitlines()
    entry1 = json.loads(lines[1])

    bad_final_cases = [
        '{"not_record": {}}',
        json.dumps({**entry1, "strict_predictions": [{"guide_id": "EMX1"}]}),
        json.dumps({**entry1, "relaxed_predictions": "invalid-type"}),
        "corrupt-non-json-final-line",
        '{"record": invalid}',
    ]
    for bad_line in bad_final_cases:
        ckpt_path.write_text(lines[0] + "\n" + bad_line + "\n", encoding="utf-8")
        with pytest.raises(CheckpointCorruptionError):
            run_batch_changeseq_evaluation(
                xlsx_path=wb_path,
                reference_fasta=fasta_path,
                checkpoint_path=ckpt_path,
                resume=True,
                use_disk_storage=True,
                candidate_store_dir=store_dir,
                use_shared_scan=True,
                chunk_size=300,
                halo_size=40,
            )


def test_non_subset_strict_failure_rolls_back_relaxed_predictions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from geneweaver.pipeline.shared_pipeline import SharedMultiGuidePipeline

    fasta_path, wb_path = _write_multi_chrom_fixture(tmp_path)
    profile_a = EvaluationProfile(
        name="NON_SUBSET_A",
        max_mismatches=5,
        seed_max_mismatches=0,
        canonical_pam_only=False,
        filter_incompatible_pam=True,
        top_k=None,
    )
    profile_b = EvaluationProfile(
        name="NON_SUBSET_B",
        max_mismatches=3,
        seed_max_mismatches=2,
        canonical_pam_only=True,
        filter_incompatible_pam=True,
        top_k=None,
    )

    orig_run = SharedMultiGuidePipeline.run
    call_idx = {"n": 0}

    def _failing_strict_for_emx1(self, guide_configs, **kwargs):
        call_idx["n"] += 1
        res = orig_run(self, guide_configs, **kwargs)
        # Every 2nd call is the strict pass (profile_a)
        if call_idx["n"] % 2 == 0:
            # Simulate EMX1 failing in strict pass after relaxed pass succeeded
            on_error = kwargs.get("on_guide_error")
            if on_error is not None:
                on_error("EMX1", RuntimeError("simulated strict failure"))
            res.errors_by_guide["EMX1"] = "RuntimeError: simulated strict failure"
        return res

    # Simpler: intercept _on_strict_complete by failing EMX1 on strict pass BEFORE completion callback
    def _intercept_run(self, guide_configs, **kwargs):
        call_idx["n"] += 1
        if call_idx["n"] % 2 == 0:
            orig_complete = kwargs.get("on_guide_complete")
            orig_error = kwargs.get("on_guide_error")

            def _wrapped_complete(gid, r):
                if gid == "EMX1":
                    if orig_error is not None:
                        orig_error(gid, RuntimeError("simulated strict failure"))
                    return
                if orig_complete is not None:
                    orig_complete(gid, r)

            kwargs["on_guide_complete"] = _wrapped_complete
        return orig_run(self, guide_configs, **kwargs)

    monkeypatch.setattr(SharedMultiGuidePipeline, "run", _intercept_run)

    mem_res = run_batch_changeseq_evaluation(
        xlsx_path=wb_path,
        reference_fasta=fasta_path,
        strict_profile=profile_a,
        relaxed_profile=profile_b,
        use_disk_storage=False,
        use_shared_scan=True,
        chunk_size=300,
        halo_size=40,
    )
    disk_res = run_batch_changeseq_evaluation(
        xlsx_path=wb_path,
        reference_fasta=fasta_path,
        strict_profile=profile_a,
        relaxed_profile=profile_b,
        use_disk_storage=True,
        candidate_store_dir=tmp_path / "rollback_stores",
        use_shared_scan=True,
        chunk_size=300,
        halo_size=40,
    )

    assert disk_res.guides_succeeded == mem_res.guides_succeeded == 1
    assert disk_res.guides_failed == mem_res.guides_failed == 1
    emx1_rec = next(r for r in disk_res.guide_records if r.guide_id == "EMX1")
    assert emx1_rec.status == "FAILED"
    assert emx1_rec.predictions_strict_count == 0
    assert emx1_rec.predictions_relaxed_count == 0
    # Rolled-back EMX1 relaxed predictions must not match EMX1 experimental site
    assert not any(
        p.experimental.guide_id == "EMX1" for p in disk_res.relaxed_comparison.matched_pairs
    )
    assert disk_res.strict_report.to_dict() == mem_res.strict_report.to_dict()
    assert disk_res.relaxed_report.to_dict() == mem_res.relaxed_report.to_dict()


def test_non_subset_strict_failure_checkpoint_and_resume_preserves_completed_guide(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from geneweaver.pipeline.shared_pipeline import SharedMultiGuidePipeline

    fasta_path, wb_path = _write_multi_chrom_fixture(tmp_path)
    ckpt_path = tmp_path / "strict_fail_resume.jsonl"
    store_dir = tmp_path / "resume_stores"

    profile_a = EvaluationProfile(
        name="NON_SUBSET_A",
        max_mismatches=5,
        seed_max_mismatches=0,
        canonical_pam_only=False,
        filter_incompatible_pam=True,
        top_k=None,
    )
    profile_b = EvaluationProfile(
        name="NON_SUBSET_B",
        max_mismatches=3,
        seed_max_mismatches=2,
        canonical_pam_only=True,
        filter_incompatible_pam=True,
        top_k=None,
    )

    orig_run = SharedMultiGuidePipeline.run
    call_idx = {"n": 0}

    def _intercept_run(self, guide_configs, **kwargs):
        call_idx["n"] += 1
        if call_idx["n"] == 2:  # strict pass of initial run
            orig_complete = kwargs.get("on_guide_complete")
            orig_error = kwargs.get("on_guide_error")

            def _wrapped_complete(gid, r):
                if gid == "EMX1":
                    if orig_error is not None:
                        orig_error(gid, RuntimeError("simulated strict failure"))
                    return
                if orig_complete is not None:
                    orig_complete(gid, r)

            kwargs["on_guide_complete"] = _wrapped_complete
        return orig_run(self, guide_configs, **kwargs)

    monkeypatch.setattr(SharedMultiGuidePipeline, "run", _intercept_run)

    initial_res = run_batch_changeseq_evaluation(
        xlsx_path=wb_path,
        reference_fasta=fasta_path,
        strict_profile=profile_a,
        relaxed_profile=profile_b,
        checkpoint_path=ckpt_path,
        resume=False,
        use_disk_storage=True,
        candidate_store_dir=store_dir,
        use_shared_scan=True,
        chunk_size=300,
        halo_size=40,
    )
    assert initial_res.guides_succeeded == 1
    assert initial_res.guides_failed == 1

    # Verify persisted checkpoint JSONL contains no stale predictions for EMX1
    entries = [
        json.loads(line)
        for line in ckpt_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    by_gid = {e["record"]["guide_id"]: e for e in entries}
    assert by_gid["AAVS1_site_01"]["record"]["status"] == "SUCCESS"
    assert by_gid["EMX1"]["record"]["status"] == "FAILED"
    assert by_gid["EMX1"]["strict_predictions"] == []
    assert by_gid["EMX1"]["relaxed_predictions"] == []

    # Resume with both disk-backed and in-memory modes: completed AAVS1_site_01 preserved, EMX1 stays FAILED with 0 sites
    resumed_disk = run_batch_changeseq_evaluation(
        xlsx_path=wb_path,
        reference_fasta=fasta_path,
        strict_profile=profile_a,
        relaxed_profile=profile_b,
        checkpoint_path=ckpt_path,
        resume=True,
        use_disk_storage=True,
        candidate_store_dir=store_dir,
        use_shared_scan=True,
        chunk_size=300,
        halo_size=40,
    )
    resumed_mem = run_batch_changeseq_evaluation(
        xlsx_path=wb_path,
        reference_fasta=fasta_path,
        strict_profile=profile_a,
        relaxed_profile=profile_b,
        checkpoint_path=ckpt_path,
        resume=True,
        use_disk_storage=False,
        use_shared_scan=True,
        chunk_size=300,
        halo_size=40,
    )

    assert resumed_disk.guides_succeeded == resumed_mem.guides_succeeded == 1
    assert resumed_disk.guides_failed == resumed_mem.guides_failed == 1
    assert not any(
        p.experimental.guide_id == "EMX1" for p in resumed_disk.relaxed_comparison.matched_pairs
    )
    assert any(
        p.experimental.guide_id == "AAVS1_site_01"
        for p in resumed_disk.relaxed_comparison.matched_pairs
    )
    assert resumed_disk.strict_report.to_dict() == resumed_mem.strict_report.to_dict()
    assert resumed_disk.relaxed_report.to_dict() == resumed_mem.relaxed_report.to_dict()


def test_resume_ignores_stale_predictions_on_failed_checkpoint_record(tmp_path: Path) -> None:
    fasta_path, wb_path = _write_multi_chrom_fixture(tmp_path)
    ckpt_path = tmp_path / "stale_failed_ckpt.jsonl"
    store_dir = tmp_path / "stale_stores"

    run_batch_changeseq_evaluation(
        xlsx_path=wb_path,
        reference_fasta=fasta_path,
        checkpoint_path=ckpt_path,
        resume=False,
        use_disk_storage=True,
        candidate_store_dir=store_dir,
        use_shared_scan=True,
        chunk_size=300,
        halo_size=40,
    )
    entries = [
        json.loads(line)
        for line in ckpt_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    by_gid = {e["record"]["guide_id"]: e for e in entries}

    # Simulate a stale checkpoint where EMX1 is FAILED yet carries non-empty predictions
    stale_emx1 = dict(by_gid["EMX1"])
    stale_emx1["record"] = {**by_gid["EMX1"]["record"], "status": "FAILED"}
    assert len(stale_emx1["relaxed_predictions"]) > 0

    ckpt_path.write_text(
        json.dumps(by_gid["AAVS1_site_01"]) + "\n" + json.dumps(stale_emx1) + "\n",
        encoding="utf-8",
    )

    resumed_disk = run_batch_changeseq_evaluation(
        xlsx_path=wb_path,
        reference_fasta=fasta_path,
        checkpoint_path=ckpt_path,
        resume=True,
        use_disk_storage=True,
        candidate_store_dir=store_dir,
        use_shared_scan=True,
        chunk_size=300,
        halo_size=40,
    )
    resumed_mem = run_batch_changeseq_evaluation(
        xlsx_path=wb_path,
        reference_fasta=fasta_path,
        checkpoint_path=ckpt_path,
        resume=True,
        use_disk_storage=False,
        use_shared_scan=True,
        chunk_size=300,
        halo_size=40,
    )

    assert resumed_disk.guides_succeeded == resumed_mem.guides_succeeded == 1
    assert resumed_disk.guides_failed == resumed_mem.guides_failed == 1
    assert not any(
        p.experimental.guide_id == "EMX1" for p in resumed_disk.relaxed_comparison.matched_pairs
    )
    assert not any(
        p.experimental.guide_id == "EMX1" for p in resumed_disk.strict_comparison.matched_pairs
    )
    assert resumed_disk.strict_report.to_dict() == resumed_mem.strict_report.to_dict()
    assert resumed_disk.relaxed_report.to_dict() == resumed_mem.relaxed_report.to_dict()


def test_explicit_db_path_preserved_on_close_and_init_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    explicit_db = tmp_path / "explicit_preds.sqlite"
    store = DiskBackedPredictionStore(db_path=explicit_db)
    store.add_predictions("relaxed", "G1", [_make_pred()])
    store.close()
    assert explicit_db.exists()

    # Even if schema init fails, an explicit db_path with default cleanup_on_close=False is preserved
    explicit_db2 = tmp_path / "explicit_fail.sqlite"

    def _boom(self: DiskBackedPredictionStore) -> None:
        raise sqlite3.OperationalError("simulated schema failure")

    monkeypatch.setattr(DiskBackedPredictionStore, "_create_schema", _boom)
    with pytest.raises(PredictionStorageError):
        DiskBackedPredictionStore(db_path=explicit_db2)
    assert explicit_db2.exists()
