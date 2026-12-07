"""Parity, ranking, duplicate/empty, recovery, error-handling, and multi-chrom tests for disk-backed candidate storage."""

from __future__ import annotations

from pathlib import Path
import sqlite3

import openpyxl
import pytest

from geneweaver.alignment.models import GuideTarget, MismatchInfo, RawCandidateHit, Strand
from geneweaver.alignment.reverse_complement import reverse_complement
from geneweaver.evaluation.batch_runner import run_batch_changeseq_evaluation
from geneweaver.evaluation.changeseq_loader import DEFAULT_TABLE3_SHEET
from geneweaver.pipeline.cpu_pipeline import CPUPipeline, PipelineConfig
from geneweaver.pipeline.shared_pipeline import SharedMultiGuidePipeline
from geneweaver.result_manager.candidate_store import (
    CandidateStorageError,
    DiskBackedCandidateStore,
)
from geneweaver.result_manager.exporter import ResultExporter
from geneweaver.scoring.candidate_ranker import CandidateRanker, RankingConfig
from geneweaver.scoring.mismatch_analyzer import MismatchAnalysis
from geneweaver.scoring.mismatch_scorer import ScoredCandidateHit
from geneweaver.scoring.pam_evaluator import PAMValidationResult, ValidatedCandidateHit


def _make_scored_hit(
    chrom: str,
    start: int,
    strand: Strand,
    target_seq: str,
    score: float,
    mm: int,
    seed_mm: int,
    is_valid_pam: bool = True,
    is_canonical_pam: bool = True,
    model: str = "hsu_zhang",
) -> ScoredCandidateHit:
    positions = tuple(range(1, mm + 1))
    seed_positions = tuple(p for p in positions if p >= 11)
    non_seed_positions = tuple(p for p in positions if p < 11)
    if len(seed_positions) != seed_mm:
        seed_positions = tuple(range(11, 11 + seed_mm))
        non_seed_positions = tuple(range(1, 1 + (mm - seed_mm)))
        positions = non_seed_positions + seed_positions
    bitmask = 0
    for p in positions:
        bitmask |= 1 << (p - 1)
    mm_info = MismatchInfo(
        count=mm,
        bitmask=bitmask,
        positions=positions,
        seed_count=seed_mm,
    )
    raw = RawCandidateHit(
        chunk_id=f"{chrom}_chunk_0000",
        chromosome=chrom,
        local_offset=start,
        global_start=start,
        global_end=start + 23,
        genomic_position=start + 1,
        strand=strand,
        mismatch_info=mm_info,
        pam_sequence=target_seq[-3:],
        target_sequence=target_seq,
    )
    pam_res = PAMValidationResult(
        is_valid=is_valid_pam,
        is_canonical=is_canonical_pam,
        matched_motif="NGG" if is_canonical_pam else ("NAG" if is_valid_pam else None),
        cleavage_multiplier=1.0 if is_canonical_pam else (0.25 if is_valid_pam else 0.0),
        pam_sequence=target_seq[-3:],
        details="test",
    )
    proto_start = start if strand == Strand.FORWARD else start + 3
    pam_start = start + 20 if strand == Strand.FORWARD else start
    val = ValidatedCandidateHit(
        candidate=raw,
        pam_result=pam_res,
        chromosome=chrom,
        strand=strand,
        protospacer_start=proto_start,
        protospacer_end=proto_start + 20,
        pam_start=pam_start,
        pam_end=pam_start + 3,
        pam_sequence=target_seq[-3:],
        target_sequence=target_seq,
    )
    analysis = MismatchAnalysis(
        total_mismatches=mm,
        mismatch_positions=positions,
        seed_mismatches=seed_mm,
        seed_positions=seed_positions,
        non_seed_mismatches=mm - seed_mm,
        non_seed_positions=non_seed_positions,
        bitmask=bitmask,
        mismatch_details=tuple((p, "A", "C") for p in positions),
    )
    return ScoredCandidateHit(
        candidate=val,
        score=score,
        raw_score=score,
        mismatch_analysis=analysis,
        scoring_model=model,
        pam_multiplier_applied=pam_res.cleavage_multiplier,
    )


def _write_multichrom_fasta(tmp_path: Path) -> Path:
    g1 = "GTCACCAATCCTGTCCCTAG"
    g2 = "GAGTCCGAGCAGAAGAAGAA"

    seq1 = ["A"] * 300
    seq1[20:43] = list(g1 + "TGG")  # 0 mm exact
    seq1[119:142] = list("G" + g1[1:] + "AGG")  # straddles chunk boundary (chunk_size=120)
    seq1[210:233] = list(reverse_complement("CC" + g2[2:] + "CGG"))

    seq2 = ["C"] * 220
    seq2[30:53] = list(reverse_complement(g1 + "GGG"))  # 0 mm exact on chr2 -> multiple exact matches

    seqm = ["G"] * 120
    seqm[15:38] = list("T" + g2[1:] + "AAG")

    fasta_path = tmp_path / "disk_store_multichrom.fa"
    fasta_path.write_text(
        ">NC_000001.11 chr1\n"
        + "".join(seq1)
        + "\n>NC_000002.12:1001-1220 chr2 slice\n"
        + "".join(seq2)
        + "\n>chrM mito\n"
        + "".join(seqm)
        + "\n",
        encoding="utf-8",
    )
    return fasta_path


def test_disk_store_ranking_scoring_duplicates_and_empty_parity() -> None:
    seq = "GTCACCAATCCTGTCCCTAGTGG"
    hits = [
        _make_scored_hit("chr2", 50, Strand.REVERSE, seq, score=50.0, mm=2, seed_mm=1),
        _make_scored_hit("chr1", 80, Strand.REVERSE, seq, score=50.0, mm=1, seed_mm=1),
        _make_scored_hit("chr1", 80, Strand.FORWARD, seq, score=50.0, mm=1, seed_mm=1),
        # Exact duplicate hit preserved without silent drop
        _make_scored_hit("chr1", 80, Strand.FORWARD, seq, score=50.0, mm=1, seed_mm=1),
        _make_scored_hit("chr1", 10, Strand.FORWARD, seq, score=100.0, mm=0, seed_mm=0),
        _make_scored_hit("chr1", 30, Strand.FORWARD, seq[:-3] + "AAG", score=12.5, mm=2, seed_mm=0, is_canonical_pam=False),
        _make_scored_hit("chr1", 40, Strand.FORWARD, seq[:-3] + "TTT", score=0.0, mm=2, seed_mm=0, is_valid_pam=False, is_canonical_pam=False),
    ]

    rank_cfg = RankingConfig(
        min_score=10.0,
        max_mismatches=2,
        max_seed_mismatches=1,
        require_valid_pam=True,
        canonical_pam_only=False,
        top_k=5,
    )
    mem_ranked = CandidateRanker().rank(hits, config=rank_cfg)

    with DiskBackedCandidateStore() as store:
        assert store.append_candidates("g_test", hits) == len(hits)
        assert store.count_candidates("g_test") == len(hits)
        disk_ranked = store.rank_guide("g_test", config=rank_cfg)
        empty_ranked = store.rank_guide("g_missing", config=rank_cfg)
        db_path = store.db_path

    # Temp files cleaned up automatically on exit
    assert not db_path.exists()
    assert not db_path.parent.exists()

    assert disk_ranked.total_candidates == mem_ranked.total_candidates == 7
    assert disk_ranked.retained_count == mem_ranked.retained_count == 5
    assert disk_ranked.scoring_model == mem_ranked.scoring_model
    assert disk_ranked.hits == mem_ranked.hits

    assert empty_ranked.total_candidates == 0
    assert empty_ranked.retained_count == 0
    assert empty_ranked.scoring_model == "none"
    assert empty_ranked.hits == ()


def test_cpu_pipeline_and_shared_pipeline_disk_storage_exact_parity(tmp_path: Path) -> None:
    fasta_path = _write_multichrom_fasta(tmp_path)
    g1 = "GTCACCAATCCTGTCCCTAG"
    g2 = "GAGTCCGAGCAGAAGAAGAA"
    g_empty = "ACACACACACACACACACAC"

    # Exercise both inferred exact-match classification AND explicit target_start
    cfgs = {
        "g1_inferred": PipelineConfig(
            fasta_path=fasta_path,
            guide_sequence=g1,
            max_mismatches=4,
            max_seed_mismatches=2,
            chunk_size=120,
            halo_size=22,
            batch_size=64,
        ),
        "g2_targeted": PipelineConfig(
            fasta_path=fasta_path,
            guide_sequence=g2,
            max_mismatches=5,
            max_seed_mismatches=3,
            scoring_model="experimental_positional",
            target_chromosome="chrM",
            target_start=16,
            chunk_size=120,
            halo_size=22,
            batch_size=64,
            top_k=10,
        ),
        "g_empty": PipelineConfig(
            fasta_path=fasta_path,
            guide_sequence=g_empty,
            max_mismatches=1,
            max_seed_mismatches=1,
            chunk_size=120,
            halo_size=22,
            batch_size=64,
        ),
    }

    # 1. CPUPipeline in-memory vs CPUPipeline disk-backed
    cpu = CPUPipeline()
    for gid, cfg in cfgs.items():
        mem_res = cpu.run(cfg)
        disk_cfg = PipelineConfig(
            fasta_path=cfg.fasta_path,
            guide_sequence=cfg.guide_sequence,
            max_mismatches=cfg.max_mismatches,
            max_seed_mismatches=cfg.max_seed_mismatches,
            scoring_model=cfg.scoring_model,
            target_chromosome=cfg.target_chromosome,
            target_start=cfg.target_start,
            chunk_size=cfg.chunk_size,
            halo_size=cfg.halo_size,
            batch_size=cfg.batch_size,
            top_k=cfg.top_k,
            use_disk_storage=True,
            candidate_store_dir=tmp_path / "cpu_spill",
        )
        disk_res = cpu.run(disk_cfg)
        assert disk_res.hits == mem_res.hits
        assert disk_res.statistics.total_scored_candidates == mem_res.statistics.total_scored_candidates
        assert disk_res.statistics.retained_candidates == mem_res.statistics.retained_candidates
        assert disk_res.statistics.on_target_candidates == mem_res.statistics.on_target_candidates

    # 2. SharedMultiGuidePipeline in-memory vs disk-backed
    shared = SharedMultiGuidePipeline()
    mem_shared = shared.run(cfgs, use_disk_storage=False)
    disk_shared = shared.run(cfgs, use_disk_storage=True, candidate_store_dir=tmp_path / "shared_spill")

    for gid in cfgs:
        r_mem = mem_shared.results_by_guide[gid]
        r_disk = disk_shared.results_by_guide[gid]
        assert r_disk.hits == r_mem.hits
        assert ResultExporter._generate_rows(r_disk.ranking_result, disk_shared.fasta_records) == (
            ResultExporter._generate_rows(r_mem.ranking_result, mem_shared.fasta_records)
        )


def test_disk_store_interrupted_writes_recovery_and_storage_errors(tmp_path: Path) -> None:
    db_path = tmp_path / "persistent_store.sqlite"
    seq = "GTCACCAATCCTGTCCCTAGTGG"
    h1 = _make_scored_hit("chr1", 10, Strand.FORWARD, seq, score=100.0, mm=0, seed_mm=0)
    h2 = _make_scored_hit("chr2", 20, Strand.REVERSE, seq, score=80.0, mm=1, seed_mm=0)

    store = DiskBackedCandidateStore(db_path=db_path, cleanup_on_close=False)
    store.append_candidates("g1", [h1])
    store.set_metadata("committed_chunks", ["chr1_chunk_0000"])

    # Simulate an interrupted transaction mid-batch: rolled back atomically
    with pytest.raises(RuntimeError, match="Simulated crash"):
        with store._conn:
            store._conn.execute(
                "INSERT OR REPLACE INTO store_meta (key, value) VALUES (?, ?);",
                ("committed_chunks", '["chr1_chunk_0000", "chr2_chunk_0000"]'),
            )
            raise RuntimeError("Simulated crash")
    store.close()

    # Reopen persisted store cleanly: uncommitted state was rolled back, committed data intact
    reopened = DiskBackedCandidateStore(db_path=db_path, cleanup_on_close=False)
    assert reopened.get_metadata("committed_chunks") == ["chr1_chunk_0000"]
    assert reopened.count_candidates("g1") == 1
    reopened.append_candidates("g1", [h2])
    ranked = reopened.rank_guide("g1")
    assert ranked.retained_count == 2
    assert reopened.clear_guide("g1") == 2
    assert reopened.count_candidates("g1") == 0
    reopened.close()

    with pytest.raises(CandidateStorageError):
        reopened.count_candidates("g1")

    # Storage error when db_path points to an existing directory
    bad_dir = tmp_path / "not_a_file"
    bad_dir.mkdir()
    with pytest.raises(CandidateStorageError):
        DiskBackedCandidateStore(db_path=bad_dir)


def test_batch_runner_with_disk_storage_and_checkpoint_resume(tmp_path: Path) -> None:
    fasta_path = _write_multichrom_fasta(tmp_path)
    g1 = "GTCACCAATCCTGTCCCTAG"
    g2 = "GAGTCCGAGCAGAAGAAGAA"

    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = DEFAULT_TABLE3_SHEET
    ws.append(
        [
            "chrom", "chromStart", "chromEnd", "name", "CHANGEseq_reads", "strand",
            "offtarget_sequence", None, "chromStart:chromEnd", "distance", "target",
        ]
    )
    ws.append(["chr1", 20, 43, "g1", 500, "+", g1 + "TGG", None, "chr1:21-43:+", 0, g1 + "NGG"])
    ws.append(["chr2", 1030, 1053, "g1", 300, "-", g1 + "GGG", None, "chr2:1031-1053:-", 0, g1 + "NGG"])
    ws.append(["chr1", 210, 233, "g2", 100, "-", "CC" + g2[2:] + "CGG", None, "chr1:211-233:-", 2, g2 + "NGG"])
    xlsx_path = tmp_path / "disk_batch.xlsx"
    wb.save(xlsx_path)

    mem_batch = run_batch_changeseq_evaluation(
        xlsx_path=xlsx_path,
        reference_fasta=fasta_path,
        chunk_size=120,
        halo_size=22,
        batch_size=64,
        use_shared_scan=True,
        use_disk_storage=False,
    )
    ckpt = tmp_path / "disk_batch_ckpt.jsonl"
    disk_batch = run_batch_changeseq_evaluation(
        xlsx_path=xlsx_path,
        reference_fasta=fasta_path,
        chunk_size=120,
        halo_size=22,
        batch_size=64,
        checkpoint_path=ckpt,
        resume=True,
        use_shared_scan=True,
        use_disk_storage=True,
        candidate_store_dir=tmp_path / "batch_spill",
    )

    assert disk_batch.guides_succeeded == mem_batch.guides_succeeded == 2
    assert disk_batch.strict_report.recovered_count == mem_batch.strict_report.recovered_count == 3
    assert disk_batch.relaxed_report.recovered_count == mem_batch.relaxed_report.recovered_count == 3
    assert disk_batch.strict_comparison.matched_pairs == mem_batch.strict_comparison.matched_pairs
    assert disk_batch.relaxed_comparison.matched_pairs == mem_batch.relaxed_comparison.matched_pairs
