"""Focused unit tests for benchmarks.models.candidate_hit_signature."""

from __future__ import annotations

from benchmarks.models import candidate_hit_signature
from geneweaver.alignment.models import MismatchInfo, RawCandidateHit, Strand
from geneweaver.scoring.mismatch_analyzer import MismatchAnalysis
from geneweaver.scoring.mismatch_scorer import ScoredCandidateHit
from geneweaver.scoring.pam_evaluator import PAMValidationResult, ValidatedCandidateHit


def _build_scored_hit(
    *,
    chrom: str = "chr1",
    protospacer_start: int = 100,
    protospacer_end: int = 120,
    pam_start: int = 120,
    pam_end: int = 123,
    strand: Strand = Strand.FORWARD,
    target_sequence: str = "GTCACCAATCCTGTCCCTAG",
    pam_sequence: str = "TGG",
    is_valid_pam: bool = True,
    is_canonical_pam: bool = True,
    total_mismatches: int = 1,
    seed_mismatches: int = 0,
    raw_score: float = 95.1234567,
    score: float = 95.1234567,
) -> ScoredCandidateHit:
    seed_pos = tuple(20 - i for i in range(seed_mismatches))[::-1]
    non_seed_pos = tuple(i + 1 for i in range(total_mismatches - seed_mismatches))
    all_pos = tuple(sorted(non_seed_pos + seed_pos))

    mm_info = MismatchInfo(
        count=total_mismatches,
        bitmask=1 if total_mismatches else 0,
        positions=all_pos,
        seed_count=seed_mismatches,
    )
    raw = RawCandidateHit(
        chunk_id=f"{chrom}_chunk_0",
        chromosome=chrom,
        local_offset=protospacer_start,
        global_start=protospacer_start,
        global_end=pam_end,
        genomic_position=protospacer_start + 1,
        strand=strand,
        mismatch_info=mm_info,
        pam_sequence=pam_sequence,
        target_sequence=target_sequence + pam_sequence,
    )
    pam_res = PAMValidationResult(
        is_valid=is_valid_pam,
        is_canonical=is_canonical_pam,
        matched_motif="NGG" if is_canonical_pam else ("NAG" if is_valid_pam else None),
        cleavage_multiplier=1.0 if is_canonical_pam else (0.25 if is_valid_pam else 0.0),
        pam_sequence=pam_sequence,
    )
    vc = ValidatedCandidateHit(
        candidate=raw,
        pam_result=pam_res,
        chromosome=chrom,
        strand=strand,
        protospacer_start=protospacer_start,
        protospacer_end=protospacer_end,
        pam_start=pam_start,
        pam_end=pam_end,
        pam_sequence=pam_sequence,
        target_sequence=target_sequence,
    )
    mm = MismatchAnalysis(
        total_mismatches=total_mismatches,
        mismatch_positions=all_pos,
        seed_mismatches=seed_mismatches,
        seed_positions=seed_pos,
        non_seed_mismatches=total_mismatches - seed_mismatches,
        non_seed_positions=non_seed_pos,
        bitmask=1 if total_mismatches else 0,
        mismatch_details=tuple((p, "A", "G") for p in all_pos),
    )
    return ScoredCandidateHit(
        candidate=vc,
        score=score,
        raw_score=raw_score,
        mismatch_analysis=mm,
        scoring_model="hsu_zhang",
        pam_multiplier_applied=pam_res.cleavage_multiplier,
    )


def test_candidate_hit_signature_value_equality_across_distinct_instances() -> None:
    h1 = _build_scored_hit()
    h2 = _build_scored_hit()
    assert h1 is not h2
    assert candidate_hit_signature(h1) == candidate_hit_signature(h2)


def test_candidate_hit_signature_detects_field_differences() -> None:
    base = _build_scored_hit()
    diff_strand = _build_scored_hit(strand=Strand.REVERSE)
    diff_pam = _build_scored_hit(pam_sequence="NAG", is_canonical_pam=False, score=23.780864)
    diff_mm = _build_scored_hit(total_mismatches=2, seed_mismatches=1)
    diff_coord = _build_scored_hit(protospacer_start=101, protospacer_end=121)

    base_sig = candidate_hit_signature(base)
    assert candidate_hit_signature(diff_strand) != base_sig
    assert candidate_hit_signature(diff_pam) != base_sig
    assert candidate_hit_signature(diff_mm) != base_sig
    assert candidate_hit_signature(diff_coord) != base_sig
