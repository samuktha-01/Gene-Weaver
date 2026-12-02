"""Unit tests for GeneWeaver prediction normalization and experimental comparison."""

from pathlib import Path
import pytest

from geneweaver.alignment.models import MismatchInfo, RawCandidateHit, Strand
from geneweaver.evaluation.changeseq_loader import normalize_records
from geneweaver.evaluation.dataset_models import (
    EvaluationProfile,
    PAMCategory,
    RELAXED_PROFILE,
    RawChangeSeqRecord,
    RecordClassification,
    ReferenceRegion,
    STRICT_PROFILE,
)
from geneweaver.evaluation.prediction_comparator import (
    compare_predictions,
    normalize_predictions,
    run_pipeline_evaluation,
)
from geneweaver.genomic_parser.records import FastaRecordMetadata
from geneweaver.scoring.mismatch_analyzer import MismatchAnalyzer
from geneweaver.scoring.mismatch_scorer import ScoredCandidateHit
from geneweaver.scoring.pam_evaluator import PAMValidationResult, ValidatedCandidateHit


def _make_hit(
    chromosome: str,
    window_start_0based: int,
    strand: Strand,
    target_sequence: str,
    mm_count: int,
    seed_mm: int,
    score: float,
) -> ScoredCandidateHit:
    if strand == Strand.FORWARD:
        proto_s, proto_e = window_start_0based, window_start_0based + 20
        pam_s, pam_e = window_start_0based + 20, window_start_0based + 23
    else:
        pam_s, pam_e = window_start_0based, window_start_0based + 3
        proto_s, proto_e = window_start_0based + 3, window_start_0based + 23

    positions = tuple(range(1, mm_count - seed_mm + 1)) + tuple(range(11, 11 + seed_mm))
    bitmask = sum(1 << (p - 1) for p in positions)
    mm_info = MismatchInfo(
        count=mm_count,
        bitmask=bitmask,
        positions=positions,
        seed_count=seed_mm,
    )
    raw = RawCandidateHit(
        chunk_id="chunk_0000",
        chromosome=chromosome,
        local_offset=window_start_0based,
        global_start=window_start_0based,
        global_end=window_start_0based + 23,
        genomic_position=window_start_0based + 1,
        strand=strand,
        mismatch_info=mm_info,
        pam_sequence=target_sequence[20:23],
        target_sequence=target_sequence,
    )
    pam_res = PAMValidationResult(
        is_valid=True,
        is_canonical=True,
        matched_motif="NGG",
        cleavage_multiplier=1.0,
        pam_sequence=target_sequence[20:23],
    )
    val = ValidatedCandidateHit(
        candidate=raw,
        pam_result=pam_res,
        chromosome=chromosome,
        strand=strand,
        protospacer_start=proto_s,
        protospacer_end=proto_e,
        pam_start=pam_s,
        pam_end=pam_e,
        pam_sequence=target_sequence[20:23],
        target_sequence=target_sequence,
    )
    guide_synth = "".join(
        ("C" if c != "C" else "A") if (i + 1) in positions else c
        for i, c in enumerate(target_sequence[:20])
    )
    analysis = MismatchAnalyzer(11, 20, 20).analyze_sequences(guide_synth, target_sequence[:20])
    return ScoredCandidateHit(
        candidate=val,
        score=score,
        raw_score=score,
        mismatch_analysis=analysis,
        scoring_model="hsu_zhang",
        pam_multiplier_applied=1.0,
    )


class TestPredictionComparator:
    def test_full_window_coordinates_forward_and_reverse_with_refseq_offset(self):
        # Region offset 1001..2000 on NC_000001.11 (chr1)
        meta = FastaRecordMetadata(identifier="ref|NC_000001.11|:1001-2000", length=1000)
        fasta_map = {meta.identifier: meta}

        fwd_hit = _make_hit(meta.identifier, 10, Strand.FORWARD, "GTCACCAATCCTGTCCCTAGTGG", 0, 0, 100.0)
        rev_hit = _make_hit(meta.identifier, 50, Strand.REVERSE, "ATCACCAATCCTGTCCCTAGCGG", 1, 0, 80.0)

        norm = normalize_predictions("g1", [fwd_hit, rev_hit], fasta_records=fasta_map)
        assert len(norm) == 2

        # Forward: window 10..33 relative -> 1-based [1011, 1033]
        assert norm[0].chromosome_ucsc == "chr1"
        assert norm[0].full_window_start_1based == 1011
        assert norm[0].full_window_end_1based == 1033
        assert norm[0].strand == "+"
        assert norm[0].rank == 1

        # Reverse: PAM precedes protospacer, so full window [50, 73) relative -> [1051, 1073]
        assert norm[1].chromosome_ucsc == "chr1"
        assert norm[1].full_window_start_1based == 1051
        assert norm[1].full_window_end_1based == 1073
        assert norm[1].strand == "-"
        assert norm[1].rank == 2

    def test_cross_guide_isolation_and_sequence_verification(self):
        tgt1 = "GTCACCAATCCTGTCCCTAGNGG"
        tgt2 = "GGGGCCACTAGGGACAGGATNGG"
        # Same genomic locus chr1:101-123:- hit by g1 and g2
        exp_rows = [
            RawChangeSeqRecord(2, "chr1", 100, 123, "g1", 90, "-", "GTCACCAATCCTGTCCCTAGCGG", "chr1:101-123:-", 0, tgt1),
            RawChangeSeqRecord(3, "chr1", 100, 123, "g2", 40, "-", "GTCACCAATCCTGTCCCTAGCGG", "chr1:101-123:-", 6, tgt2),
            # Bulge must be excluded, never counted as missed
            RawChangeSeqRecord(4, "chr1", 200, 222, "g1", 30, "+", "GTCACCAATC-TGTCCCTAGTGG", "chr1:201-222:+", 1, tgt1),
        ]
        ds = normalize_records(exp_rows)

        # Only g1 has a prediction at chr1:101-123:- -> g2 must NOT falsely match g1's prediction!
        preds = normalize_predictions(
            "g1",
            [_make_hit("chr1", 100, Strand.REVERSE, "GTCACCAATCCTGTCCCTAGCGG", 0, 0, 100.0)],
        )
        comp = compare_predictions(ds, {"g1": preds}, RELAXED_PROFILE)
        # g2 site has >6? Let's verify how many mismatches g2 has vs GTCACCAATCCTGTCCCTAG
        assert comp.excluded_structural_counts[RecordClassification.DNA_BULGE] == 1
        assert comp.recovered_count == 1
        assert comp.matched_pairs[0].experimental.guide_id == "g1"

        # Verify target_sequence discrepancy is flagged cleanly rather than matching silently
        bad_seq_preds = normalize_predictions(
            "g1",
            [_make_hit("chr1", 100, Strand.REVERSE, "AAAAAAAAAAAAAAAAAAAATGG", 0, 0, 99.0)],
        )
        comp_bad = compare_predictions(ds, {"g1": bad_seq_preds}, STRICT_PROFILE)
        assert comp_bad.recovered_count == 0
        assert len(comp_bad.sequence_discrepancies) == 1
        assert comp_bad.missed_count == 1

    def test_end_to_end_pipeline_strict_vs_relaxed_and_top_k_guard(self, tmp_path: Path):
        spacer = "GTCACCAATCCTGTCCCTAG"  # 20 nt
        target = spacer + "NGG"
        # Embed:
        # 1) 0 mm + TGG PAM at offset 20 (1-based 1021..1043) -> STRICT + RELAXED
        # 2) 5 mm (non-seed pos 1..5) + CGG PAM at offset 120 (1-based 1121..1143) -> RELAXED only
        # 3) 1-nt DNA bulge (22 bp span) at offset 200 (not recoverable)
        site_0mm = spacer + "TGG"
        site_5mm = "AGTGT" + spacer[5:] + "CGG"  # spacer[:5]='GTCAC' vs 'AGTGT' -> exactly 5 non-seed mm
        seq_chars = ["T"] * 300
        seq_chars[20:43] = list(site_0mm)
        seq_chars[120:143] = list(site_5mm)

        fasta_path = tmp_path / "chr1_eval.fa"
        fasta_path.write_text(
            ">ref|NC_000001.11|:1001-1300 synthetic region\n" + "".join(seq_chars) + "\n",
            encoding="utf-8",
        )

        rows = [
            RawChangeSeqRecord(2, "chr1", 1020, 1043, "g1", 500, "+", site_0mm, "chr1:1021-1043:+", 0, target),
            RawChangeSeqRecord(3, "chr1", 1120, 1143, "g1", 80, "+", site_5mm, "chr1:1121-1143:+", 5, target),
            RawChangeSeqRecord(4, "chr1", 1200, 1222, "g1", 40, "+", "GTCACCAATC-TGTCCCTAGTGG", "chr1:1201-1222:+", 1, target),
        ]
        region = ReferenceRegion("chr1", "NC_000001.11", 1001, 1300)
        ds = normalize_records(rows, reference_region=region)

        strict_comp = run_pipeline_evaluation(ds, fasta_path, STRICT_PROFILE, chunk_size=200, halo_size=22)
        assert strict_comp.recoverable_count == 1
        assert len(strict_comp.excluded_out_of_profile_records) == 1
        assert strict_comp.excluded_structural_counts[RecordClassification.DNA_BULGE] == 1
        assert strict_comp.recovered_count == 1
        assert strict_comp.missed_count == 0

        relaxed_comp = run_pipeline_evaluation(ds, fasta_path, RELAXED_PROFILE, chunk_size=200, halo_size=22)
        assert relaxed_comp.recoverable_count == 2
        assert len(relaxed_comp.excluded_out_of_profile_records) == 0
        assert relaxed_comp.excluded_structural_counts[RecordClassification.DNA_BULGE] == 1
        assert relaxed_comp.recovered_count == 2
        assert relaxed_comp.missed_count == 0

        # Ensure top_k is rejected during complete recovery evaluation unless explicitly permitted
        topk_prof = EvaluationProfile("TOPK", max_mismatches=4, seed_max_mismatches=2, top_k=10)
        with pytest.raises(ValueError, match="top_k must be disabled"):
            run_pipeline_evaluation(ds, fasta_path, topk_prof)

    def test_exported_row_dict_normalization_and_guide_subset_denominator(self):
        t1 = "GTCACCAATCCTGTCCCTAGNGG"
        t2 = "GAGCCACATTAACCGGCCCTNGG"
        s1 = "GTCACCAATCCTGTCCCTAGTGG"
        s2 = "GAGCCACATTAACCGGCCCTTGG"
        ds = normalize_records(
            [
                RawChangeSeqRecord(2, "chr1", 100, 123, "g1", 100, "-", s1, "chr1:101-123:-", 0, t1),
                RawChangeSeqRecord(3, "chr1", 500, 523, "g2", 80, "+", s2, "chr1:501-523:+", 0, t2),
            ]
        )
        # Exported ResultExporter row on '-' strand has genomic_pam before genomic_start
        exported_rows = [
            {
                "rank": 1,
                "score": 100.0,
                "raw_score": 100.0,
                "chromosome": "ref|NC_000001.11|:1-1000",
                "accession": "NC_000001.11",
                "strand": "-",
                "genomic_start": 104,
                "genomic_end": 123,
                "genomic_pam_start": 101,
                "genomic_pam_end": 103,
                "pam_sequence": "TGG",
                "mismatch_count": 0,
                "seed_mismatches": 0,
                "target_sequence": s1,
            }
        ]
        norm = normalize_predictions("g1", exported_rows)
        assert norm[0].chromosome_ucsc == "chr1"
        assert norm[0].full_window_start_1based == 101
        assert norm[0].full_window_end_1based == 123

        # Evaluating g1 only keeps g2 out of the recoverable missed denominator
        comp = compare_predictions(ds, {"g1": norm}, STRICT_PROFILE, guide_ids=["g1"])
        assert comp.recoverable_count == 1
        assert comp.recovered_count == 1
        assert comp.missed_count == 0
        assert len(comp.excluded_out_of_profile_records) == 1
