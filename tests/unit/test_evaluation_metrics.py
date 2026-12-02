"""Unit tests for CHANGE-seq evaluation metrics, denominators, Recall@K, and Spearman correlation."""

import pytest

from geneweaver.evaluation.changeseq_loader import normalize_records
from geneweaver.evaluation.dataset_models import (
    PAMCategory,
    RELAXED_PROFILE,
    RawChangeSeqRecord,
    STRICT_PROFILE,
)
from geneweaver.evaluation.evaluation_metrics import (
    compute_evaluation_metrics,
    compute_spearman_correlation,
)
from geneweaver.evaluation.prediction_comparator import (
    NormalizedPrediction,
    compare_predictions,
)


def _pred(
    guide_id: str,
    start_1: int,
    end_1: int,
    target_seq: str,
    mm: int,
    seed_mm: int,
    score: float,
    rank: int,
) -> NormalizedPrediction:
    return NormalizedPrediction(
        guide_id=guide_id,
        chromosome_ucsc="chr1",
        full_window_start_1based=start_1,
        full_window_end_1based=end_1,
        strand="+",
        target_sequence=target_seq,
        pam_sequence=target_seq[20:23],
        pam_category=PAMCategory.NGG,
        mismatch_count=mm,
        seed_mismatches=seed_mm,
        score=score,
        raw_score=score,
        rank=rank,
    )


class TestEvaluationMetrics:
    def test_stratified_recall_denominator_recall_at_k_and_spearman(self):
        spacer1 = "GTCACCAATCCTGTCCCTAG"
        t1 = spacer1 + "NGG"
        t2 = "GAGCCACATTAACCGGCCCTNGG"
        s0 = spacer1 + "TGG"                          # 0 mm
        s2 = "ATCACCAATCCTGTCCCTCGTGG"                # 2 mm (pos 1 G->A, pos 19 A->C -> 1 seed mm)
        s4 = "CAGT" + spacer1[4:] + "TGG"             # 4 mm (pos 1..4 GTCA->CAGT, 0 seed mm) -> valid STRICT
        s5 = "CAGTG" + spacer1[5:] + "TGG"            # 5 mm (pos 1..5 GTCAC->CAGTG, 0 seed mm) -> RELAXED only
        t2_0 = "GAGCCACATTAACCGGCCCTTGG"              # 0 mm for g2

        rows = [
            RawChangeSeqRecord(2, "chr1", 100, 123, "g1", 1000, "+", s0, "chr1:101-123:+", 0, t1),
            RawChangeSeqRecord(3, "chr1", 200, 223, "g1", 300, "+", s2, "chr1:201-223:+", 2, t1),
            RawChangeSeqRecord(4, "chr1", 300, 323, "g1", 50, "+", s4, "chr1:301-323:+", 4, t1),
            RawChangeSeqRecord(5, "chr1", 400, 423, "g1", 20, "+", s5, "chr1:401-423:+", 5, t1),
            RawChangeSeqRecord(6, "chr1", 500, 522, "g1", 90, "+", "GTCACCAATC-TGTCCCTAGTGG", "chr1:501-522:+", 1, t1),  # DNA bulge excluded
            RawChangeSeqRecord(7, "chr1", 600, 623, "g2", 800, "+", t2_0, "chr1:601-623:+", 0, t2),
        ]
        ds = normalize_records(rows)

        preds = {
            "g1": [
                _pred("g1", 101, 123, s0, 0, 0, 100.0, rank=1),
                _pred("g1", 201, 223, s2, 2, 1, 45.0, rank=3),  # rank 3 tests R@1 vs R@5
                # s3 (301..323) intentionally missed in STRICT
            ],
            "g2": [
                _pred("g2", 601, 623, t2_0, 0, 0, 100.0, rank=1),
            ],
        }
        comp = compare_predictions(ds, preds, STRICT_PROFILE)
        report = compute_evaluation_metrics(comp, k_values=(1, 5, 10))

        # STRICT recoverable: g1(s0, s2, s3) + g2(t2_0) = 4 (excludes DNA bulge & s5 5-mm site)
        assert report.recoverable_count == 4
        assert report.out_of_profile_gapless_count == 1
        assert report.structural_exclusion_counts == {"dna_bulge": 1}
        assert report.recovered_count == 3
        assert report.missed_count == 1
        assert report.overall_recall == pytest.approx(0.75)

        assert report.by_mismatch_count[0].recall == pytest.approx(1.0)
        assert report.by_mismatch_count[2].recall == pytest.approx(1.0)
        assert report.by_mismatch_count[4].recall == pytest.approx(0.0)
        assert report.by_pam_category["NGG"].recovered_count == 3
        assert report.by_guide["g1"].recall == pytest.approx(2 / 3)
        assert report.by_guide["g2"].recall == pytest.approx(1.0)

        # R@1 includes s0 (rank 1) + t2_0 (rank 1) = 2/4; R@5 also includes s2 (rank 3) = 3/4
        assert report.recall_at_k[1] == pytest.approx(0.5)
        assert report.recall_at_k[5] == pytest.approx(0.75)
        assert report.recall_at_k[10] == pytest.approx(0.75)

        # Spearman over (score, reads): [(100, 1000), (45, 300), (100, 800)] -> positive monotonic trend
        assert report.spearman_sample_size == 3
        assert report.spearman_rho is not None and report.spearman_rho > 0.5
        assert "unconfirmed negatives" in report.negative_site_caveat

        # RELAXED profile includes s5 in recoverable denominator -> 5 total
        comp_relaxed = compare_predictions(ds, preds, RELAXED_PROFILE)
        rep_relaxed = compute_evaluation_metrics(comp_relaxed)
        assert rep_relaxed.recoverable_count == 5
        assert rep_relaxed.out_of_profile_gapless_count == 0

    def test_spearman_guards_small_and_constant_samples(self):
        rho, pval, n, note = compute_spearman_correlation([100.0, 50.0], [500.0, 200.0])
        assert rho is None and n == 2 and "Insufficient" in note

        rho2, pval2, n2, note2 = compute_spearman_correlation([100.0, 100.0, 100.0], [10.0, 20.0, 30.0])
        assert rho2 is None and n2 == 3 and "Constant" in note2

        rho3, _, n3, _ = compute_spearman_correlation([100.0, 80.0, 60.0, 40.0], [400.0, 300.0, 200.0, 100.0])
        assert rho3 == pytest.approx(1.0) and n3 == 4
