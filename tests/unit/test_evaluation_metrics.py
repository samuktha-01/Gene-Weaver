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
    EvaluationReport,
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

    def test_macro_recall_unequal_guides_and_zero_recoverable_exclusion(self):
        spacer_a = "GTCACCAATCCTGTCCCTAG"
        spacer_b = "GAGCCACATTAACCGGCCCT"
        spacer_c = "GGGGCCACTAGGGACAGGAT"

        def _site(spacer: str, mut_idx: int) -> str:
            chars = list(spacer)
            chars[mut_idx] = "A" if chars[mut_idx] != "A" else "C"
            return "".join(chars) + "TGG"

        # Guide A: 10 recoverable sites (all rank 2..11 -> R@1=0.0, R@5=4/10=0.4)
        # Guide B: 1 recoverable site (rank 1 -> R@1=1.0, R@5=1.0)
        # Guide C: 1 out-of-profile site (NAG PAM -> 0 STRICT recoverable sites)
        rows = [
            RawChangeSeqRecord(i + 2, "chr1", 100 * (i + 1), 100 * (i + 1) + 23, "gA", 50 + i, "+", _site(spacer_a, i), f"chr1:{100 * (i + 1) + 1}-{100 * (i + 1) + 23}:+", 1, spacer_a + "NGG")
            for i in range(10)
        ] + [
            RawChangeSeqRecord(20, "chr1", 5000, 5023, "gB", 900, "+", spacer_b + "TGG", "chr1:5001-5023:+", 0, spacer_b + "NGG"),
            RawChangeSeqRecord(21, "chr1", 6000, 6023, "gC", 100, "+", spacer_c + "CAG", "chr1:6001-6023:+", 1, spacer_c + "NGG"),
        ]
        ds = normalize_records(rows)
        preds = {
            "gA": [
                _pred("gA", 100 * (i + 1) + 1, 100 * (i + 1) + 23, _site(spacer_a, i), 1, 0, 80.0 - i, rank=i + 2)
                for i in range(10)
            ],
            "gB": [
                _pred("gB", 5001, 5023, spacer_b + "TGG", 0, 0, 100.0, rank=1),
            ],
            "gC": [],
        }

        comp = compare_predictions(ds, preds, STRICT_PROFILE)
        report = compute_evaluation_metrics(comp, k_values=(1, 5))

        # Micro Recall@1 weights sites equally (1/11); macro Recall@1 weights eligible guides equally ((0.0 + 1.0) / 2)
        assert report.macro_recall_guide_count == 2
        assert set(report.per_guide_recall_at_k.keys()) == {"gA", "gB"}
        assert "gC" not in report.per_guide_recall_at_k
        assert report.per_guide_recall_at_k["gA"][1] == pytest.approx(0.0)
        assert report.per_guide_recall_at_k["gA"][5] == pytest.approx(0.4)
        assert report.per_guide_recall_at_k["gB"][1] == pytest.approx(1.0)

        assert report.recall_at_k[1] == pytest.approx(1.0 / 11.0)
        assert report.macro_recall_at_k[1] == pytest.approx(0.5)
        assert report.recall_at_k[5] == pytest.approx(5.0 / 11.0)
        assert report.macro_recall_at_k[5] == pytest.approx((0.4 + 1.0) / 2.0)

    def test_within_guide_spearman_aggregation_ties_and_edge_cases(self):
        spacers = {
            "g_pos": "GTCACCAATCCTGTCCCTAG",    # 6 sites -> positive rho = +1.0
            "g_neg": "GAGCCACATTAACCGGCCCT",    # 5 sites -> negative rho = -1.0
            "g_small": "GGGGCCACTAGGGACAGGAT",  # 4 sites -> skipped insufficient (<5)
            "g_const_s": "GAGTCCGAGCAGAAGAAGAA",  # 5 sites -> constant scores -> skipped
            "g_const_r": "GGTGAGGGAGGAGAGATGCC",  # 5 sites -> constant reads -> skipped
        }

        def _mut_seq(spacer: str, idx: int) -> str:
            chars = list(spacer)
            chars[idx % 10] = "A" if chars[idx % 10] != "A" else "C"
            return "".join(chars) + "TGG"

        rows = []
        preds = {}
        row_num = 2
        counts = {"g_pos": 6, "g_neg": 5, "g_small": 4, "g_const_s": 5, "g_const_r": 5}
        base_pos = 100
        for gid, cnt in counts.items():
            sp = spacers[gid]
            g_preds = []
            for j in range(cnt):
                seq = _mut_seq(sp, j)
                s_1 = base_pos + 1
                e_1 = base_pos + 23
                if gid == "g_pos":
                    score, reads = 90.0 - j * 5.0, 500 - j * 50
                elif gid == "g_neg":
                    score, reads = 90.0 - j * 5.0, 100 + j * 50
                elif gid == "g_small":
                    score, reads = 80.0 - j * 5.0, 400 - j * 40
                elif gid == "g_const_s":
                    score, reads = 50.0, 100 + j * 20
                else:
                    score, reads = 80.0 - j * 5.0, 100

                rows.append(
                    RawChangeSeqRecord(
                        row_num,
                        "chr1",
                        base_pos,
                        base_pos + 23,
                        gid,
                        reads,
                        "+",
                        seq,
                        f"chr1:{s_1}-{e_1}:+",
                        1,
                        sp + "NGG",
                    )
                )
                g_preds.append(_pred(gid, s_1, e_1, seq, 1, 0, score, rank=j + 1))
                row_num += 1
                base_pos += 100
            preds[gid] = g_preds

        ds = normalize_records(rows)
        comp = compare_predictions(ds, preds, STRICT_PROFILE)
        report = compute_evaluation_metrics(comp, min_within_guide_spearman_samples=5)

        assert report.spearman_is_exploratory is True
        assert "exploratory" in report.spearman_note.lower()
        assert "exploratory" in report.format_summary().lower()

        wg = report.within_guide_spearman
        assert wg is not None
        assert wg.min_matched_sites == 5
        assert wg.eligible_guide_count == 2
        assert wg.skipped_insufficient_count == 1
        assert wg.skipped_constant_count == 2
        assert wg.median == pytest.approx(0.0)
        assert wg.mean == pytest.approx(0.0)
        assert wg.iqr == pytest.approx(1.0)
        assert wg.minimum == pytest.approx(-1.0)
        assert wg.maximum == pytest.approx(1.0)
        assert wg.std == pytest.approx(2.0 ** 0.5)

        status_by_g = {m.guide_id: m.status for m in wg.per_guide}
        assert status_by_g["g_pos"] == "computed"
        assert status_by_g["g_neg"] == "computed"
        assert status_by_g["g_small"] == "insufficient_samples"
        assert status_by_g["g_const_s"] == "constant_scores"
        assert status_by_g["g_const_r"] == "constant_reads"

    def test_evaluation_report_backward_compatibility_and_serialization(self):
        legacy_report = EvaluationReport(
            profile_name="STRICT",
            total_experimental_records=10,
            structural_exclusion_counts={"dna_bulge": 1},
            out_of_profile_gapless_count=2,
            recoverable_count=7,
            recovered_count=7,
            missed_count=0,
            overall_recall=1.0,
            sequence_discrepancy_count=0,
            by_mismatch_count={},
            by_pam_category={},
            by_guide={},
            recall_at_k={1: 0.5},
            spearman_rho=0.4,
            spearman_p_value=0.05,
            spearman_sample_size=7,
            spearman_note="Computed",
        )
        as_dict = legacy_report.to_dict()
        for legacy_key in (
            "profile_name",
            "recoverable_count",
            "recall_at_k",
            "spearman_rho",
            "spearman_p_value",
            "spearman_sample_size",
            "spearman_note",
            "negative_site_caveat",
        ):
            assert legacy_key in as_dict
        assert as_dict["macro_recall_guide_count"] == 0
        assert as_dict["within_guide_spearman"] is None
