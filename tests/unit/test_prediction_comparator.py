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

    def test_standalone_normalize_predictions_parses_offset_without_metadata(self):
        # 1) Offset-bearing RefSeq header without fasta_records/reference_region
        refseq_hit_fwd = _make_hit("ref|NC_000001.11|:1001-2000", 10, Strand.FORWARD, "GTCACCAATCCTGTCCCTAGTGG", 0, 0, 100.0)
        refseq_hit_rev = _make_hit("ref|NC_000001.11|:1001-2000", 50, Strand.REVERSE, "ATCACCAATCCTGTCCCTAGCGG", 1, 0, 80.0)
        # 2) UCSC sliced header without metadata
        ucsc_slice_hit = _make_hit("chr1:1001-2000", 20, Strand.FORWARD, "GTCACCAATCCTGTCCCTAGAGG", 0, 0, 100.0)
        # 3) Full-chromosome header without range suffix (offset must remain 0 -> 1-based pos + 1)
        full_chr_hit = _make_hit("NC_000001.11", 10, Strand.FORWARD, "GTCACCAATCCTGTCCCTAGTGG", 0, 0, 100.0)

        norm_refseq = normalize_predictions("g1", [refseq_hit_fwd, refseq_hit_rev])
        assert norm_refseq[0].chromosome_ucsc == "chr1"
        assert (norm_refseq[0].full_window_start_1based, norm_refseq[0].full_window_end_1based) == (1011, 1033)
        assert (norm_refseq[1].full_window_start_1based, norm_refseq[1].full_window_end_1based) == (1051, 1073)

        norm_ucsc = normalize_predictions("g1", [ucsc_slice_hit])
        assert norm_ucsc[0].chromosome_ucsc == "chr1"
        assert (norm_ucsc[0].full_window_start_1based, norm_ucsc[0].full_window_end_1based) == (1021, 1043)

        norm_full = normalize_predictions("g1", [full_chr_hit])
        assert norm_full[0].chromosome_ucsc == "chr1"
        assert (norm_full[0].full_window_start_1based, norm_full[0].full_window_end_1based) == (11, 33)

    def test_standalone_normalize_predictions_on_real_chr1_region_fasta(self):
        from geneweaver.pipeline.cpu_pipeline import CPUPipeline, PipelineConfig

        repo_root = Path(__file__).resolve().parents[2]
        fasta_path = repo_root / "data" / "raw" / "GRCh38" / "chr1_region.fasta.fa"
        if not fasta_path.exists():
            pytest.skip("Real GRCh38 chr1_region FASTA not present")

        res = CPUPipeline().run(
            PipelineConfig(
                fasta_path=fasta_path,
                guide_sequence="GGTGAGGGAGGAGAGATGCC",
                max_mismatches=4,
                max_seed_mismatches=2,
                canonical_pam_only=True,
                filter_incompatible_pam=True,
                top_k=None,
            )
        )
        assert len(res.hits) > 0

        # Standalone call without fasta_records or reference_region must still emit chr1_region genomic coordinates
        standalone = normalize_predictions("AAVS1_site_11", res)
        explicit_ref = normalize_predictions(
            "AAVS1_site_11",
            res,
            reference_region=ReferenceRegion("chr1", "NC_000001.11", 85401937, 110297579),
        )
        assert standalone == explicit_ref
        for pred in standalone:
            assert pred.chromosome_ucsc == "chr1"
            assert 85401937 <= pred.full_window_start_1based < pred.full_window_end_1based <= 110297579
            assert pred.full_window_end_1based - pred.full_window_start_1based + 1 == 23

    def test_tie_breaker_and_candidate_ranker_parity(self):
        from geneweaver.scoring.candidate_ranker import CandidateRanker

        chrom = "ref|NC_000001.11|:1001-2000"
        seq = "GTCACCAATCCTGTCCCTAGTGG"
        # Same score=50.0 across different mismatch counts, seed counts, positions, and strands
        h_mm2_seed1_fwd = _make_hit(chrom, 40, Strand.FORWARD, seq, mm_count=2, seed_mm=1, score=50.0)
        h_mm2_seed0_rev = _make_hit(chrom, 40, Strand.REVERSE, seq, mm_count=2, seed_mm=0, score=50.0)
        h_mm1_seed1_rev = _make_hit(chrom, 80, Strand.REVERSE, seq, mm_count=1, seed_mm=1, score=50.0)
        h_mm1_seed1_fwd = _make_hit(chrom, 80, Strand.FORWARD, seq, mm_count=1, seed_mm=1, score=50.0)
        # Same chrom, same mm/seed/score=50.0, different start (40 vs 60)
        h_mm1_seed1_early = _make_hit(chrom, 40, Strand.REVERSE, seq, mm_count=1, seed_mm=1, score=50.0)

        unsorted = [
            h_mm2_seed1_fwd,
            h_mm1_seed1_rev,
            h_mm2_seed0_rev,
            h_mm1_seed1_fwd,
            h_mm1_seed1_early,
        ]
        ranked_res = CandidateRanker().rank(unsorted)

        # Both unsorted list and CandidateRankingResult must yield identical rank order matching CandidateRanker
        from_unsorted = normalize_predictions("g1", unsorted)
        from_ranked = normalize_predictions("g1", ranked_res)

        assert from_unsorted == from_ranked
        expected_sig = [
            (h.mismatch_count, h.seed_mismatches, h.protospacer_start + 1001, h.strand.sign)
            for h in ranked_res.hits
        ]
        # Verify via full window + mismatch/seed/strand
        observed_sig = [
            (
                p.mismatch_count,
                p.seed_mismatches,
                p.full_window_start_1based if p.strand == "+" else p.full_window_start_1based + 3,
                p.strand,
            )
            for p in from_unsorted
        ]
        assert observed_sig == expected_sig
        assert [p.rank for p in from_unsorted] == [1, 2, 3, 4, 5]
        # Verify at offset 80 (reverse protospacer starts at 80+3+1001 vs forward at 80+1001)
        assert from_unsorted[0].strand == "-" and from_unsorted[0].full_window_start_1based == 1041
        assert from_unsorted[1].strand == "+" and from_unsorted[1].full_window_start_1based == 1081
        assert from_unsorted[2].strand == "-" and from_unsorted[2].full_window_start_1based == 1081

    def test_coordinate_metadata_precedence_rules(self):
        seq = "GTCACCAATCCTGTCCCTAGTGG"
        embedded_refseq_hit = _make_hit("ref|NC_000001.11|:1001-2000", 10, Strand.FORWARD, seq, 0, 0, 100.0)
        embedded_ucsc_hit = _make_hit("chr1:1001-2000", 10, Strand.FORWARD, seq, 0, 0, 100.0)
        other_chrom_hit = _make_hit("chr2:3001-4000", 10, Strand.FORWARD, seq, 0, 0, 100.0)
        full_chr_hit = _make_hit("NC_000001.11", 10, Strand.FORWARD, seq, 0, 0, 100.0)

        explicit_region = ReferenceRegion("chr1", "NC_000001.11", 7001, 8000)
        explicit_fasta_records = {
            "ref|NC_000001.11|:1001-2000": FastaRecordMetadata("ref|NC_000001.11|:5001-6000", length=1000)
        }

        # 1. Matching explicit fasta_records takes precedence over ReferenceRegion and embedded offset
        p_meta = normalize_predictions(
            "g1",
            [embedded_refseq_hit],
            fasta_records=explicit_fasta_records,
            reference_region=explicit_region,
        )[0]
        assert (p_meta.full_window_start_1based, p_meta.full_window_end_1based) == (5011, 5033)

        # 2. Explicit ReferenceRegion overrides embedded :start-end when matching fasta_records is absent
        p_reg_refseq = normalize_predictions("g1", [embedded_refseq_hit], reference_region=explicit_region)[0]
        p_reg_ucsc = normalize_predictions("g1", [embedded_ucsc_hit], reference_region=explicit_region)[0]
        assert (p_reg_refseq.full_window_start_1based, p_reg_refseq.full_window_end_1based) == (7011, 7033)
        assert (p_reg_ucsc.full_window_start_1based, p_reg_ucsc.full_window_end_1based) == (7011, 7033)

        # Unrelated chromosome still falls back to its own embedded offset rather than non-matching chr1 region
        p_other_chr = normalize_predictions("g1", [other_chrom_hit], reference_region=explicit_region)[0]
        assert p_other_chr.chromosome_ucsc == "chr2"
        assert (p_other_chr.full_window_start_1based, p_other_chr.full_window_end_1based) == (3011, 3033)

        # 3. Embedded :start-end is used when both fasta_records and ReferenceRegion are absent
        p_emb = normalize_predictions("g1", [embedded_refseq_hit])[0]
        assert (p_emb.full_window_start_1based, p_emb.full_window_end_1based) == (1011, 1033)

        # 4. Full-chromosome identifier without embedded coordinates retains zero offset
        p_full = normalize_predictions("g1", [full_chr_hit])[0]
        assert (p_full.full_window_start_1based, p_full.full_window_end_1based) == (11, 33)

    def test_multichromosome_pipeline_evaluation_without_global_region(self, tmp_path: Path):
        from geneweaver.alignment.reverse_complement import reverse_complement
        from geneweaver.evaluation.changeseq_loader import inspect_fasta_reference_scope

        spacer = "GTCACCAATCCTGTCCCTAG"
        target = spacer + "NGG"
        s_chr1 = spacer + "TGG"
        s_chr2_rev = spacer + "AGG"
        s_chrm = "A" + spacer[1:] + "CGG"  # 1 non-seed mismatch -> STRICT + RELAXED
        s_chr3 = spacer + "GGG"

        seq_chr1 = ["T"] * 120
        seq_chr1[20:43] = list(s_chr1)  # 1-based 21..43 (+)

        seq_chr2 = ["T"] * 120
        seq_chr2[50:73] = list(reverse_complement(s_chr2_rev))  # 1-based 51..73 (-)

        seq_chrm = ["T"] * 120
        seq_chrm[30:53] = list(s_chrm)  # 1-based 31..53 (+)

        seq_chr3_slice = ["T"] * 200
        # chr3:501-700 -> local index 20 == 1-based 521..543 (+)
        seq_chr3_slice[20:43] = list(s_chr3)

        fasta_path = tmp_path / "multi_eval.fa"
        fasta_path.write_text(
            ">NC_000001.11 whole chr1\n"
            + "".join(seq_chr1)
            + "\n>chr2 whole chr2\n"
            + "".join(seq_chr2)
            + "\n>chrM whole mito\n"
            + "".join(seq_chrm)
            + "\n>chr3:501-700 sliced chr3\n"
            + "".join(seq_chr3_slice)
            + "\n>NW_003315950.1 alt contig\n"
            + ("A" * 60)
            + "\n",
            encoding="utf-8",
        )

        scope = inspect_fasta_reference_scope(fasta_path)
        assert scope.single_region is None
        assert scope.records_count == 5
        assert scope.supported_chromosomes == ("chr1", "chr2", "chrM", "chr3")
        assert scope.unsupported_contigs == ("NW_003315950.1",)

        rows = [
            RawChangeSeqRecord(2, "chr1", 20, 43, "g1", 500, "+", s_chr1, "chr1:21-43:+", 0, target),
            RawChangeSeqRecord(3, "chr2", 50, 73, "g1", 300, "-", s_chr2_rev, "chr2:51-73:-", 0, target),
            RawChangeSeqRecord(4, "chrM", 30, 53, "g1", 200, "+", s_chrm, "chrM:31-53:+", 1, target),
            RawChangeSeqRecord(5, "chr3", 520, 543, "g1", 100, "+", s_chr3, "chr3:521-543:+", 0, target),
            RawChangeSeqRecord(6, "chr3", 490, 513, "g1", 50, "+", s_chr3, "chr3:491-513:+", 0, target),
            RawChangeSeqRecord(7, "chr4", 20, 43, "g1", 40, "+", s_chr1, "chr4:21-43:+", 0, target),
            RawChangeSeqRecord(8, "chrUn_GL000220v1", 20, 43, "g1", 20, "+", s_chr1, "chrUn_GL000220v1:21-43:+", 0, target),
        ]
        ds = normalize_records(
            rows,
            reference_region=scope.single_region,
            reference_regions=scope.regions_by_chrom,
            unsupported_reference_contigs=scope.unsupported_contigs,
        )
        assert ds.classification_counts[RecordClassification.VALID_GAPLESS] == 4
        assert ds.classification_counts[RecordClassification.PARTIAL_BOUNDARY_OVERLAP] == 1
        assert ds.classification_counts[RecordClassification.OUT_OF_REGION] == 1
        assert ds.classification_counts[RecordClassification.UNSUPPORTED_CONTIG] == 1

        comp = run_pipeline_evaluation(ds, fasta_path, STRICT_PROFILE, chunk_size=200, halo_size=22)
        assert comp.recoverable_count == 4
        assert comp.recovered_count == 4
        assert comp.missed_count == 0
        matched_chroms = {p.experimental.chromosome_ucsc for p in comp.matched_pairs}
        assert matched_chroms == {"chr1", "chr2", "chrM", "chr3"}
