"""Unit tests for CHANGE-seq Table 3 loader, normalization, and classification."""

from pathlib import Path
import openpyxl
import pytest

from geneweaver.alignment.models import Strand
from geneweaver.evaluation.changeseq_loader import (
    DEFAULT_TABLE3_SHEET,
    REFSEQ_TO_UCSC,
    UCSC_TO_REFSEQ,
    classify_pam,
    convert_bed_to_1based,
    load_changeseq_table3,
    normalize_chromosome_to_ucsc,
    normalize_guide_id,
    normalize_records,
    read_changeseq_table3_raw,
)
from geneweaver.evaluation.dataset_models import (
    PAMCategory,
    RELAXED_PROFILE,
    RawChangeSeqRecord,
    RecordClassification,
    ReferenceRegion,
    STRICT_PROFILE,
)


def _write_table3_xlsx(path: Path, rows) -> Path:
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
    for r in rows:
        ws.append(r)
    wb.save(path)
    wb.close()
    return path


class TestCoordinateAndIdentifierHelpers:
    def test_convert_bed_to_1based(self):
        assert convert_bed_to_1based(121343302, 121343325) == (121343303, 121343325)
        with pytest.raises(ValueError, match="negative"):
            convert_bed_to_1based(-1, 20)
        with pytest.raises(ValueError, match="must exceed"):
            convert_bed_to_1based(50, 50)

    def test_chromosome_mapping_ucsc_and_refseq(self):
        assert UCSC_TO_REFSEQ["chr1"] == "NC_000001.11"
        assert REFSEQ_TO_UCSC["NC_000001.11"] == "chr1"
        assert normalize_chromosome_to_ucsc("NC_000001.11") == "chr1"
        assert normalize_chromosome_to_ucsc("ref|NC_000001.11|:85401937-110297579") == "chr1"
        assert normalize_chromosome_to_ucsc("NC_000001.11:85401937-110297579") == "chr1"
        assert normalize_chromosome_to_ucsc("chr1") == "chr1"
        assert normalize_chromosome_to_ucsc("chrX") == "chrX"
        assert normalize_chromosome_to_ucsc("chrM") == "chrM"
        assert normalize_chromosome_to_ucsc("chr7") == "chr7"
        assert normalize_chromosome_to_ucsc("chr1:1001-1300") == "chr1"
        assert normalize_chromosome_to_ucsc("chrX:100-500") == "chrX"
        assert normalize_chromosome_to_ucsc("chrM:1-200") == "chrM"

    def test_guide_id_normalization(self):
        assert normalize_guide_id("AAVS1_site_01") == "AAVS1_site_1"
        assert normalize_guide_id("TRBC1_site_02") == "TRBC1_site_2"
        assert normalize_guide_id("TRAC_site_10") == "TRAC_site_10"

    def test_pam_extraction_and_classification(self):
        assert classify_pam("TGG") == PAMCategory.NGG
        assert classify_pam("AGG") == PAMCategory.NGG
        assert classify_pam("CAG") == PAMCategory.NAG
        assert classify_pam("TGA") == PAMCategory.NGA
        assert classify_pam("GTC") == PAMCategory.OTHER
        assert classify_pam("#NA") == PAMCategory.UNKNOWN
        assert classify_pam("GG") == PAMCategory.UNKNOWN


class TestChangeSeqTable3LoadingAndClassification:
    def test_load_all_classifications_and_preserve_raw_rows(self, tmp_path: Path):
        target = "GTCACCAATCCTGTCCCTAGNGG"  # 20-nt spacer + NGG
        rows = [
            # Row 2: valid gapless, 1 non-seed mm (pos 1) + GAG PAM (distance=2 in Table 3, spacer_mm=1)
            ["chr1", 1000, 1023, "AAVS1_site_1", 120, "+", "ATCACCAATCCTGTCCCTAGGAG", None, "chr1:1001-1023:+", 2, target],
            # Row 3: valid gapless, 2 seed mm (pos 19, 20) + TGG PAM
            ["chr1", 2000, 2023, "AAVS1_site_1", 90, "-", "GTCACCAATCCTGTCCCTCCTGG", None, "chr1:2001-2023:-", 2, target],
            # Row 4: DNA bulge (span=22, '-' in sequence)
            ["chr1", 3000, 3022, "AAVS1_site_1", 40, "+", "GTCACCAATC-TGTCCCTAGTGG", None, "chr1:3001-3022:+", 1, target],
            # Row 5: RNA bulge (span=24, len=24)
            ["chr1", 4000, 4024, "AAVS1_site_1", 30, "+", "GTCACCAATCCTTGTCCCTAGTGG", None, "chr1:4001-4024:+", 1, target],
            # Row 6: Combined indel (span=22, len=24, 2 dashes)
            ["chr1", 5000, 5022, "AAVS1_site_1", 20, "+", "GTC-CCAATC-TGTCCCTTATGGG", None, "chr1:5001-5022:+", 3, target],
            # Row 7: Excel #NAME? corruption
            ["chr1", 6000, 6024, "AAVS1_site_1", 10, "-", "#NAME?", None, "chr1:6001-6024:-", 4, target],
            # Row 8: Partial boundary overlap (region 500..7010)
            ["chr1", 7000, 7023, "AAVS1_site_1", 15, "+", "GTCACCAATCCTGTCCCTAGTGG", None, "chr1:7001-7023:+", 0, target],
            # Row 9: Out of region (chr2)
            ["chr2", 1000, 1023, "AAVS1_site_1", 50, "+", "GTCACCAATCCTGTCCCTAGTGG", None, "chr2:1001-1023:+", 0, target],
        ]
        xlsx = _write_table3_xlsx(tmp_path / "mini_table3.xlsx", rows)

        region = ReferenceRegion("chr1", "NC_000001.11", start_1based=500, end_1based=7010)
        ds = load_changeseq_table3(xlsx, reference_region=region)

        assert ds.total_records == 8
        assert len(ds.raw_records) == 8
        assert [r.source_row for r in ds.raw_records] == list(range(2, 10))
        assert ds.classification_counts[RecordClassification.VALID_GAPLESS] == 2
        assert ds.classification_counts[RecordClassification.DNA_BULGE] == 1
        assert ds.classification_counts[RecordClassification.RNA_BULGE] == 1
        assert ds.classification_counts[RecordClassification.COMBINED_INDEL] == 1
        assert ds.classification_counts[RecordClassification.CORRUPTED_NAME_ERROR] == 1
        assert ds.classification_counts[RecordClassification.PARTIAL_BOUNDARY_OVERLAP] == 1
        assert ds.classification_counts[RecordClassification.OUT_OF_REGION] == 1

        # Verify spacer vs PAM mismatch separation (distance != spacer_mismatch_count)
        r0, r1 = ds.valid_gapless_records
        assert r0.guide_spacer_20 == "GTCACCAATCCTGTCCCTAG"
        assert r0.spacer_mismatch_count == 1
        assert r0.seed_mismatch_count == 0
        assert r0.changeseq_distance == 2  # includes GAG PAM mismatch
        assert r0.pam_sequence == "GAG"
        assert r0.pam_category == PAMCategory.NAG
        assert r0.start_1based == 1001 and r0.end_1based == 1023
        assert r0.strand == Strand.FORWARD

        assert r1.spacer_mismatch_count == 2
        assert r1.seed_mismatch_count == 2  # positions 19 & 20 (seed is 11..20)
        assert r1.pam_category == PAMCategory.NGG
        assert r1.strand == Strand.REVERSE

    def test_strict_and_relaxed_profile_filtering(self):
        spacer = "GTCACCAATCCTGTCCCTAG"
        target = spacer + "NGG"
        def _mutate(positions, pam="AGG"):
            chars = list(spacer)
            for p in positions:
                chars[p] = "A" if chars[p] != "A" else "C"
            return "".join(chars) + pam

        raw_rows = [
            # 4 spacer mm (0,1 non-seed; 18,19 seed), 2 seed mm, NGG -> passes BOTH STRICT & RELAXED
            RawChangeSeqRecord(2, "chr1", 100, 123, "g1", 20, "+", _mutate([0, 1, 18, 19], "AGG"), "chr1:101-123:+", 4, target),
            # 4 spacer mm (0 non-seed; 17,18,19 seed), 3 seed mm, NGG -> fails STRICT (seed>2), passes RELAXED
            RawChangeSeqRecord(3, "chr1", 200, 223, "g1", 20, "+", _mutate([0, 17, 18, 19], "AGG"), "chr1:201-223:+", 4, target),
            # 5 spacer mm (0,1,2,3 non-seed; 19 seed), 1 seed mm, NGG -> fails STRICT, passes RELAXED
            RawChangeSeqRecord(4, "chr1", 300, 323, "g1", 20, "+", _mutate([0, 1, 2, 3, 19], "AGG"), "chr1:301-323:+", 5, target),
            # 2 spacer mm, 0 seed mm, NAG -> fails canonical NGG check
            RawChangeSeqRecord(5, "chr1", 400, 423, "g1", 20, "+", _mutate([0, 1], "CAG"), "chr1:401-423:+", 3, target),
        ]
        ds = normalize_records(raw_rows)
        recs = ds.valid_gapless_records
        assert [(r.spacer_mismatch_count, r.seed_mismatch_count, r.pam_category) for r in recs] == [
            (4, 2, PAMCategory.NGG),
            (4, 3, PAMCategory.NGG),
            (5, 1, PAMCategory.NGG),
            (2, 0, PAMCategory.NAG),
        ]
        strict_ids = {r.raw.source_row for r in ds.recoverable_records(STRICT_PROFILE)}
        relaxed_ids = {r.raw.source_row for r in ds.recoverable_records(RELAXED_PROFILE)}
        assert strict_ids == {2}
        assert relaxed_ids == {2, 3, 4}

    def test_missing_file_and_missing_sheet_raise(self, tmp_path: Path):
        with pytest.raises(FileNotFoundError):
            read_changeseq_table3_raw(tmp_path / "missing.xlsx")
        bad_xlsx = _write_table3_xlsx(tmp_path / "ok.xlsx", [])
        with pytest.raises(KeyError, match="not found"):
            read_changeseq_table3_raw(bad_xlsx, sheet_name="NoSuchSheet")

    def test_real_dataset_denominator_invariants(self):
        repo_root = Path(__file__).resolve().parents[2]
        xlsx_path = repo_root / "data" / "raw" / "CHANGEseq" / "original" / "Supplementary_Tables_2_8.xlsx"
        fasta_path = repo_root / "data" / "raw" / "GRCh38" / "chr1_region.fasta.fa"
        if not xlsx_path.exists() or not fasta_path.exists():
            pytest.skip("Real CHANGE-seq workbook or GRCh38 chr1_region FASTA not present")

        ds = load_changeseq_table3(xlsx_path, reference_fasta=fasta_path)
        assert ds.total_records == 202_043
        assert ds.classification_counts[RecordClassification.VALID_GAPLESS] == 1_273
        assert ds.classification_counts[RecordClassification.DNA_BULGE] == 49
        assert ds.classification_counts[RecordClassification.RNA_BULGE] == 15
        assert ds.classification_counts[RecordClassification.PARTIAL_BOUNDARY_OVERLAP] == 1
        assert ds.classification_counts[RecordClassification.OUT_OF_REGION] == 200_705
        assert len(ds.unique_guides_in_valid_gapless()) == 97
        assert len(ds.recoverable_records(STRICT_PROFILE)) == 82
        assert len(ds.recoverable_records(RELAXED_PROFILE)) == 973
