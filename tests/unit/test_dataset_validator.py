"""Unit tests for CHANGE-seq dataset validation, duplicates, and reference parity."""

from pathlib import Path
import pytest

from geneweaver.alignment.reverse_complement import reverse_complement
from geneweaver.evaluation.changeseq_loader import normalize_records
from geneweaver.evaluation.dataset_models import RawChangeSeqRecord, RecordClassification
from geneweaver.evaluation.dataset_validator import validate_changeseq_dataset


class TestDatasetValidator:
    def test_detects_intra_guide_duplicates_and_cross_guide_shared_coordinates(self):
        t1 = "GTCACCAATCCTGTCCCTAGNGG"
        t2 = "GGGGCCACTAGGGACAGGATNGG"
        rows = [
            # Duplicate within g1
            RawChangeSeqRecord(2, "chr1", 100, 123, "g1", 50, "+", "GTCACCAATCCTGTCCCTAGTGG", "chr1:101-123:+", 0, t1),
            RawChangeSeqRecord(3, "chr1", 100, 123, "g1", 40, "+", "GTCACCAATCCTGTCCCTAGTGG", "chr1:101-123:+", 0, t1),
            # Cross-guide shared locus between g1 and g2
            RawChangeSeqRecord(4, "chr1", 500, 523, "g1", 30, "-", "GTCACCAATCCTGTCCCTAGCGG", "chr1:501-523:-", 0, t1),
            RawChangeSeqRecord(5, "chr1", 500, 523, "g2", 25, "-", "GTCACCAATCCTGTCCCTAGCGG", "chr1:501-523:-", 4, t2),
            # Corrupted #NAME? row and mismatched coord string row
            RawChangeSeqRecord(6, "chr1", 700, 724, "g1", 10, "+", "#NAME?", "chr1:701-724:+", 4, t1),
            RawChangeSeqRecord(7, "chr1", 900, 923, "g1", 10, "+", "GTCACCAATCCTGTCCCTAGAGG", "chr1:900-923:+", 0, t1),
        ]
        ds = normalize_records(rows)
        report = validate_changeseq_dataset(ds)

        assert report.total_records == 6
        assert report.intra_guide_duplicate_count == 1
        assert report.intra_guide_duplicates == (("g1", "chr1", 101, 123, "+"),)
        assert report.cross_guide_shared_locus_count == 1
        assert report.cross_guide_shared_loci == {("chr1", 501, 523, "-"): ("g1", "g2")}
        assert report.corrupted_rows == (6,)
        assert report.coordinate_string_mismatch_rows == (7,)
        assert report.classification_counts[RecordClassification.CORRUPTED_NAME_ERROR] == 1

    def test_sequence_parity_streaming_forward_and_reverse(self, tmp_path: Path):
        # Construct RefSeq chr1 sub-region [1001, 1200]
        fwd_target = "GTCACCAATCCTGTCCCTAGTGG"  # 23 nt at 0-based [10, 33) -> genomic 1-based [1011, 1033]
        rev_target = "AAACCCGGGTTTAAACCCGGTGG"  # reverse strand target at [60, 83) -> genomic [1061, 1083]
        seq_list = ["A"] * 200
        for i, ch in enumerate(fwd_target):
            seq_list[10 + i] = ch
        for i, ch in enumerate(reverse_complement(rev_target)):
            seq_list[60 + i] = ch
        fasta_path = tmp_path / "chr1_slice.fa"
        fasta_path.write_text(
            ">ref|NC_000001.11|:1001-1200 synthetic slice\n" + "".join(seq_list) + "\n",
            encoding="utf-8",
        )

        tgt = "GTCACCAATCCTGTCCCTAGNGG"
        rows = [
            RawChangeSeqRecord(2, "chr1", 1010, 1033, "g1", 100, "+", fwd_target, "chr1:1011-1033:+", 0, tgt),
            RawChangeSeqRecord(3, "chr1", 1060, 1083, "g1", 80, "-", rev_target, "chr1:1061-1083:-", 6, tgt),
            # Deliberate sequence parity mismatch
            RawChangeSeqRecord(4, "chr1", 1010, 1033, "g2", 50, "+", "TTTTTTTTTTTTTTTTTTTTTGG", "chr1:1011-1033:+", 6, tgt),
        ]
        ds = normalize_records(rows)
        report = validate_changeseq_dataset(ds, reference_fasta=fasta_path)

        assert report.parity_checked == 3
        assert report.parity_matched == 2
        assert len(report.parity_mismatches) == 1
        assert report.parity_mismatches[0].source_row == 4
        assert not report.is_parity_clean

    def test_sequence_parity_on_ucsc_sliced_fasta_header(self, tmp_path: Path):
        fwd_target = "GTCACCAATCCTGTCCCTAGTGG"  # 23 nt at [10, 33) -> 1-based [1011, 1033]
        rev_target = "AAACCCGGGTTTAAACCCGGTGG"  # 23 nt at [60, 83) -> 1-based [1061, 1083]
        seq_list = ["A"] * 200
        for i, ch in enumerate(fwd_target):
            seq_list[10 + i] = ch
        for i, ch in enumerate(reverse_complement(rev_target)):
            seq_list[60 + i] = ch
        fasta_path = tmp_path / "ucsc_chr1_slice.fa"
        fasta_path.write_text(
            ">chr1:1001-1200 synthetic ucsc region\n" + "".join(seq_list) + "\n",
            encoding="utf-8",
        )

        tgt = "GTCACCAATCCTGTCCCTAGNGG"
        rows = [
            RawChangeSeqRecord(2, "chr1", 1010, 1033, "g1", 100, "+", fwd_target, "chr1:1011-1033:+", 0, tgt),
            RawChangeSeqRecord(3, "chr1", 1060, 1083, "g1", 80, "-", rev_target, "chr1:1061-1083:-", 6, tgt),
        ]
        ds = normalize_records(rows)
        report = validate_changeseq_dataset(ds, reference_fasta=fasta_path)

        assert report.parity_checked == 2
        assert report.parity_matched == 2
        assert report.is_parity_clean
