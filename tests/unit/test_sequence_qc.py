"""Comprehensive test suite for the GeneWeaver FASTA Sequence Quality Control module."""

from pathlib import Path
import pytest

from geneweaver.genomic_parser.records import FastaRecord
from geneweaver.quality_control.models import (
    HomopolymerRun,
    NucleotideCounts,
    QCConfig,
    QCStatus,
    SequenceQCResult,
    SlidingWindowGC,
)
from geneweaver.quality_control.report import (
    generate_batch_qc_report,
    generate_qc_report,
)
from geneweaver.quality_control.sequence_qc import SequenceQC


class TestNormalSequences:
    """Tests QC assessment of standard, well-formed DNA/RNA sequences."""

    def test_balanced_normal_dna_passes_cleanly(self):
        """Standard 100 nt balanced sequence passes all QC checks with PASS status."""
        seq = "ATGC" * 25  # 100 nt, 50% GC, 50% AT, max homopolymer 1
        qc = SequenceQC()
        result = qc.analyze_sequence(seq, sequence_id="test_normal")

        assert result.sequence_id == "test_normal"
        assert result.length == 100
        assert result.status == QCStatus.PASS
        assert result.is_passed is True
        assert result.is_clean_pass is True
        assert len(result.errors) == 0
        assert len(result.warnings) == 0

        # Nucleotide counts
        assert result.counts.a == 25
        assert result.counts.t == 25
        assert result.counts.g == 25
        assert result.counts.c == 25
        assert result.counts.n == 0
        assert result.counts.other_ambiguous == 0
        assert result.counts.invalid_count == 0

        # Percentages
        assert result.percentages.gc_pct == 50.0
        assert result.percentages.at_pct == 50.0
        assert result.percentages.ambiguous_pct == 0.0

        # Homopolymer
        assert result.longest_homopolymer.length == 1

    def test_rna_sequence_normalized_to_dna(self):
        """RNA sequence containing Uracil ('U') is normalized to DNA Thymine ('T')."""
        seq = "AUGC" * 10  # 40 nt RNA
        qc = SequenceQC()
        result = qc.analyze_sequence(seq, sequence_id="rna_test")

        assert result.length == 40
        assert result.counts.t == 10  # 'U' translated to 'T'
        assert result.counts.invalid_count == 0
        assert result.percentages.at_pct == 50.0
        assert result.status == QCStatus.PASS

    def test_multiline_whitespace_normalized(self):
        """Whitespace, newlines, and tabs within sequence are stripped before QC."""
        seq = "  ATGC\nATGC\t\rATGC  "
        qc = SequenceQC()
        result = qc.analyze_sequence(seq)

        assert result.length == 12
        assert result.counts.a == 3
        assert result.counts.t == 3
        assert result.counts.g == 3
        assert result.counts.c == 3


class TestEmptySequences:
    """Tests handling of empty and whitespace-only sequence inputs."""

    def test_empty_sequence_fails_qc(self):
        """Empty string fails QC with FAIL status and explicit error message."""
        qc = SequenceQC()
        result = qc.analyze_sequence("", sequence_id="empty_seq")

        assert result.length == 0
        assert result.status == QCStatus.FAIL
        assert result.is_passed is False
        assert any("empty" in err.lower() for err in result.errors)
        assert result.percentages.gc_pct == 0.0
        assert result.percentages.at_pct == 0.0
        assert result.longest_homopolymer.length == 0
        assert result.sliding_window_gc.total_windows == 0

    def test_whitespace_only_sequence_fails_qc(self):
        """Sequence with only whitespace normalizes to empty and fails QC."""
        qc = SequenceQC()
        result = qc.analyze_sequence("   \n\t\r  ", sequence_id="whitespace_only")

        assert result.length == 0
        assert result.status == QCStatus.FAIL
        assert any("empty" in err.lower() for err in result.errors)


class TestHomopolymerRuns:
    """Tests identification of homopolymer runs and threshold alerts."""

    def test_all_a_sequence(self):
        """Homopolymeric all-A sequence produces 100% AT, 0% GC, and homopolymer alert."""
        seq = "A" * 50
        qc = SequenceQC()
        result = qc.analyze_sequence(seq, sequence_id="all_a")

        assert result.length == 50
        assert result.counts.a == 50
        assert result.percentages.at_pct == 100.0
        assert result.percentages.gc_pct == 0.0

        # Longest homopolymer
        assert result.longest_homopolymer.nucleotide == "A"
        assert result.longest_homopolymer.length == 50
        assert result.longest_homopolymer.start_position == 0

        # Warnings expected: low GC (<20%) and long homopolymer (>8)
        assert result.status == QCStatus.WARNING
        assert any("homopolymer" in w.lower() for w in result.warnings)
        assert any("gc" in w.lower() for w in result.warnings)

    def test_all_g_sequence(self):
        """Homopolymeric all-G sequence produces 100% GC, 0% AT, and homopolymer alert."""
        seq = "G" * 40
        qc = SequenceQC()
        result = qc.analyze_sequence(seq, sequence_id="all_g")

        assert result.length == 40
        assert result.counts.g == 40
        assert result.percentages.gc_pct == 100.0
        assert result.percentages.at_pct == 0.0

        # Longest homopolymer
        assert result.longest_homopolymer.nucleotide == "G"
        assert result.longest_homopolymer.length == 40
        assert result.longest_homopolymer.start_position == 0

        assert result.status == QCStatus.WARNING
        assert any("homopolymer" in w.lower() for w in result.warnings)
        assert any("gc" in w.lower() for w in result.warnings)

    def test_all_t_sequence(self):
        """Homopolymeric all-T sequence produces 100% AT, 0% GC, and homopolymer alert."""
        seq = "T" * 35
        qc = SequenceQC()
        result = qc.analyze_sequence(seq, sequence_id="all_t")

        assert result.length == 35
        assert result.counts.t == 35
        assert result.percentages.at_pct == 100.0
        assert result.percentages.gc_pct == 0.0

        # Longest homopolymer
        assert result.longest_homopolymer.nucleotide == "T"
        assert result.longest_homopolymer.length == 35
        assert result.longest_homopolymer.start_position == 0

        assert result.status == QCStatus.WARNING
        assert any("homopolymer" in w.lower() for w in result.warnings)
        assert any("gc" in w.lower() for w in result.warnings)

    def test_all_c_sequence(self):
        """Homopolymeric all-C sequence produces 100% GC, 0% AT, and homopolymer alert."""
        seq = "C" * 45
        qc = SequenceQC()
        result = qc.analyze_sequence(seq, sequence_id="all_c")

        assert result.length == 45
        assert result.counts.c == 45
        assert result.percentages.gc_pct == 100.0
        assert result.percentages.at_pct == 0.0

        # Longest homopolymer
        assert result.longest_homopolymer.nucleotide == "C"
        assert result.longest_homopolymer.length == 45
        assert result.longest_homopolymer.start_position == 0

        assert result.status == QCStatus.WARNING
        assert any("homopolymer" in w.lower() for w in result.warnings)
        assert any("gc" in w.lower() for w in result.warnings)

    def test_multiple_homopolymers_equal_length_tie_breaking(self):
        """When multiple homopolymers share max length, first in sequence is primary and all are in tied_longest."""
        # 10 'A's followed by 10 'G's
        seq = ("A" * 10) + ("G" * 10)
        qc = SequenceQC()
        result = qc.analyze_sequence(seq, sequence_id="tied_runs")

        assert result.longest_homopolymer.length == 10
        assert result.longest_homopolymer.nucleotide == "A"
        assert result.longest_homopolymer.start_position == 0

        # Both tied runs are recorded in tied_longest_homopolymers
        assert len(result.tied_longest_homopolymers) == 2
        assert result.tied_longest_homopolymers[0].nucleotide == "A"
        assert result.tied_longest_homopolymers[0].start_position == 0
        assert result.tied_longest_homopolymers[1].nucleotide == "G"
        assert result.tied_longest_homopolymers[1].start_position == 10

    def test_multiple_homopolymers_longest_identified(self):
        """Correctly identifies the longest homopolymer and its exact offset among multiple runs."""
        # AA (2) + GGG (3) + CCCCCCC (7 at pos 5) + TT (2)
        seq = "AAGGGCCCCCCCTT"
        qc = SequenceQC()
        result = qc.analyze_sequence(seq, sequence_id="multi_hp")

        assert result.longest_homopolymer.nucleotide == "C"
        assert result.longest_homopolymer.length == 7
        assert result.longest_homopolymer.start_position == 5

    def test_homopolymer_threshold_custom_config(self):
        """Custom max_homopolymer_length threshold flags runs exceeding configured limit."""
        seq = "TCG" * 10 + "AAAAAA" + "TCG" * 10  # 6x 'A' run, surrounded by non-A
        config = QCConfig(max_homopolymer_length=5)
        qc = SequenceQC(config=config)
        result = qc.analyze_sequence(seq)

        assert result.longest_homopolymer.length == 6
        assert any("homopolymer" in w.lower() for w in result.warnings)


class TestAmbiguousNucleotides:
    """Tests recognition and threshold validation for ambiguous IUPAC nucleotides."""

    def test_ambiguous_nucleotides_n_and_iupac(self):
        """Correctly counts 'N' and extended IUPAC ambiguity codes."""
        # 10 canonical + 4 'N' + 6 IUPAC (R, Y, S, W, K, M) = 20 nt
        seq = "ACGTACGTAC" + "NNNN" + "RYSWKM"
        qc = SequenceQC()
        result = qc.analyze_sequence(seq, sequence_id="ambiguous_test")

        assert result.length == 20
        assert result.counts.canonical_count == 10
        assert result.counts.n == 4
        assert result.counts.other_ambiguous == 6
        assert result.counts.ambiguous_count == 10
        assert result.counts.invalid_count == 0

        assert result.percentages.n_pct == 20.0
        assert result.percentages.ambiguous_pct == 50.0

    def test_high_ambiguous_content_triggers_warning(self):
        """Ambiguous base percentage exceeding threshold triggers WARNING status."""
        seq = "ACGT" * 15 + "N" * 20  # 20/80 = 25% ambiguous > 5% default
        qc = SequenceQC()
        result = qc.analyze_sequence(seq)

        assert result.status == QCStatus.WARNING
        assert any("ambiguous" in w.lower() for w in result.warnings)

    def test_disallow_ambiguity_fails_qc(self):
        """When allow_ambiguity=False, 'N' and IUPAC codes are treated as invalid characters."""
        seq = "ACGTACGTNN"
        config = QCConfig(allow_ambiguity=False)
        qc = SequenceQC(config=config)
        result = qc.analyze_sequence(seq)

        assert result.status == QCStatus.FAIL
        assert result.is_passed is False
        assert "N" in result.invalid_characters
        assert any("invalid character" in err.lower() for err in result.errors)


class TestInvalidCharacters:
    """Tests detection and reporting of invalid non-nucleotide characters."""

    def test_invalid_characters_detected_and_fails_qc(self):
        """Invalid characters (digits, punctuation, unsupported letters) cause FAIL status."""
        seq = "ACGT123X-!ACGT"
        qc = SequenceQC()
        result = qc.analyze_sequence(seq, sequence_id="invalid_test")

        assert result.status == QCStatus.FAIL
        assert result.is_passed is False
        assert result.counts.invalid_count == 6
        assert set(result.invalid_characters) == {"1", "2", "3", "X", "-", "!"}
        assert any("invalid character" in err.lower() for err in result.errors)

    def test_valid_bases_still_counted_with_invalid_characters(self):
        """Canonical bases are counted accurately even when invalid characters are present."""
        seq = "AAAA1111CCCC"
        qc = SequenceQC()
        result = qc.analyze_sequence(seq)

        assert result.counts.a == 4
        assert result.counts.c == 4
        assert result.counts.invalid_count == 4
        assert result.counts.invalid_characters["1"] == 4


class TestPercentageCalculations:
    """Tests exactness and bounds of composition percentage calculations."""

    def test_percentage_calculations_exactness(self):
        """Calculates exact GC, AT, and ambiguous percentages for verified sequences."""
        # 3 A, 3 G, 3 C, 1 T (total 10)
        seq = "AAAGGGCCCT"
        qc = SequenceQC()
        result = qc.analyze_sequence(seq)

        assert result.percentages.gc_pct == 60.0
        assert result.percentages.at_pct == 40.0
        assert result.percentages.ambiguous_pct == 0.0
        assert result.percentages.n_pct == 0.0

    def test_percentages_with_ambiguous_bases(self):
        """Calculates percentages accurately in the presence of ambiguous bases."""
        # 1 A, 1 C, 1 G, 1 T, 2 N (total 6)
        seq = "ACGTNN"
        qc = SequenceQC()
        result = qc.analyze_sequence(seq)

        assert result.percentages.gc_pct == 33.33
        assert result.percentages.at_pct == 33.33
        assert result.percentages.ambiguous_pct == 33.33
        assert result.percentages.n_pct == 33.33

    def test_percentage_denominator_is_total_length(self):
        """Verifies denominator policy: total sequence length is the denominator for all composition %."""
        # 2 GC bases (1 G, 1 C), 2 AT bases (1 A, 1 T), 6 N bases -> total length 10
        seq = "GCAT" + "NNNNNN"
        qc = SequenceQC()
        result = qc.analyze_sequence(seq)

        # Denominator is 10:
        # GC% = 2 / 10 = 20.0%
        # AT% = 2 / 10 = 20.0%
        # Ambiguous% = 6 / 10 = 60.0%
        assert result.percentages.gc_pct == 20.0
        assert result.percentages.at_pct == 20.0
        assert result.percentages.ambiguous_pct == 60.0
        assert result.percentages.n_pct == 60.0

        # Canonical GC% strictly among canonical bases (2 GC / 4 canonical = 50.0%)
        assert result.percentages.canonical_gc_pct == 50.0


class TestSlidingWindowGC:
    """Tests sliding-window GC content computation across configurable parameters."""

    def test_sliding_window_gc_min_max_mean(self):
        """Computes localized GC content extremes and mean across sliding windows."""
        # 20 nt AT (0% GC) followed by 20 nt GC (100% GC) = 40 nt total
        seq = ("A" * 20) + ("G" * 20)
        config = QCConfig(window_size=20, window_step=1)
        qc = SequenceQC(config=config)
        result = qc.analyze_sequence(seq)

        sw = result.sliding_window_gc
        assert sw.window_size == 20
        assert sw.step == 1
        assert sw.total_windows == 21  # 40 - 20 + 1

        # First window is all-A (0.0% GC), last window is all-G (100.0% GC)
        assert sw.min_gc == 0.0
        assert sw.max_gc == 100.0
        assert 0.0 < sw.mean_gc < 100.0

    def test_sliding_window_with_custom_step(self):
        """Custom step size increments sliding window offset accordingly."""
        seq = "ACGT" * 25  # 100 nt
        config = QCConfig(window_size=20, window_step=5)
        qc = SequenceQC(config=config)
        result = qc.analyze_sequence(seq)

        sw = result.sliding_window_gc
        expected_windows = len(range(0, 100 - 20 + 1, 5))
        assert sw.total_windows == expected_windows

    def test_sequence_shorter_than_window_size(self):
        """Sequence shorter than window_size gracefully evaluates as single window."""
        seq = "ACGTACGT"  # 8 nt, window_size 50
        config = QCConfig(window_size=50)
        qc = SequenceQC(config=config)
        result = qc.analyze_sequence(seq)

        sw = result.sliding_window_gc
        assert sw.total_windows == 1
        assert sw.min_gc == 50.0
        assert sw.max_gc == 50.0
        assert sw.mean_gc == 50.0

    def test_window_size_equal_to_sequence_length(self):
        """Window size exactly equal to sequence length evaluates exactly 1 window."""
        seq = "ACGTACGT"  # 8 nt
        config = QCConfig(window_size=8)
        qc = SequenceQC(config=config)
        result = qc.analyze_sequence(seq)

        sw = result.sliding_window_gc
        assert sw.total_windows == 1
        assert sw.min_gc == 50.0
        assert sw.max_gc == 50.0
        assert sw.mean_gc == 50.0

    def test_window_size_one_evaluates_individual_bases(self):
        """Window size of 1 evaluates every base independently (0% for AT, 100% for GC)."""
        seq = "ACGT"  # 4 nt, window_size 1
        config = QCConfig(window_size=1)
        qc = SequenceQC(config=config)
        result = qc.analyze_sequence(seq)

        sw = result.sliding_window_gc
        assert sw.total_windows == 4
        # A=0, C=100, G=100, T=0
        assert sw.window_values == (0.0, 100.0, 100.0, 0.0)
        assert sw.min_gc == 0.0
        assert sw.max_gc == 100.0
        assert sw.mean_gc == 50.0

    def test_window_size_greater_than_sequence_length_safe_fallback(self):
        """Window size larger than sequence length safely evaluates entire sequence."""
        seq = "GGCC"  # 4 nt, window_size 100
        config = QCConfig(window_size=100)
        qc = SequenceQC(config=config)
        result = qc.analyze_sequence(seq)

        sw = result.sliding_window_gc
        assert sw.total_windows == 1
        assert sw.min_gc == 100.0
        assert sw.max_gc == 100.0
        assert sw.mean_gc == 100.0


class TestLengthBoundaries:
    """Tests validation of sequence length boundaries (min, max, exact)."""

    def test_min_length_boundary_failure(self):
        """Sequence below configurable min_length fails QC."""
        seq = "ACGTACGT"  # 8 nt
        config = QCConfig(min_length=20)
        qc = SequenceQC(config=config)
        result = qc.analyze_sequence(seq)

        assert result.status == QCStatus.FAIL
        assert result.is_passed is False
        assert any("below minimum threshold" in err.lower() for err in result.errors)

    def test_max_length_boundary_failure(self):
        """Sequence exceeding configurable max_length fails QC."""
        seq = "ACGT" * 30  # 120 nt
        config = QCConfig(max_length=100)
        qc = SequenceQC(config=config)
        result = qc.analyze_sequence(seq)

        assert result.status == QCStatus.FAIL
        assert result.is_passed is False
        assert any("exceeds maximum threshold" in err.lower() for err in result.errors)

    def test_exact_boundary_lengths_pass(self):
        """Sequences matching exact min and max boundaries pass validation."""
        seq = "ACGT" * 25  # 100 nt
        config = QCConfig(min_length=100, max_length=100)
        qc = SequenceQC(config=config)
        result = qc.analyze_sequence(seq)

        assert result.status == QCStatus.PASS
        assert result.is_passed is True

    def test_invalid_config_bounds_raise_value_error(self):
        """QCConfig validates bounds and raises ValueError for nonsensical configurations."""
        with pytest.raises(ValueError, match="negative"):
            QCConfig(min_length=-5)

        with pytest.raises(ValueError, match="cannot be less"):
            QCConfig(min_length=100, max_length=50)

        with pytest.raises(ValueError, match="window_size"):
            QCConfig(window_size=0)

        with pytest.raises(ValueError, match="window_step"):
            QCConfig(window_step=0)

        with pytest.raises(ValueError, match="GC bounds"):
            QCConfig(min_gc_pct=90.0, max_gc_pct=20.0)


class TestQCReportOutput:
    """Tests formatting and completeness of readable text QC reports."""

    def test_qc_report_output_contains_all_sections(self):
        """Text QC report contains all required sections, metrics, and banners."""
        seq = "ACGT" * 25
        qc = SequenceQC()
        result = qc.analyze_sequence(seq, sequence_id="chr1_promoter")
        report_text = generate_qc_report(result)

        assert "GeneWeaver FASTA Sequence Quality Control Report" in report_text
        assert "chr1_promoter" in report_text
        assert "100 nt" in report_text
        assert "[PASS]" in report_text
        assert "Nucleotide Composition:" in report_text
        assert "Key Metrics:" in report_text
        assert "Sliding-Window GC" in report_text
        assert "Diagnostic Findings:" in report_text
        assert "Errors (0):   None" in report_text
        assert "Warnings (0): None" in report_text

    def test_qc_report_with_errors_and_warnings(self):
        """Text report clearly displays formatted error and warning items."""
        # Contains invalid characters and long homopolymer
        seq = "A" * 15 + "123" + "C" * 15
        qc = SequenceQC()
        result = qc.analyze_sequence(seq, sequence_id="problematic_seq")
        report_text = generate_qc_report(result)

        assert "[FAIL]" in report_text
        assert "Errors (1):" in report_text
        assert "[!] Detected 3 invalid character(s)" in report_text
        assert "Warnings (" in report_text

    def test_batch_qc_report(self):
        """Batch QC report aggregates multiple sequence results into a formatted table."""
        qc = SequenceQC()
        r1 = qc.analyze_sequence("ACGT" * 25, sequence_id="seq_1")
        r2 = qc.analyze_sequence("A" * 50, sequence_id="seq_2")
        r3 = qc.analyze_sequence("12345", sequence_id="seq_3")

        batch_report = generate_batch_qc_report([r1, r2, r3])

        assert "FASTA Sequence Quality Control Summary" in batch_report
        assert "Total Sequences Analyzed:  3" in batch_report
        assert "PASS: 1 | WARNING: 1 | FAIL: 1" in batch_report
        assert "seq_1" in batch_report
        assert "seq_2" in batch_report
        assert "seq_3" in batch_report
        assert "[PASS]" in batch_report
        assert "[WARNING]" in batch_report
        assert "[FAIL]" in batch_report


class TestFastaIntegration:
    """Tests integration of SequenceQC with FastaRecord and FastaReader."""

    def test_qc_integration_with_fasta_record(self):
        """Analyzes a FastaRecord instance directly."""
        record = FastaRecord(
            identifier="chrX_scaffold",
            sequence="ATGCATGCATGCATGC",
            description="Chromosome X scaffold sequence",
        )
        qc = SequenceQC()
        result = qc.analyze_record(record)

        assert result.sequence_id == "chrX_scaffold"
        assert result.length == 16
        assert result.status == QCStatus.PASS

    def test_qc_integration_with_fasta_file(self, tmp_path: Path):
        """Analyzes all records from an on-disk multi-record FASTA file."""
        fasta_file = tmp_path / "multi_test.fa"
        fasta_file.write_text(
            ">seq1 Clean sequence\n"
            "ACGTACGTACGTACGT\n"
            ">seq2 High homopolymer sequence\n"
            "AAAAAAAAAAAAAAAA\n",
            encoding="utf-8",
        )

        qc = SequenceQC()
        results = qc.analyze_fasta_file(fasta_file)

        assert len(results) == 2
        assert results[0].sequence_id == "seq1"
        assert results[0].status == QCStatus.PASS
        assert results[1].sequence_id == "seq2"
        assert results[1].status == QCStatus.WARNING


class TestLargeSequenceHandling:
    """Tests QC analysis performance and memory efficiency on large genomic sequences."""

    def test_large_sequence_100k_nt_performance_and_accuracy(self):
        """Processes 100,000 nt sequence rapidly and computes accurate composition metrics."""
        # 100,000 nt sequence (25,000 repetitions of 'ACGT')
        block = "ACGT" * 25_000
        qc = SequenceQC(config=QCConfig(window_size=100, window_step=1))
        result = qc.analyze_sequence(block, sequence_id="chr1_large_100k")

        assert result.length == 100_000
        assert result.counts.a == 25_000
        assert result.counts.t == 25_000
        assert result.counts.g == 25_000
        assert result.counts.c == 25_000
        assert result.counts.canonical_count == 100_000
        assert result.percentages.gc_pct == 50.0
        assert result.percentages.at_pct == 50.0

        # Homopolymer should be 1
        assert result.longest_homopolymer.length == 1

        # Sliding window GC should have (100000 - 100 + 1) = 99,901 windows
        assert result.sliding_window_gc.total_windows == 99_901
        assert result.sliding_window_gc.min_gc == 50.0
        assert result.sliding_window_gc.max_gc == 50.0
        assert result.sliding_window_gc.mean_gc == 50.0
        assert result.status == QCStatus.PASS

    def test_large_sequence_homopolymer_and_gc_consistency(self):
        """Detects long homopolymer embedded in a large sequence without performance degradation."""
        # 50,000 nt balanced + 20 'A' homopolymer + 50,000 nt balanced
        seq = ("ACGT" * 12_500) + ("A" * 20) + ("ACGT" * 12_500)
        qc = SequenceQC()
        result = qc.analyze_sequence(seq, sequence_id="chr_hp_embedded")

        assert result.length == 100_020
        assert result.longest_homopolymer.nucleotide == "A"
        # "ACGT" ends with T, followed by 20 A's, followed by "ACGT" which starts with A -> 21 consecutive A's!
        assert result.longest_homopolymer.length == 21
        assert result.longest_homopolymer.start_position == 50_000
        assert result.status == QCStatus.WARNING
        assert any("homopolymer" in w.lower() for w in result.warnings)
