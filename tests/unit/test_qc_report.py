"""Unit tests for the GeneWeaver FASTA Quality Control reporting module."""

from geneweaver.quality_control.models import (
    CompositionPercentages,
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


class TestSingleQCReport:
    """Tests text report generation for individual SequenceQCResult instances."""

    def test_generate_qc_report_clean_pass(self):
        """Clean passing sequence produces report with [PASS] banner and 0 findings."""
        qc = SequenceQC()
        result = qc.analyze_sequence("ACGT" * 25, sequence_id="chr1_clean")
        report = generate_qc_report(result)

        assert "GeneWeaver FASTA Sequence Quality Control Report" in report
        assert "Sequence Identifier:  chr1_clean" in report
        assert "Sequence Length:      100 nt" in report
        assert "Overall Status:        [PASS]" in report
        assert "Adenine (A):               25  ( 25.00%)" in report
        assert "Thymine (T):               25  ( 25.00%)" in report
        assert "Guanine (G):               25  ( 25.00%)" in report
        assert "Cytosine (C):              25  ( 25.00%)" in report
        assert "GC Content:" in report
        assert "50.00%" in report
        assert "AT Content:" in report
        assert "Ambiguous Content:" in report
        assert "Longest Homopolymer: 1 nt ('A' at pos 0)" in report
        assert "Sliding-Window GC (window=50, step=1):" in report
        assert "Errors (0):   None" in report
        assert "Warnings (0): None" in report

    def test_generate_qc_report_warning_status(self):
        """Report for sequence with warnings renders [WARNING] status and warning details."""
        qc = SequenceQC()
        # High homopolymer + extreme GC content
        result = qc.analyze_sequence("G" * 50, sequence_id="chr2_poly_g")
        report = generate_qc_report(result)

        assert "Sequence Identifier:  chr2_poly_g" in report
        assert "Overall Status:        [WARNING]" in report
        assert "Longest Homopolymer: 50 nt ('G' at pos 0)" in report
        assert "Warnings (" in report
        assert "[*] Long homopolymer run detected" in report
        assert "[*] High GC content" in report
        assert "Errors (0):   None" in report

    def test_generate_qc_report_fail_status(self):
        """Report for sequence with errors renders [FAIL] status and itemized errors."""
        qc = SequenceQC()
        result = qc.analyze_sequence("ACGT123X-!ACGT", sequence_id="chr3_corrupt")
        report = generate_qc_report(result)

        assert "Sequence Identifier:  chr3_corrupt" in report
        assert "Overall Status:        [FAIL]" in report
        assert "Errors (" in report
        assert "[!] Detected 6 invalid character(s)" in report

    def test_no_misleading_pass_status_when_errors_exist(self):
        """Guarantees that a report cannot display [PASS] if validation errors are present."""
        # Intentionally craft a mismatched result with status=PASS but errors present
        result = SequenceQCResult(
            sequence_id="spoofed_pass",
            length=10,
            status=QCStatus.PASS,
            counts=NucleotideCounts(invalid_characters={"X": 2}),
            percentages=CompositionPercentages(gc_pct=0.0, at_pct=0.0, ambiguous_pct=0.0, n_pct=0.0),
            longest_homopolymer=HomopolymerRun(nucleotide="", length=0, start_position=0),
            errors=("Invalid character 'X' detected",),
        )

        report = generate_qc_report(result)
        # Must report [FAIL] despite result.status saying PASS
        assert "Overall Status:        [FAIL]" in report
        assert "[PASS]" not in report
        assert "Errors (1):" in report
        assert "[!] Invalid character 'X' detected" in report

    def test_generate_qc_report_empty_sequence(self):
        """Empty sequence generates report with zeroed composition and explicit error."""
        qc = SequenceQC()
        result = qc.analyze_sequence("", sequence_id="chr_empty")
        report = generate_qc_report(result)

        assert "Sequence Identifier:  chr_empty" in report
        assert "Sequence Length:      0 nt" in report
        assert "Overall Status:        [FAIL]" in report
        assert "GC Content:" in report
        assert "0.00%" in report
        assert "AT Content:" in report
        assert "Longest Homopolymer: None (0 nt)" in report
        assert "[!] Sequence is empty (0 nt)." in report

    def test_generate_qc_report_custom_width(self):
        """Report adapts divider bar lengths according to custom width parameter."""
        qc = SequenceQC()
        result = qc.analyze_sequence("ACGT", sequence_id="short_seq")
        report_80 = generate_qc_report(result, width=80)
        report_100 = generate_qc_report(result, width=100)

        # Check line lengths of separator bars
        lines_80 = report_80.splitlines()
        lines_100 = report_100.splitlines()

        assert len(lines_80[0]) == 80
        assert len(lines_100[0]) == 100


class TestBatchQCReport:
    """Tests text report formatting for multi-record batch summaries."""

    def test_generate_batch_qc_report_multi_record(self):
        """Batch summary aggregates counts, status breakdown, and tabular row formatting."""
        qc = SequenceQC()
        r1 = qc.analyze_sequence("ACGT" * 25, sequence_id="chr1_clean")
        r2 = qc.analyze_sequence("A" * 50, sequence_id="chr2_poly_a")
        r3 = qc.analyze_sequence("INVALID123", sequence_id="chr3_invalid")

        batch_report = generate_batch_qc_report(
            [r1, r2, r3], title="Custom Multi-Record QC Summary"
        )

        assert "Custom Multi-Record QC Summary" in batch_report
        assert "Total Sequences Analyzed:  3" in batch_report
        assert "Total Base Pairs Scanned:  160 bp" in batch_report
        assert "Status Breakdown:          PASS: 1 | WARNING: 1 | FAIL: 1" in batch_report
        assert "chr1_clean" in batch_report
        assert "chr2_poly_a" in batch_report
        assert "chr3_invalid" in batch_report
        assert "[PASS]" in batch_report
        assert "[WARNING]" in batch_report
        assert "[FAIL]" in batch_report
        assert "Summary: 1/3 sequences passed completely clean." in batch_report

    def test_generate_batch_qc_report_no_misleading_pass(self):
        """Batch summary overrides misleading PASS status when errors are present."""
        result_with_error = SequenceQCResult(
            sequence_id="spoofed_pass",
            length=10,
            status=QCStatus.PASS,
            counts=NucleotideCounts(invalid_characters={"X": 2}),
            percentages=CompositionPercentages(gc_pct=0.0, at_pct=0.0, ambiguous_pct=0.0, n_pct=0.0),
            longest_homopolymer=HomopolymerRun(nucleotide="", length=0, start_position=0),
            errors=("Fatal corruption detected",),
        )

        batch_report = generate_batch_qc_report([result_with_error])
        assert "PASS: 0 | WARNING: 0 | FAIL: 1" in batch_report
        assert "[FAIL]" in batch_report
        assert "[PASS]" not in batch_report
