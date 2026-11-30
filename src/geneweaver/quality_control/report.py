"""Readable text report formatting for sequence quality control results."""

from typing import Sequence

from geneweaver.quality_control.models import QCStatus, SequenceQCResult


def generate_qc_report(result: SequenceQCResult, width: int = 70) -> str:
    """Generates a human-readable text report for a single SequenceQCResult.

    Guarantees no misleading PASS status when validation errors exist.

    Args:
        result: Evaluated SequenceQCResult instance.
        width: Formatted line width (default 70).

    Returns:
        Structured multiline text report.
    """
    bar_equal = "=" * width
    bar_dash = "-" * width

    # Safeguard: if errors exist, report cannot display PASS or WARNING
    status_val = QCStatus.FAIL.value if result.errors else result.status.value
    status_tag = f"[{status_val}]"

    len_div = result.length if result.length > 0 else 1
    pct_a = (result.counts.a / len_div * 100.0) if result.length > 0 else 0.0
    pct_t = (result.counts.t / len_div * 100.0) if result.length > 0 else 0.0
    pct_g = (result.counts.g / len_div * 100.0) if result.length > 0 else 0.0
    pct_c = (result.counts.c / len_div * 100.0) if result.length > 0 else 0.0
    pct_n = (result.counts.n / len_div * 100.0) if result.length > 0 else 0.0
    pct_other = (result.counts.other_ambiguous / len_div * 100.0) if result.length > 0 else 0.0
    pct_invalid = (result.counts.invalid_count / len_div * 100.0) if result.length > 0 else 0.0

    lines = [
        bar_equal,
        "  GeneWeaver FASTA Sequence Quality Control Report",
        bar_equal,
        f" Sequence Identifier:  {result.sequence_id}",
        f" Sequence Length:      {result.length:,} nt",
        f" Overall Status:        {status_tag}",
        bar_dash,
        " Nucleotide Composition:",
        f"   Adenine (A):         {result.counts.a:>8,}  ({pct_a:>6.2f}%)",
        f"   Thymine (T):         {result.counts.t:>8,}  ({pct_t:>6.2f}%)",
        f"   Guanine (G):         {result.counts.g:>8,}  ({pct_g:>6.2f}%)",
        f"   Cytosine (C):        {result.counts.c:>8,}  ({pct_c:>6.2f}%)",
        f"   Ambiguous (N):       {result.counts.n:>8,}  ({pct_n:>6.2f}%)",
        f"   Other IUPAC:         {result.counts.other_ambiguous:>8,}  ({pct_other:>6.2f}%)",
        f"   Invalid Characters:  {result.counts.invalid_count:>8,}  ({pct_invalid:>6.2f}%)",
        bar_dash,
        " Key Metrics:",
        f"   GC Content:          {result.percentages.gc_pct:>6.2f}%",
        f"   AT Content:          {result.percentages.at_pct:>6.2f}%",
        f"   Ambiguous Content:   {result.percentages.ambiguous_pct:>6.2f}%",
    ]

    # Homopolymer info
    hp = result.longest_homopolymer
    if hp.length > 0:
        lines.append(
            f"   Longest Homopolymer: {hp.length} nt ('{hp.nucleotide}' at pos {hp.start_position})"
        )
    else:
        lines.append("   Longest Homopolymer: None (0 nt)")

    # Sliding window GC info
    sw = result.sliding_window_gc
    lines.extend([
        bar_dash,
        f" Sliding-Window GC (window={sw.window_size}, step={sw.step}):",
        f"   Min Window GC:       {sw.min_gc:>6.2f}%",
        f"   Max Window GC:       {sw.max_gc:>6.2f}%",
        f"   Mean Window GC:      {sw.mean_gc:>6.2f}%",
        f"   Windows Evaluated:   {sw.total_windows:>6,}",
        bar_dash,
        " Diagnostic Findings:",
    ])

    # Errors section
    if result.errors:
        lines.append(f"   Errors ({len(result.errors)}):")
        for err in result.errors:
            lines.append(f"     [!] {err}")
    else:
        lines.append("   Errors (0):   None")

    # Warnings section
    if result.warnings:
        lines.append(f"   Warnings ({len(result.warnings)}):")
        for warn in result.warnings:
            lines.append(f"     [*] {warn}")
    else:
        lines.append("   Warnings (0): None")

    lines.append(bar_equal)
    return "\n".join(lines) + "\n"


def generate_batch_qc_report(
    results: Sequence[SequenceQCResult],
    title: str = "FASTA Sequence Quality Control Summary",
    width: int = 80,
) -> str:
    """Generates an aggregated summary report across multiple sequence QC results.

    Args:
        results: Sequence of SequenceQCResult instances.
        title: Header title for the batch summary.
        width: Formatted line width.

    Returns:
        Structured batch summary text report.
    """
    bar_equal = "=" * width
    bar_dash = "-" * width

    total_seqs = len(results)
    pass_count = sum(1 for r in results if r.status == QCStatus.PASS and not r.errors)
    warn_count = sum(1 for r in results if r.status == QCStatus.WARNING and not r.errors)
    fail_count = sum(1 for r in results if r.status == QCStatus.FAIL or bool(r.errors))
    total_nt = sum(r.length for r in results)

    lines = [
        bar_equal,
        f"  {title}",
        bar_equal,
        f" Total Sequences Analyzed:  {total_seqs:,}",
        f" Total Base Pairs Scanned:  {total_nt:,} bp",
        f" Status Breakdown:          PASS: {pass_count} | WARNING: {warn_count} | FAIL: {fail_count}",
        bar_dash,
        f" {'Seq ID':<20} | {'Length':>9} | {'GC %':>6} | {'Homopolymer':>14} | {'Status':>9}",
        bar_dash,
    ]

    for r in results:
        hp_str = f"{r.longest_homopolymer.length}x '{r.longest_homopolymer.nucleotide}'" if r.longest_homopolymer.length > 0 else "-"
        effective_val = QCStatus.FAIL.value if r.errors else r.status.value
        status_tag = f"[{effective_val}]"
        lines.append(
            f" {r.sequence_id[:20]:<20} | {r.length:>9,} | {r.percentages.gc_pct:>5.1f}% | {hp_str:>14} | {status_tag:>9}"
        )

    lines.extend([
        bar_dash,
        f" Summary: {pass_count}/{total_seqs} sequences passed completely clean.",
        bar_equal,
    ])

    return "\n".join(lines) + "\n"
