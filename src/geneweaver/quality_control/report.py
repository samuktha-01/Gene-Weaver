"""Readable text report formatting for sequence quality control results."""

from typing import Sequence

from geneweaver.quality_control.models import QCStatus, SequenceQCResult


def generate_qc_report(result: SequenceQCResult, width: int = 70) -> str:
    """Generates a human-readable text report for a single SequenceQCResult.

    Args:
        result: Evaluated SequenceQCResult instance.
        width: Formatted line width (default 70).

    Returns:
        Structured multiline text report.
    """
    bar_equal = "=" * width
    bar_dash = "-" * width

    status_tag = f"[{result.status.value}]"

    lines = [
        bar_equal,
        "  GeneWeaver FASTA Sequence Quality Control Report",
        bar_equal,
        f" Sequence Identifier:  {result.sequence_id}",
        f" Sequence Length:      {result.length:,} nt",
        f" Overall Status:        {status_tag}",
        bar_dash,
        " Nucleotide Composition:",
        f"   Adenine (A):         {result.counts.a:>8,}  ({result.percentages.at_pct if result.length == 0 else (result.counts.a / result.length * 100):>6.2f}%)",
        f"   Thymine (T):         {result.counts.t:>8,}  ({0.0 if result.length == 0 else (result.counts.t / result.length * 100):>6.2f}%)",
        f"   Guanine (G):         {result.counts.g:>8,}  ({0.0 if result.length == 0 else (result.counts.g / result.length * 100):>6.2f}%)",
        f"   Cytosine (C):        {result.counts.c:>8,}  ({0.0 if result.length == 0 else (result.counts.c / result.length * 100):>6.2f}%)",
        f"   Ambiguous (N):       {result.counts.n:>8,}  ({result.percentages.n_pct:>6.2f}%)",
        f"   Other IUPAC:         {result.counts.other_ambiguous:>8,}  ({0.0 if result.length == 0 else (result.counts.other_ambiguous / result.length * 100):>6.2f}%)",
        f"   Invalid Characters:  {result.counts.invalid_count:>8,}  ({0.0 if result.length == 0 else (result.counts.invalid_count / result.length * 100):>6.2f}%)",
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
    pass_count = sum(1 for r in results if r.status == QCStatus.PASS)
    warn_count = sum(1 for r in results if r.status == QCStatus.WARNING)
    fail_count = sum(1 for r in results if r.status == QCStatus.FAIL)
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
        status_tag = f"[{r.status.value}]"
        lines.append(
            f" {r.sequence_id[:20]:<20} | {r.length:>9,} | {r.percentages.gc_pct:>5.1f}% | {hp_str:>14} | {status_tag:>9}"
        )

    lines.extend([
        bar_dash,
        f" Summary: {pass_count}/{total_seqs} sequences passed completely clean.",
        bar_equal,
    ])

    return "\n".join(lines) + "\n"
