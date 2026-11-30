"""Genomic sequence quality control analysis engine for GeneWeaver."""

import itertools
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from geneweaver.genomic_parser.fasta_reader import FastaReader
from geneweaver.genomic_parser.records import FastaRecord
from geneweaver.quality_control.models import (
    CompositionPercentages,
    HomopolymerRun,
    NucleotideCounts,
    QCConfig,
    QCStatus,
    SequenceQCResult,
    SlidingWindowGC,
)
from geneweaver.sequence_processor.normalizer import SequenceNormalizer


class SequenceQC:
    """Performs comprehensive quality control assessment on genomic nucleotide sequences.

    Evaluates:
    - Base composition and nucleotide frequencies (A, T, G, C, N, IUPAC).
    - GC content, AT content, and ambiguous base percentages.
    - Non-nucleotide invalid character detection.
    - Consecutive homopolymer runs.
    - Sliding-window GC variations with configurable window sizes and steps.
    - Length boundary validation (minimum, maximum, and non-empty checks).
    - Structured diagnostic findings (errors, warnings, PASS/WARNING/FAIL status).
    """

    def __init__(
        self,
        config: Optional[QCConfig] = None,
        normalizer: Optional[SequenceNormalizer] = None,
    ) -> None:
        """Initializes the SequenceQC analyzer.

        Args:
            config: QCConfig configuration thresholds (default parameters used if omitted).
            normalizer: Optional custom SequenceNormalizer instance.
        """
        self.config = config or QCConfig()
        self.normalizer = normalizer or SequenceNormalizer()

    def analyze_sequence(self, sequence: str, sequence_id: str = "sequence") -> SequenceQCResult:
        """Evaluates a raw nucleotide sequence against quality control criteria.

        Args:
            sequence: Raw DNA/RNA sequence string.
            sequence_id: Identifier or label for the sequence.

        Returns:
            SequenceQCResult containing composition metrics, homopolymer data,
            sliding window stats, warnings, errors, and pass/fail status.
        """
        # Normalize whitespace and RNA uracil to DNA thymine
        normalized = self.normalizer.normalize(sequence)
        seq_len = len(normalized)

        # 1. Base counts & invalid character detection
        counts = self._count_nucleotides(normalized)

        # 2. Composition percentages
        percentages = self._calculate_percentages(counts, seq_len)

        # 3. Homopolymer analysis
        longest_hp, tied_hp, hp_runs = self._find_homopolymers(normalized)

        # 4. Sliding-window GC analysis
        sliding_gc = self._calculate_sliding_window_gc(
            normalized,
            window_size=self.config.window_size,
            step=self.config.window_step,
        )

        # 5. Diagnostic evaluation (errors, warnings, status)
        status, errors, warnings = self._evaluate_status(
            seq_len=seq_len,
            counts=counts,
            percentages=percentages,
            longest_homopolymer=longest_hp,
        )

        invalid_chars = tuple(sorted(counts.invalid_characters.keys()))

        return SequenceQCResult(
            sequence_id=sequence_id,
            length=seq_len,
            status=status,
            counts=counts,
            percentages=percentages,
            longest_homopolymer=longest_hp,
            tied_longest_homopolymers=tuple(tied_hp),
            homopolymers=tuple(hp_runs),
            sliding_window_gc=sliding_gc,
            invalid_characters=invalid_chars,
            warnings=tuple(warnings),
            errors=tuple(errors),
        )

    def analyze_record(self, record: FastaRecord) -> SequenceQCResult:
        """Evaluates a parsed FastaRecord object.

        Args:
            record: Parsed FastaRecord instance.

        Returns:
            SequenceQCResult for the record.
        """
        return self.analyze_sequence(sequence=record.sequence, sequence_id=record.identifier)

    def analyze_fasta_file(self, fasta_path: Union[Path, str]) -> List[SequenceQCResult]:
        """Streams and assesses all records in a single- or multi-record FASTA file.

        Args:
            fasta_path: Path to the FASTA file (.fa, .fasta, .fna, including .gz).

        Returns:
            List of SequenceQCResult instances for each sequence record.
        """
        reader = FastaReader(fasta_path, normalizer=self.normalizer)
        results: List[SequenceQCResult] = []
        for record in reader.stream_records():
            results.append(self.analyze_record(record))
        return results

    def _count_nucleotides(self, sequence: str) -> NucleotideCounts:
        """Counts individual canonical bases, ambiguous codes, and invalid characters.

        Args:
            sequence: Normalized uppercase nucleotide sequence.

        Returns:
            Populated NucleotideCounts instance.
        """
        a_count = sequence.count("A")
        t_count = sequence.count("T")
        g_count = sequence.count("G")
        c_count = sequence.count("C")
        n_count = sequence.count("N")

        other_ambiguous = 0
        invalid_map: Dict[str, int] = {}

        non_standard_ambiguity = SequenceNormalizer.IUPAC_AMBIGUITY_CODES - {"N"}

        # Scan characters
        for char in sequence:
            if char in SequenceNormalizer.CANONICAL_BASES:
                continue
            elif self.config.allow_ambiguity:
                if char == "N":
                    continue
                elif char in non_standard_ambiguity:
                    other_ambiguous += 1
                else:
                    invalid_map[char] = invalid_map.get(char, 0) + 1
            else:
                # Ambiguity not permitted: N and all IUPAC codes are treated as invalid
                invalid_map[char] = invalid_map.get(char, 0) + 1

        return NucleotideCounts(
            a=a_count,
            t=t_count,
            g=g_count,
            c=c_count,
            n=n_count,
            other_ambiguous=other_ambiguous,
            invalid_characters=invalid_map,
        )

    @staticmethod
    def _calculate_percentages(counts: NucleotideCounts, total_len: int) -> CompositionPercentages:
        """Calculates relative nucleotide composition percentages.

        Calculation Policy:
        - Denominator is total sequence length (including canonical, ambiguous, and invalid bases).
        - Ambiguous bases (e.g. N, R, Y) and invalid characters do not contribute to G or C counts,
          conservatively lowering reported GC% and AT% rather than assuming canonical identity.
        - Canonical GC percentage (canonical_gc_pct) is also computed strictly over canonical bases.

        Args:
            counts: Computed NucleotideCounts.
            total_len: Total length of the sequence in nucleotides.

        Returns:
            CompositionPercentages instance.
        """
        if total_len == 0:
            return CompositionPercentages(
                gc_pct=0.0,
                at_pct=0.0,
                ambiguous_pct=0.0,
                n_pct=0.0,
                canonical_gc_pct=0.0,
            )

        gc_pct = ((counts.g + counts.c) / total_len) * 100.0
        at_pct = ((counts.a + counts.t) / total_len) * 100.0
        ambiguous_pct = ((counts.n + counts.other_ambiguous) / total_len) * 100.0
        n_pct = (counts.n / total_len) * 100.0

        canonical_total = counts.canonical_count
        canonical_gc = (
            ((counts.g + counts.c) / canonical_total * 100.0)
            if canonical_total > 0
            else 0.0
        )

        return CompositionPercentages(
            gc_pct=round(gc_pct, 2),
            at_pct=round(at_pct, 2),
            ambiguous_pct=round(ambiguous_pct, 2),
            n_pct=round(n_pct, 2),
            canonical_gc_pct=round(canonical_gc, 2),
        )

    def _find_homopolymers(
        self, sequence: str
    ) -> Tuple[HomopolymerRun, List[HomopolymerRun], List[HomopolymerRun]]:
        """Identifies consecutive homopolymer runs in the sequence.

        Deterministic tie-breaking:
        When multiple distinct homopolymer runs share the maximum length,
        `longest_run` represents the first occurrence in 5'-to-3' sequence order.
        All tied maximum runs are recorded in `tied_runs`.

        Args:
            sequence: Normalized nucleotide sequence.

        Returns:
            Tuple of (longest_run, tied_longest_runs, runs_exceeding_threshold).
        """
        if not sequence:
            empty_run = HomopolymerRun(nucleotide="", length=0, start_position=0)
            return empty_run, [empty_run], []

        pos = 0
        all_runs: List[HomopolymerRun] = []
        for char, group in itertools.groupby(sequence):
            length = sum(1 for _ in group)
            run = HomopolymerRun(nucleotide=char, length=length, start_position=pos)
            all_runs.append(run)
            pos += length

        longest_run = max(all_runs, key=lambda r: r.length)
        max_len = longest_run.length
        tied_runs = [r for r in all_runs if r.length == max_len] if max_len > 0 else [longest_run]

        # Collect homopolymers meeting or exceeding threshold
        threshold = self.config.max_homopolymer_length
        significant_runs = [r for r in all_runs if r.length >= threshold]

        return longest_run, tied_runs, significant_runs

    @staticmethod
    def _calculate_sliding_window_gc(
        sequence: str,
        window_size: int,
        step: int,
    ) -> SlidingWindowGC:
        """Computes localized GC content across sliding windows.

        Uses an O(N) rolling window count when step == 1 to minimize memory allocations
        and optimize performance on large genomic sequences.

        Ambiguous bases (N, IUPAC) and invalid characters in a window do not count as
        G or C, consistent with the global GC% calculation.

        Args:
            sequence: Normalized nucleotide sequence.
            window_size: Length of each sliding window in base pairs.
            step: Step size offset between consecutive windows.

        Returns:
            SlidingWindowGC instance containing window distribution metrics.
        """
        seq_len = len(sequence)
        if seq_len == 0:
            return SlidingWindowGC(
                window_size=window_size,
                step=step,
                window_values=(),
                min_gc=0.0,
                max_gc=0.0,
                mean_gc=0.0,
            )

        if seq_len < window_size:
            # Fall back to evaluating whole sequence as a single window safely
            gc_count = sequence.count("G") + sequence.count("C")
            gc_pct = round((gc_count / seq_len) * 100.0, 2)
            return SlidingWindowGC(
                window_size=window_size,
                step=step,
                window_values=(gc_pct,),
                min_gc=gc_pct,
                max_gc=gc_pct,
                mean_gc=gc_pct,
            )

        # Optimized rolling window for step == 1
        if step == 1:
            gc_count = sequence[:window_size].count("G") + sequence[:window_size].count("C")
            first_val = round((gc_count / window_size) * 100.0, 2)
            window_values = [first_val]
            min_gc = first_val
            max_gc = first_val
            sum_gc = first_val

            for i in range(1, seq_len - window_size + 1):
                left_char = sequence[i - 1]
                right_char = sequence[i + window_size - 1]
                if left_char == "G" or left_char == "C":
                    gc_count -= 1
                if right_char == "G" or right_char == "C":
                    gc_count += 1
                val = round((gc_count / window_size) * 100.0, 2)
                window_values.append(val)
                if val < min_gc:
                    min_gc = val
                if val > max_gc:
                    max_gc = val
                sum_gc += val

            mean_gc = round(sum_gc / len(window_values), 2)
        else:
            window_values = []
            for i in range(0, seq_len - window_size + 1, step):
                sub = sequence[i : i + window_size]
                gc_count = sub.count("G") + sub.count("C")
                window_values.append(round((gc_count / window_size) * 100.0, 2))
            min_gc = min(window_values)
            max_gc = max(window_values)
            mean_gc = round(sum(window_values) / len(window_values), 2)

        return SlidingWindowGC(
            window_size=window_size,
            step=step,
            window_values=tuple(window_values),
            min_gc=min_gc,
            max_gc=max_gc,
            mean_gc=mean_gc,
        )

    def _evaluate_status(
        self,
        seq_len: int,
        counts: NucleotideCounts,
        percentages: CompositionPercentages,
        longest_homopolymer: HomopolymerRun,
    ) -> Tuple[QCStatus, List[str], List[str]]:
        """Evaluates whether the sequence passes, warns, or fails quality thresholds.

        Args:
            seq_len: Total length of the sequence in base pairs.
            counts: NucleotideCounts metrics.
            percentages: CompositionPercentages metrics.
            longest_homopolymer: Longest homopolymer run detected.

        Returns:
            Tuple of (QCStatus, list_of_errors, list_of_warnings).
        """
        errors: List[str] = []
        warnings: List[str] = []

        # 1. Non-empty check
        if seq_len == 0:
            errors.append("Sequence is empty (0 nt).")

        # 2. Length boundaries
        if self.config.min_length is not None and 0 < seq_len < self.config.min_length:
            errors.append(
                f"Sequence length ({seq_len} nt) is below minimum threshold ({self.config.min_length} nt)."
            )

        if self.config.max_length is not None and seq_len > self.config.max_length:
            errors.append(
                f"Sequence length ({seq_len} nt) exceeds maximum threshold ({self.config.max_length} nt)."
            )

        # 3. Invalid characters
        if counts.invalid_count > 0:
            invalid_desc = ", ".join(
                f"'{c}' ({n})" for c, n in sorted(counts.invalid_characters.items())
            )
            errors.append(
                f"Detected {counts.invalid_count} invalid character(s): {invalid_desc}."
            )

        # 4. Ambiguous nucleotide content
        if percentages.ambiguous_pct > self.config.max_ambiguous_pct:
            warnings.append(
                f"High ambiguous nucleotide content: {percentages.ambiguous_pct:.2f}% "
                f"(threshold: {self.config.max_ambiguous_pct:.2f}%)."
            )

        # 5. Long homopolymer runs
        if longest_homopolymer.length > self.config.max_homopolymer_length:
            warnings.append(
                f"Long homopolymer run detected: {longest_homopolymer.length} consecutive "
                f"'{longest_homopolymer.nucleotide}' bases at position {longest_homopolymer.start_position} "
                f"(threshold: {self.config.max_homopolymer_length} nt)."
            )

        # 6. GC content extremes (evaluated only on non-empty sequences without invalid errors)
        if seq_len > 0:
            if percentages.gc_pct < self.config.min_gc_pct:
                warnings.append(
                    f"Low GC content: {percentages.gc_pct:.2f}% (threshold: {self.config.min_gc_pct:.2f}%)."
                )
            elif percentages.gc_pct > self.config.max_gc_pct:
                warnings.append(
                    f"High GC content: {percentages.gc_pct:.2f}% (threshold: {self.config.max_gc_pct:.2f}%)."
                )

        # 7. Final status outcome
        if errors:
            status = QCStatus.FAIL
        elif warnings:
            status = QCStatus.WARNING
        else:
            status = QCStatus.PASS

        return status, errors, warnings
