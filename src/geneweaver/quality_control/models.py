"""Data models and configuration for genomic sequence quality control."""

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple


class QCStatus(str, Enum):
    """Categorical quality control status outcome."""

    PASS = "PASS"
    WARNING = "WARNING"
    FAIL = "FAIL"


@dataclass(frozen=True)
class HomopolymerRun:
    """Represents a consecutive run of identical nucleotides.

    Attributes:
        nucleotide: Single-character uppercase nucleotide symbol.
        length: Number of consecutive identical bases.
        start_position: 0-based start index of the run within the sequence.
    """

    nucleotide: str
    length: int
    start_position: int

    def to_dict(self) -> Dict[str, Any]:
        """Serializes homopolymer run details."""
        return {
            "nucleotide": self.nucleotide,
            "length": self.length,
            "start_position": self.start_position,
        }


@dataclass(frozen=True)
class NucleotideCounts:
    """Absolute counts of individual nucleotide categories in a sequence.

    Attributes:
        a: Count of Adenine (A) bases.
        t: Count of Thymine (T) / Uracil (U) bases.
        g: Count of Guanine (G) bases.
        c: Count of Cytosine (C) bases.
        n: Count of undetermined (N) bases.
        other_ambiguous: Count of non-N IUPAC ambiguity codes (R, Y, S, W, K, M, B, D, H, V).
        invalid_characters: Mapping of invalid non-nucleotide characters to their counts.
    """

    a: int = 0
    t: int = 0
    g: int = 0
    c: int = 0
    n: int = 0
    other_ambiguous: int = 0
    invalid_characters: Dict[str, int] = field(default_factory=dict)

    @property
    def canonical_count(self) -> int:
        """Total count of canonical DNA bases (A + T + G + C)."""
        return self.a + self.t + self.g + self.c

    @property
    def ambiguous_count(self) -> int:
        """Total count of all ambiguous IUPAC bases (N + non-N IUPAC)."""
        return self.n + self.other_ambiguous

    @property
    def invalid_count(self) -> int:
        """Total count of invalid non-nucleotide characters."""
        return sum(self.invalid_characters.values())

    @property
    def total_valid(self) -> int:
        """Total count of all valid bases (canonical + ambiguous)."""
        return self.canonical_count + self.ambiguous_count

    @property
    def total(self) -> int:
        """Total characters evaluated."""
        return self.total_valid + self.invalid_count

    def to_dict(self) -> Dict[str, Any]:
        """Serializes nucleotide counts to a dictionary."""
        return {
            "a": self.a,
            "t": self.t,
            "g": self.g,
            "c": self.c,
            "n": self.n,
            "other_ambiguous": self.other_ambiguous,
            "canonical_count": self.canonical_count,
            "ambiguous_count": self.ambiguous_count,
            "invalid_count": self.invalid_count,
            "total_valid": self.total_valid,
            "total": self.total,
            "invalid_characters": dict(self.invalid_characters),
        }


@dataclass(frozen=True)
class CompositionPercentages:
    """Relative composition percentages of sequence content (0.0 - 100.0).

    Calculation Methodology & Denominator Policy:
    All percentages (gc_pct, at_pct, ambiguous_pct, n_pct) use the TOTAL SEQUENCE LENGTH
    as their denominator:
      - gc_pct = (G + C) / total_length * 100.0
      - at_pct = (A + T) / total_length * 100.0
      - ambiguous_pct = (N + other_IUPAC) / total_length * 100.0
      - n_pct = N / total_length * 100.0

    Scientific Rationale:
    Ambiguous nucleotides (e.g. N, R, Y, etc.) and invalid non-nucleotide characters
    are intentionally retained in the total length denominator, but do NOT increment
    canonical G or C counts. This ensures ambiguous base calls conservatively lower
    the reported GC% and AT% rather than inflating them by assuming canonical identity.
    If total_length == 0, all percentages evaluate safely to 0.0%.

    Attributes:
        gc_pct: Percentage of Guanine and Cytosine bases relative to total sequence length.
        at_pct: Percentage of Adenine and Thymine bases relative to total sequence length.
        ambiguous_pct: Percentage of all ambiguous IUPAC bases relative to total sequence length.
        n_pct: Percentage of undetermined N bases specifically relative to total sequence length.
        canonical_gc_pct: Optional GC percentage computed strictly over canonical bases (A+T+G+C).
    """

    gc_pct: float
    at_pct: float
    ambiguous_pct: float
    n_pct: float
    canonical_gc_pct: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        """Serializes composition percentages."""
        data: Dict[str, Any] = {
            "gc_pct": round(self.gc_pct, 2),
            "at_pct": round(self.at_pct, 2),
            "ambiguous_pct": round(self.ambiguous_pct, 2),
            "n_pct": round(self.n_pct, 2),
        }
        if self.canonical_gc_pct is not None:
            data["canonical_gc_pct"] = round(self.canonical_gc_pct, 2)
        return data


@dataclass(frozen=True)
class SlidingWindowGC:
    """Sliding-window GC content distribution metrics.

    Attributes:
        window_size: Evaluated window size in base pairs.
        step: Step size offset between adjacent sliding windows.
        window_values: Tuple of GC percentage values for each window.
        min_gc: Minimum observed window GC percentage.
        max_gc: Maximum observed window GC percentage.
        mean_gc: Mean window GC percentage across all windows.
    """

    window_size: int
    step: int
    window_values: Tuple[float, ...]
    min_gc: float
    max_gc: float
    mean_gc: float

    @property
    def total_windows(self) -> int:
        """Total number of sliding windows evaluated."""
        return len(self.window_values)

    def to_dict(self) -> Dict[str, Any]:
        """Serializes sliding-window GC metrics."""
        return {
            "window_size": self.window_size,
            "step": self.step,
            "total_windows": self.total_windows,
            "min_gc": round(self.min_gc, 2),
            "max_gc": round(self.max_gc, 2),
            "mean_gc": round(self.mean_gc, 2),
        }


@dataclass(frozen=True)
class QCConfig:
    """Quality control threshold rules and validation configuration.

    Attributes:
        min_length: Minimum required sequence length in nucleotides (default 1).
        max_length: Maximum allowable sequence length (None = unbounded).
        window_size: Sliding window length for localized GC scanning (default 50).
        window_step: Offset between consecutive sliding windows (default 1).
        max_homopolymer_length: Run length threshold above which a warning is issued (default 8).
        min_gc_pct: Minimum expected sequence GC percentage (default 20.0%).
        max_gc_pct: Maximum expected sequence GC percentage (default 80.0%).
        max_ambiguous_pct: Maximum allowable ambiguous base percentage before warning (default 5.0%).
        allow_ambiguity: If False, any IUPAC ambiguity code triggers an error (default True).
    """

    min_length: Optional[int] = 1
    max_length: Optional[int] = None
    window_size: int = 50
    window_step: int = 1
    max_homopolymer_length: int = 8
    min_gc_pct: float = 20.0
    max_gc_pct: float = 80.0
    max_ambiguous_pct: float = 5.0
    allow_ambiguity: bool = True

    def __post_init__(self) -> None:
        """Validates configuration bounds."""
        if self.min_length is not None and self.min_length < 0:
            raise ValueError(f"min_length ({self.min_length}) cannot be negative.")
        if self.max_length is not None and self.min_length is not None:
            if self.max_length < self.min_length:
                raise ValueError(
                    f"max_length ({self.max_length}) cannot be less than min_length ({self.min_length})."
                )
        if self.window_size <= 0:
            raise ValueError(f"window_size ({self.window_size}) must be greater than 0.")
        if self.window_step <= 0:
            raise ValueError(f"window_step ({self.window_step}) must be greater than 0.")
        if not (0.0 <= self.min_gc_pct <= self.max_gc_pct <= 100.0):
            raise ValueError(
                f"Invalid GC bounds: min_gc_pct={self.min_gc_pct}, max_gc_pct={self.max_gc_pct}."
            )
        if not (0.0 <= self.max_ambiguous_pct <= 100.0):
            raise ValueError(
                f"max_ambiguous_pct ({self.max_ambiguous_pct}) must be between 0.0 and 100.0."
            )


@dataclass(frozen=True)
class SequenceQCResult:
    """Comprehensive quality control outcome for an evaluated genomic sequence.

    Attributes:
        sequence_id: Identifier of the sequence (e.g. chromosome name or header ID).
        length: Length of the sequence in nucleotides.
        status: Categorical outcome (PASS, WARNING, FAIL).
        counts: Detailed counts of all nucleotide categories.
        percentages: Global composition percentages.
        longest_homopolymer: Longest homopolymer run identified in the sequence.
        tied_longest_homopolymers: Tuple of all homopolymer runs that tie for maximum length.
        homopolymers: Significant homopolymer runs detected.
        sliding_window_gc: Localized GC variations across sliding windows.
        invalid_characters: List of invalid non-nucleotide characters detected.
        warnings: Descriptive warning notices that do not fail the sequence.
        errors: Fatal error violations causing FAIL status.
    """

    sequence_id: str
    length: int
    status: QCStatus
    counts: NucleotideCounts
    percentages: CompositionPercentages
    longest_homopolymer: HomopolymerRun
    homopolymers: Tuple[HomopolymerRun, ...] = ()
    tied_longest_homopolymers: Tuple[HomopolymerRun, ...] = ()
    sliding_window_gc: SlidingWindowGC = field(
        default_factory=lambda: SlidingWindowGC(
            window_size=0, step=0, window_values=(), min_gc=0.0, max_gc=0.0, mean_gc=0.0
        )
    )
    invalid_characters: Tuple[str, ...] = ()
    warnings: Tuple[str, ...] = ()
    errors: Tuple[str, ...] = ()

    @property
    def is_passed(self) -> bool:
        """Returns True if the sequence passed quality control without errors."""
        return self.status in (QCStatus.PASS, QCStatus.WARNING) and len(self.errors) == 0

    @property
    def is_clean_pass(self) -> bool:
        """Returns True if the sequence passed without any warnings or errors."""
        return self.status == QCStatus.PASS and len(self.errors) == 0 and len(self.warnings) == 0

    def to_dict(self) -> Dict[str, Any]:
        """Serializes the complete QC result into a structured dictionary."""
        return {
            "sequence_id": self.sequence_id,
            "length": self.length,
            "status": self.status.value,
            "is_passed": self.is_passed,
            "counts": self.counts.to_dict(),
            "percentages": self.percentages.to_dict(),
            "longest_homopolymer": self.longest_homopolymer.to_dict(),
            "tied_longest_homopolymers": [r.to_dict() for r in self.tied_longest_homopolymers],
            "sliding_window_gc": self.sliding_window_gc.to_dict(),
            "invalid_characters": list(self.invalid_characters),
            "warnings": list(self.warnings),
            "errors": list(self.errors),
        }
