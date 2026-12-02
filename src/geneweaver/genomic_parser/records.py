"""Data structures representing parsed FASTA records and lightweight metadata."""

from dataclasses import dataclass
import re
from typing import Optional, Tuple


def _extract_accession(identifier: str) -> str:
    """Extracts the reference accession if present in NCBI/RefSeq format."""
    match = re.search(r"(?:ref\|)?([A-Z]{1,2}_\d+\.\d+)", identifier)
    if match:
        return match.group(1)
    return identifier


def _extract_coordinates(identifier: str) -> Optional[Tuple[int, int]]:
    """Extracts 1-based genomic coordinates (start, end) if present in header."""
    match = re.search(r":(\d+)-(\d+)", identifier)
    if match:
        return int(match.group(1)), int(match.group(2))
    return None


@dataclass
class FastaRecordMetadata:
    """Lightweight metadata for a FASTA sequence record without holding its sequence string.

    Retains only chromosome identifier, description, accession/coordinate metadata, and
    running base-pair length so downstream exporters and classifiers preserve reference
    coordinates without keeping multi-megabyte chromosome strings in memory.

    Attributes:
        identifier: The unique sequence or chromosome identifier (first token after '>').
        description: The full header description following the identifier, if any.
        length: Total number of nucleotides in the record (updated incrementally during streaming).
    """

    identifier: str
    description: str = ""
    length: int = 0

    def __len__(self) -> int:
        return self.length

    @property
    def accession(self) -> str:
        """Extracts the reference accession if present in NCBI/RefSeq format (e.g. 'NC_000001.11')."""
        return _extract_accession(self.identifier)

    @property
    def coordinates(self) -> Optional[Tuple[int, int]]:
        """Extracts 1-based genomic coordinates (start, end) if present in header (e.g. ':85401937-110297579')."""
        return _extract_coordinates(self.identifier)

    def __repr__(self) -> str:
        desc_info = (
            f", desc='{self.description[:30]}...'"
            if len(self.description) > 30
            else (f", desc='{self.description}'" if self.description else "")
        )
        return f"<FastaRecordMetadata id='{self.identifier}', length={self.length}{desc_info}>"


@dataclass(frozen=True)
class FastaRecord:
    """Represents a single parsed FASTA sequence record.

    Attributes:
        identifier: The unique sequence or chromosome identifier (first token after '>').
        sequence: The normalized nucleotide sequence (DNA uppercase).
        description: The full header description following the identifier, if any.
    """

    identifier: str
    sequence: str
    description: str = ""

    @property
    def length(self) -> int:
        """Returns the length of the nucleotide sequence in base pairs."""
        return len(self.sequence)

    def __len__(self) -> int:
        return len(self.sequence)

    @property
    def accession(self) -> str:
        """Extracts the reference accession if present in NCBI/RefSeq format (e.g. 'NC_000001.11')."""
        return _extract_accession(self.identifier)

    @property
    def coordinates(self) -> Optional[Tuple[int, int]]:
        """Extracts 1-based genomic coordinates (start, end) if present in header (e.g. ':85401937-110297579')."""
        return _extract_coordinates(self.identifier)

    def to_metadata(self) -> FastaRecordMetadata:
        """Converts this record into a sequence-free FastaRecordMetadata instance."""
        return FastaRecordMetadata(
            identifier=self.identifier,
            description=self.description,
            length=self.length,
        )

    def __repr__(self) -> str:
        desc_info = f", desc='{self.description[:30]}...'" if len(self.description) > 30 else (f", desc='{self.description}'" if self.description else "")
        return f"<FastaRecord id='{self.identifier}', length={self.length}{desc_info}>"
