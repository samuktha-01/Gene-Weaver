"""Data models and configuration profiles for CHANGE-seq empirical evaluation.

Dataset Provenance & Assumptions:
- Source workbook: `Supplementary_Tables_2_8.xlsx` (CHANGE-seq study; creator: Cicera Lazzarotto).
- Genome assembly: Coordinates correspond to GRCh38 / hg38 using UCSC chromosome names
  (`chr1`-`chr22`, `chrX`, `chrY`, `chrM`), empirically verified at 1,273/1,273 valid gapless
  sites overlapping `data/raw/GRCh38/chr1_region.fasta.fa` (`NC_000001.11:85401937-110297579`).
- Coordinate conventions:
  - Table 3 `chromStart`, `chromEnd` are 0-based half-open BED coordinates `[start, end)`.
  - Table 3 column 9 (`chromStart:chromEnd`) and normalized `ExperimentalSiteKey` coordinates
    are 1-based inclusive `[start_1based, end_1based]` (`start_1based = chromStart + 1`).
  - GeneWeaver's `ResultExporter` separates 1-based protospacer (`genomic_start`, `genomic_end`)
    from 1-based PAM (`genomic_pam_start`, `genomic_pam_end`); full 23-bp window coordinates are
    reconstructed via `min(genomic_start, genomic_pam_start)` .. `max(genomic_end, genomic_pam_end)`.
- Supported records & exclusions:
  - GeneWeaver performs gapless 23-bp (20-nt spacer + 3-nt PAM) alignment. DNA bulges (`span=22`, `'-'`),
    RNA bulges (`span=24`), combined indels, `#NAME?` Excel formula corruptions, partial reference
    boundary overlaps, and out-of-region sites are explicitly classified and excluded from the
    gapless recovery denominator rather than counted as missed predictions.
  - CHANGE-seq `distance` counts edits across both the 20-nt spacer and the PAM (plus indels);
    GeneWeaver's `mismatch_count` evaluates 20-nt spacer Hamming mismatches only.
- Negative-site limitation:
  - Undetected genomic loci in CHANGE-seq are not confirmed true negatives; therefore this layer
    reports recall, stratified recall, ranking recall@K, and Spearman correlation without precision,
    F1, or false-positive rates.
"""

from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Dict, Mapping, Optional, Tuple, Union

from geneweaver.alignment.models import Strand
from geneweaver.genomic_parser.records import FastaRecord, FastaRecordMetadata


class RecordClassification(str, Enum):
    """Mutually exclusive structural and regional classification of a CHANGE-seq Table 3 row."""

    VALID_GAPLESS = "valid_gapless"
    DNA_BULGE = "dna_bulge"
    RNA_BULGE = "rna_bulge"
    COMBINED_INDEL = "combined_indel"
    CORRUPTED_NAME_ERROR = "corrupted_name_error"
    OUT_OF_REGION = "out_of_region"
    PARTIAL_BOUNDARY_OVERLAP = "partial_boundary_overlap"
    UNSUPPORTED_CONTIG = "unsupported_contig"


class PAMCategory(str, Enum):
    """Canonical and non-canonical SpCas9 PAM motif categories."""

    NGG = "NGG"
    NAG = "NAG"
    NGA = "NGA"
    OTHER = "OTHER"
    UNKNOWN = "UNKNOWN"


@dataclass(frozen=True)
class ReferenceRegion:
    """Genomic reference slice bounds used to scope regional CHANGE-seq evaluations.

    Attributes:
        ucsc_chromosome: UCSC-style chromosome name (e.g., `'chr1'`).
        refseq_accession: RefSeq accession matching FASTA header metadata (e.g., `'NC_000001.11'`).
        start_1based: 1-based inclusive start coordinate of the reference region.
        end_1based: 1-based inclusive end coordinate of the reference region.
    """

    ucsc_chromosome: str
    refseq_accession: str
    start_1based: int
    end_1based: int

    def __post_init__(self) -> None:
        if self.start_1based <= 0:
            raise ValueError(f"start_1based must be >= 1, got {self.start_1based}")
        if self.end_1based < self.start_1based:
            raise ValueError(
                f"end_1based ({self.end_1based}) must be >= start_1based ({self.start_1based})"
            )

    @property
    def start_0based(self) -> int:
        """0-based inclusive start coordinate."""
        return self.start_1based - 1

    @property
    def end_0based(self) -> int:
        """0-based exclusive end coordinate."""
        return self.end_1based

    @classmethod
    def from_fasta_metadata(
        cls,
        record: Union[FastaRecord, FastaRecordMetadata],
        refseq_to_ucsc: Mapping[str, str],
        allow_whole_chromosome: bool = False,
    ) -> "ReferenceRegion":
        """Constructs a ReferenceRegion from FASTA record accession and coordinates."""
        coords = record.coordinates
        if coords is None:
            if not allow_whole_chromosome:
                raise ValueError(
                    f"FASTA record '{record.identifier}' does not encode genomic coordinates"
                )
            if record.length <= 0:
                raise ValueError(
                    f"FASTA record '{record.identifier}' has no coordinates and zero sequence length"
                )
            coords = (1, record.length)
        accession = record.accession
        ucsc = refseq_to_ucsc.get(accession)
        if ucsc is None:
            if record.identifier.startswith("chr"):
                ucsc = record.identifier.split(":")[0]
            else:
                raise KeyError(
                    f"No UCSC chromosome mapping found for accession '{accession}'"
                )
        return cls(
            ucsc_chromosome=ucsc,
            refseq_accession=accession,
            start_1based=coords[0],
            end_1based=coords[1],
        )


@dataclass(frozen=True)
class FastaReferenceScope:
    """Reference scope aggregated across all records of a FASTA file.

    Preserves `single_region` only for a single sliced FASTA record carrying explicit
    `:start-end` coordinates, while mapping whole-chromosome and multi-chromosome records
    per UCSC chromosome in `regions_by_chrom` and retaining unmapped contigs explicitly.
    """

    records_count: int
    regions_by_chrom: Mapping[str, Tuple[ReferenceRegion, ...]] = field(default_factory=dict)
    unsupported_contigs: Tuple[str, ...] = field(default_factory=tuple)
    single_region: Optional[ReferenceRegion] = None

    @property
    def is_single_sliced_region(self) -> bool:
        """True only when the FASTA contains one sliced record with explicit coordinates."""
        return self.single_region is not None

    @property
    def supported_chromosomes(self) -> Tuple[str, ...]:
        """Supported UCSC chromosomes represented in the FASTA."""
        return tuple(self.regions_by_chrom.keys())


@dataclass(frozen=True)
class ExperimentalSiteKey:
    """Canonical matching key preventing cross-guide locus collisions.

    Two different guides can hit the same `(chromosome, start_1based, end_1based, strand)`
    genomic locus (observed e.g. for `LAG3_site_6` and `LAG3_site_9` on `chr1:100174382-100174404:-`),
    so `guide_id` and `target_sequence` are required alongside coordinates and strand.
    """

    guide_id: str
    chromosome: str
    start_1based: int
    end_1based: int
    strand: str
    target_sequence: str

    @property
    def coordinate_key(self) -> Tuple[str, str, int, int, str]:
        """Coordinate + guide + strand matching tuple prior to sequence equality verification."""
        return (
            self.guide_id,
            self.chromosome,
            self.start_1based,
            self.end_1based,
            self.strand,
        )


@dataclass(frozen=True)
class RawChangeSeqRecord:
    """Exact unmodified fields parsed from a single row of CHANGE-seq Supplementary Table 3."""

    source_row: int
    chrom: Optional[str]
    chrom_start: Optional[int]
    chrom_end: Optional[int]
    name: Optional[str]
    changeseq_reads: Optional[int]
    strand: Optional[str]
    offtarget_sequence: Optional[str]
    coord_string: Optional[str]
    distance: Optional[int]
    target: Optional[str]


@dataclass(frozen=True)
class NormalizedChangeSeqRecord:
    """Normalized CHANGE-seq experimental site linked back to its raw source record."""

    raw: RawChangeSeqRecord
    classification: RecordClassification
    guide_id: str
    normalized_guide_id: str
    guide_spacer_20: str
    guide_pam_pattern: str
    chromosome_ucsc: str
    chromosome_refseq: Optional[str]
    start_1based: int
    end_1based: int
    strand: Strand
    target_sequence: str
    pam_sequence: str
    pam_category: PAMCategory
    spacer_mismatch_count: Optional[int]
    seed_mismatch_count: Optional[int]
    non_seed_mismatch_count: Optional[int]
    changeseq_distance: Optional[int]
    changeseq_reads: int
    site_key: ExperimentalSiteKey
    structural_note: str = ""

    @property
    def is_valid_gapless(self) -> bool:
        return self.classification == RecordClassification.VALID_GAPLESS


@dataclass(frozen=True)
class EvaluationProfile:
    """Explicit search and PAM boundaries defining recoverable experimental records."""

    name: str
    max_mismatches: int
    seed_max_mismatches: int
    canonical_pam_only: bool = True
    filter_incompatible_pam: bool = True
    top_k: Optional[int] = None

    def __post_init__(self) -> None:
        if self.max_mismatches < 0 or self.max_mismatches > 20:
            raise ValueError(f"max_mismatches must be in [0, 20], got {self.max_mismatches}")
        if self.seed_max_mismatches < 0 or self.seed_max_mismatches > self.max_mismatches:
            raise ValueError(
                f"seed_max_mismatches ({self.seed_max_mismatches}) must be in [0, {self.max_mismatches}]"
            )
        if self.top_k is not None and self.top_k <= 0:
            raise ValueError(f"top_k must be positive when set, got {self.top_k}")

    def matches_experimental_record(self, record: NormalizedChangeSeqRecord) -> bool:
        """Returns True iff a valid gapless record lies within this profile's search/PAM bounds."""
        if record.classification != RecordClassification.VALID_GAPLESS:
            return False
        if record.spacer_mismatch_count is None or record.seed_mismatch_count is None:
            return False
        if record.spacer_mismatch_count > self.max_mismatches:
            return False
        if record.seed_mismatch_count > self.seed_max_mismatches:
            return False
        if self.canonical_pam_only:
            return record.pam_category == PAMCategory.NGG
        if self.filter_incompatible_pam:
            return record.pam_category in (PAMCategory.NGG, PAMCategory.NAG, PAMCategory.NGA)
        return True


STRICT_PROFILE = EvaluationProfile(
    name="STRICT",
    max_mismatches=4,
    seed_max_mismatches=2,
    canonical_pam_only=True,
    filter_incompatible_pam=True,
    top_k=None,
)

RELAXED_PROFILE = EvaluationProfile(
    name="RELAXED",
    max_mismatches=6,
    seed_max_mismatches=6,
    canonical_pam_only=True,
    filter_incompatible_pam=True,
    top_k=None,
)


@dataclass(frozen=True)
class ChangeSeqDataset:
    """Container holding all raw and classified CHANGE-seq Table 3 records without silent drops."""

    source_path: Optional[Path]
    raw_records: Tuple[RawChangeSeqRecord, ...]
    normalized_records: Tuple[NormalizedChangeSeqRecord, ...]
    classification_counts: Dict[RecordClassification, int] = field(default_factory=dict)
    reference_region: Optional[ReferenceRegion] = None
    reference_regions: Mapping[str, Tuple[ReferenceRegion, ...]] = field(default_factory=dict)
    unsupported_reference_contigs: Tuple[str, ...] = field(default_factory=tuple)

    @property
    def total_records(self) -> int:
        return len(self.normalized_records)

    @property
    def valid_gapless_records(self) -> Tuple[NormalizedChangeSeqRecord, ...]:
        return tuple(
            r for r in self.normalized_records if r.classification == RecordClassification.VALID_GAPLESS
        )

    def by_classification(
        self, classification: RecordClassification
    ) -> Tuple[NormalizedChangeSeqRecord, ...]:
        return tuple(r for r in self.normalized_records if r.classification == classification)

    def unique_guides_in_valid_gapless(self) -> Dict[str, str]:
        """Returns `{guide_id: spacer_20}` across all `VALID_GAPLESS` records."""
        guides: Dict[str, str] = {}
        for rec in self.normalized_records:
            if rec.classification == RecordClassification.VALID_GAPLESS:
                guides.setdefault(rec.guide_id, rec.guide_spacer_20)
        return guides

    def recoverable_records(
        self, profile: EvaluationProfile
    ) -> Tuple[NormalizedChangeSeqRecord, ...]:
        """Returns valid gapless records within the given profile's mismatch and PAM rules."""
        return tuple(
            r for r in self.normalized_records if profile.matches_experimental_record(r)
        )
