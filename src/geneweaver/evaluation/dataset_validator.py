"""Validation utilities for loaded CHANGE-seq datasets and reference parity."""

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Tuple, Union

from geneweaver.alignment.models import Strand
from geneweaver.alignment.reverse_complement import reverse_complement
from geneweaver.evaluation.changeseq_loader import REFSEQ_TO_UCSC, normalize_chromosome_to_ucsc
from geneweaver.evaluation.dataset_models import (
    ChangeSeqDataset,
    NormalizedChangeSeqRecord,
    RecordClassification,
)
from geneweaver.genomic_parser.fasta_reader import FastaReader


@dataclass(frozen=True)
class ParityMismatch:
    """Recorded discrepancy between an experimental CHANGE-seq target sequence and the reference FASTA."""

    source_row: int
    guide_id: str
    chromosome: str
    start_1based: int
    end_1based: int
    strand: str
    expected_experimental: str
    observed_reference: str


@dataclass(frozen=True)
class DatasetValidationReport:
    """Structured integrity, duplicate, and reference-parity report for a ChangeSeqDataset."""

    total_records: int
    classification_counts: Dict[RecordClassification, int]
    intra_guide_duplicate_count: int
    intra_guide_duplicates: Tuple[Tuple[str, str, int, int, str], ...]
    cross_guide_shared_locus_count: int
    cross_guide_shared_loci: Dict[Tuple[str, int, int, str], Tuple[str, ...]]
    coordinate_string_mismatch_rows: Tuple[int, ...]
    corrupted_rows: Tuple[int, ...]
    non_canonical_spacer_rows: Tuple[int, ...]
    parity_checked: int = 0
    parity_matched: int = 0
    parity_mismatches: Tuple[ParityMismatch, ...] = field(default_factory=tuple)
    unsupported_reference_contigs: Tuple[str, ...] = field(default_factory=tuple)
    warnings: Tuple[str, ...] = field(default_factory=tuple)

    @property
    def is_parity_clean(self) -> bool:
        return len(self.parity_mismatches) == 0

    @property
    def has_intra_guide_duplicates(self) -> bool:
        return self.intra_guide_duplicate_count > 0

    def to_dict(self) -> Dict[str, object]:
        return {
            "total_records": self.total_records,
            "classification_counts": {k.value: v for k, v in self.classification_counts.items()},
            "intra_guide_duplicate_count": self.intra_guide_duplicate_count,
            "cross_guide_shared_locus_count": self.cross_guide_shared_locus_count,
            "coordinate_string_mismatch_count": len(self.coordinate_string_mismatch_rows),
            "corrupted_row_count": len(self.corrupted_rows),
            "non_canonical_spacer_row_count": len(self.non_canonical_spacer_rows),
            "parity_checked": self.parity_checked,
            "parity_matched": self.parity_matched,
            "parity_mismatch_count": len(self.parity_mismatches),
            "unsupported_reference_contigs": list(self.unsupported_reference_contigs),
            "warnings": list(self.warnings),
        }


def check_fasta_sequence_parity(
    records: Tuple[NormalizedChangeSeqRecord, ...],
    reference_fasta: Union[Path, str],
    refseq_to_ucsc: Mapping[str, str] = REFSEQ_TO_UCSC,
) -> Tuple[int, int, Tuple[ParityMismatch, ...]]:
    """Checks 1-based experimental sequences against a reference FASTA via bounded-memory streaming."""
    by_chrom: Dict[str, List[NormalizedChangeSeqRecord]] = defaultdict(list)
    for rec in records:
        if rec.classification == RecordClassification.VALID_GAPLESS:
            by_chrom[rec.chromosome_ucsc].append(rec)

    if not by_chrom:
        return 0, 0, ()

    checked = 0
    matched = 0
    mismatches: List[ParityMismatch] = []

    reader = FastaReader(reference_fasta, allow_ambiguity=True)
    for meta, segments in reader.stream_record_streams(segment_size=262_144):
        ucsc_chrom = normalize_chromosome_to_ucsc(
            meta.accession,
            refseq_to_ucsc=refseq_to_ucsc,
        )
        targets = by_chrom.get(ucsc_chrom)
        if not targets:
            for _ in segments:
                pass
            continue

        reg_start_1based = meta.coordinates[0] if meta.coordinates else 1
        # Sort by start coordinate for a single linear streaming pass
        sorted_targets = sorted(targets, key=lambda r: r.start_1based)
        target_idx = 0
        total_targets = len(sorted_targets)

        buf = ""
        buf_global_start_0 = reg_start_1based - 1

        for seg in segments:
            if not seg:
                continue
            buf += seg
            buf_global_end_0 = buf_global_start_0 + len(buf)

            while target_idx < total_targets:
                rec = sorted_targets[target_idx]
                rec_start_0 = rec.start_1based - 1
                rec_end_0 = rec.end_1based

                if rec_start_0 < buf_global_start_0:
                    target_idx += 1
                    continue
                if rec_end_0 > buf_global_end_0:
                    break

                local_s = rec_start_0 - buf_global_start_0
                local_e = rec_end_0 - buf_global_start_0
                ref_slice = buf[local_s:local_e]
                oriented = (
                    ref_slice
                    if rec.strand == Strand.FORWARD
                    else reverse_complement(ref_slice)
                )
                checked += 1
                if oriented == rec.target_sequence:
                    matched += 1
                else:
                    mismatches.append(
                        ParityMismatch(
                            source_row=rec.raw.source_row,
                            guide_id=rec.guide_id,
                            chromosome=rec.chromosome_ucsc,
                            start_1based=rec.start_1based,
                            end_1based=rec.end_1based,
                            strand=rec.strand.sign,
                            expected_experimental=rec.target_sequence,
                            observed_reference=oriented,
                        )
                    )
                target_idx += 1

            # Retain at most a tiny tail covering unfinished sites spanning the segment boundary
            if target_idx < total_targets:
                keep_from_0 = max(buf_global_start_0, sorted_targets[target_idx].start_1based - 1)
                trim = min(len(buf), max(0, keep_from_0 - buf_global_start_0))
                if trim > 0:
                    buf = buf[trim:]
                    buf_global_start_0 += trim
            else:
                buf_global_start_0 = buf_global_end_0
                buf = ""

    return checked, matched, tuple(mismatches)


def validate_changeseq_dataset(
    dataset: ChangeSeqDataset,
    reference_fasta: Optional[Union[Path, str]] = None,
    refseq_to_ucsc: Mapping[str, str] = REFSEQ_TO_UCSC,
) -> DatasetValidationReport:
    """Runs structural, duplicate, coordinate, and optional FASTA sequence-parity checks."""
    coord_key_counts: Counter = Counter()
    shared_locus_guides: Dict[Tuple[str, int, int, str], List[str]] = defaultdict(list)
    coord_mismatch_rows: List[int] = []
    corrupted_rows: List[int] = []
    non_canonical_spacer_rows: List[int] = []

    for rec in dataset.normalized_records:
        if rec.classification == RecordClassification.CORRUPTED_NAME_ERROR:
            corrupted_rows.append(rec.raw.source_row)

        if rec.classification == RecordClassification.VALID_GAPLESS:
            coord_key_counts[rec.site_key.coordinate_key] += 1
            locus = (
                rec.chromosome_ucsc,
                rec.start_1based,
                rec.end_1based,
                rec.strand.sign,
            )
            if rec.guide_id not in shared_locus_guides[locus]:
                shared_locus_guides[locus].append(rec.guide_id)

            expected_coord = f"{rec.chromosome_ucsc}:{rec.start_1based}-{rec.end_1based}:{rec.strand.sign}"
            if rec.raw.coord_string and rec.raw.coord_string != expected_coord:
                coord_mismatch_rows.append(rec.raw.source_row)

            if len(rec.guide_spacer_20) != 20 or set(rec.guide_spacer_20) - set("ACGT"):
                non_canonical_spacer_rows.append(rec.raw.source_row)

    intra_dups = tuple(k for k, v in coord_key_counts.items() if v > 1)
    cross_shared = {
        locus: tuple(guides)
        for locus, guides in shared_locus_guides.items()
        if len(guides) > 1
    }

    parity_checked = 0
    parity_matched = 0
    parity_mismatches: Tuple[ParityMismatch, ...] = ()
    if reference_fasta is not None:
        parity_checked, parity_matched, parity_mismatches = check_fasta_sequence_parity(
            dataset.normalized_records,
            reference_fasta=reference_fasta,
            refseq_to_ucsc=refseq_to_ucsc,
        )

    warnings: List[str] = []
    if corrupted_rows:
        warnings.append(
            f"Detected {len(corrupted_rows)} corrupted/#NAME? records (excluded from gapless evaluation)."
        )
    if intra_dups:
        warnings.append(
            f"Detected {len(intra_dups)} duplicate intra-guide coordinate keys."
        )
    if cross_shared:
        warnings.append(
            f"Detected {len(cross_shared)} genomic loci shared across multiple distinct guides."
        )
    if parity_mismatches:
        warnings.append(
            f"Detected {len(parity_mismatches)} sequence parity mismatches against reference FASTA."
        )
    if dataset.unsupported_reference_contigs:
        preview = ", ".join(dataset.unsupported_reference_contigs[:10])
        suffix = "..." if len(dataset.unsupported_reference_contigs) > 10 else ""
        warnings.append(
            f"Retained {len(dataset.unsupported_reference_contigs)} unsupported FASTA contig(s) "
            f"outside canonical GRCh38 primary chromosomes: {preview}{suffix}."
        )
    unsupported_rows = dataset.classification_counts.get(RecordClassification.UNSUPPORTED_CONTIG, 0)
    if unsupported_rows:
        warnings.append(
            f"Detected {unsupported_rows} experimental record(s) on unsupported contigs."
        )

    return DatasetValidationReport(
        total_records=dataset.total_records,
        classification_counts=dict(dataset.classification_counts),
        intra_guide_duplicate_count=len(intra_dups),
        intra_guide_duplicates=intra_dups,
        cross_guide_shared_locus_count=len(cross_shared),
        cross_guide_shared_loci=cross_shared,
        coordinate_string_mismatch_rows=tuple(coord_mismatch_rows),
        corrupted_rows=tuple(corrupted_rows),
        non_canonical_spacer_rows=tuple(non_canonical_spacer_rows),
        parity_checked=parity_checked,
        parity_matched=parity_matched,
        parity_mismatches=parity_mismatches,
        unsupported_reference_contigs=dataset.unsupported_reference_contigs,
        warnings=tuple(warnings),
    )
