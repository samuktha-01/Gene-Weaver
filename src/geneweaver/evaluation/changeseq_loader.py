"""Read-only loader and record normalizer for CHANGE-seq Supplementary Table 3."""

from collections import Counter
from pathlib import Path
import re
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import openpyxl

from geneweaver.alignment.models import Strand
from geneweaver.evaluation.dataset_models import (
    ChangeSeqDataset,
    ExperimentalSiteKey,
    FastaReferenceScope,
    NormalizedChangeSeqRecord,
    PAMCategory,
    RawChangeSeqRecord,
    RecordClassification,
    ReferenceRegion,
)
from geneweaver.genomic_parser.exceptions import InvalidSequenceError
from geneweaver.genomic_parser.fasta_reader import FastaReader
from geneweaver.scoring.mismatch_analyzer import MismatchAnalyzer
from geneweaver.scoring.pam_evaluator import IUPACMatcher
from geneweaver.sequence_processor.normalizer import SequenceNormalizer


# Explicit GRCh38 primary assembly mapping between UCSC names (CHANGE-seq) and RefSeq accessions (NCBI FASTA)
UCSC_TO_REFSEQ: Dict[str, str] = {
    "chr1": "NC_000001.11",
    "chr2": "NC_000002.12",
    "chr3": "NC_000003.12",
    "chr4": "NC_000004.12",
    "chr5": "NC_000005.10",
    "chr6": "NC_000006.12",
    "chr7": "NC_000007.14",
    "chr8": "NC_000008.11",
    "chr9": "NC_000009.12",
    "chr10": "NC_000010.11",
    "chr11": "NC_000011.10",
    "chr12": "NC_000012.12",
    "chr13": "NC_000013.11",
    "chr14": "NC_000014.9",
    "chr15": "NC_000015.10",
    "chr16": "NC_000016.10",
    "chr17": "NC_000017.11",
    "chr18": "NC_000018.10",
    "chr19": "NC_000019.10",
    "chr20": "NC_000020.11",
    "chr21": "NC_000021.9",
    "chr22": "NC_000022.11",
    "chrX": "NC_000023.11",
    "chrY": "NC_000024.10",
    "chrM": "NC_012920.1",
}

REFSEQ_TO_UCSC: Dict[str, str] = {v: k for k, v in UCSC_TO_REFSEQ.items()}

DEFAULT_TABLE3_SHEET = "CHANGE-seq_Supp_Table_3"

_REQUIRED_TABLE3_COLUMNS = (
    "chrom",
    "chromStart",
    "chromEnd",
    "name",
    "CHANGEseq_reads",
    "strand",
    "offtarget_sequence",
    "chromStart:chromEnd",
    "distance",
    "target",
)

_SHARED_MISMATCH_ANALYZER = MismatchAnalyzer(seed_start=11, seed_end=20, spacer_length=20)
_SHARED_NORMALIZER = SequenceNormalizer()


def normalize_guide_id(guide_id: str) -> str:
    """Normalizes zero-padded Table 5 guide identifiers (e.g. `AAVS1_site_01` -> `AAVS1_site_1`)."""
    clean = str(guide_id).strip()
    return re.sub(r"_site_0+(\d+)$", r"_site_\1", clean)


def normalize_chromosome_to_ucsc(
    chromosome_or_accession: str,
    refseq_to_ucsc: Optional[Mapping[str, str]] = None,
) -> str:
    """Maps a RefSeq accession or chromosome identifier to canonical UCSC `chr*` format."""
    lookup = refseq_to_ucsc or REFSEQ_TO_UCSC
    clean = str(chromosome_or_accession).strip()
    if clean in lookup:
        return lookup[clean]
    if clean.startswith("chr"):
        return clean.split(":", 1)[0]
    if ":" in clean and "NC_" in clean:
        match = re.search(r"(NC_\d+\.\d+)", clean)
        if match and match.group(1) in lookup:
            return lookup[match.group(1)]
    return clean


def classify_pam(pam_sequence: str) -> PAMCategory:
    """Classifies a 3-nt PAM motif using GeneWeaver's IUPACMatcher."""
    clean = str(pam_sequence).strip().upper()
    if len(clean) != 3 or set(clean) - set("ACGTURYSWKMBDHVN"):
        return PAMCategory.UNKNOWN
    if IUPACMatcher.matches(clean, "NGG"):
        return PAMCategory.NGG
    if IUPACMatcher.matches(clean, "NAG"):
        return PAMCategory.NAG
    if IUPACMatcher.matches(clean, "NGA"):
        return PAMCategory.NGA
    return PAMCategory.OTHER


def convert_bed_to_1based(chrom_start_0based: int, chrom_end_exclusive: int) -> Tuple[int, int]:
    """Converts BED 0-based half-open coordinates `[start, end)` to 1-based inclusive `(start+1, end)`."""
    if chrom_start_0based < 0:
        raise ValueError(f"chromStart cannot be negative, got {chrom_start_0based}")
    if chrom_end_exclusive <= chrom_start_0based:
        raise ValueError(
            f"chromEnd ({chrom_end_exclusive}) must exceed chromStart ({chrom_start_0based})"
        )
    return chrom_start_0based + 1, chrom_end_exclusive


def _resolve_fasta_ucsc_chromosome(
    identifier: str,
    accession: str,
    refseq_to_ucsc: Mapping[str, str],
    ucsc_to_refseq: Mapping[str, str],
) -> Optional[str]:
    """Resolves a FASTA record header to a supported primary UCSC chromosome or None."""
    mapped = refseq_to_ucsc.get(accession)
    if mapped is not None:
        return mapped
    supported_ucsc = set(ucsc_to_refseq.keys()) | set(refseq_to_ucsc.values())
    candidate = identifier.split(":")[0]
    if candidate in supported_ucsc:
        return candidate
    return None


def inspect_fasta_reference_scope(
    fasta_path: Union[Path, str],
    refseq_to_ucsc: Optional[Mapping[str, str]] = None,
    ucsc_to_refseq: Optional[Mapping[str, str]] = None,
) -> FastaReferenceScope:
    """Streams all FASTA records without buffering sequences to inspect reference scope.

    Preserves `single_region` only when the FASTA contains a single supported sliced
    record with explicit `:start-end` coordinates. Whole-chromosome and multi-chromosome
    FASTAs yield `single_region=None` and populate `regions_by_chrom` per chromosome,
    while retaining unmapped contig identifiers in `unsupported_contigs`.
    """
    r2u = refseq_to_ucsc or REFSEQ_TO_UCSC
    u2r = ucsc_to_refseq or UCSC_TO_REFSEQ
    reader = FastaReader(fasta_path, allow_ambiguity=True)
    records_count = 0
    has_only_sliced = True
    regions_map: Dict[str, List[ReferenceRegion]] = {}
    unsupported: List[str] = []

    for meta, segments in reader.stream_record_streams(segment_size=65_536):
        records_count += 1
        for _seg in segments:
            pass
        ucsc = _resolve_fasta_ucsc_chromosome(
            identifier=meta.identifier,
            accession=meta.accession,
            refseq_to_ucsc=r2u,
            ucsc_to_refseq=u2r,
        )
        if ucsc is None:
            has_only_sliced = False
            unsupported.append(meta.identifier)
            continue

        coords = meta.coordinates
        if coords is None:
            has_only_sliced = False
            if meta.length <= 0:
                raise ValueError(
                    f"FASTA record '{meta.identifier}' has no coordinates and zero sequence length"
                )
            start_1based, end_1based = 1, meta.length
        else:
            start_1based, end_1based = coords

        refseq_acc = meta.accession if meta.accession in r2u else u2r.get(ucsc, meta.accession)
        region = ReferenceRegion(
            ucsc_chromosome=ucsc,
            refseq_accession=refseq_acc,
            start_1based=start_1based,
            end_1based=end_1based,
        )
        regions_map.setdefault(ucsc, []).append(region)

    if records_count == 0:
        raise ValueError(f"No FASTA records found in {fasta_path}")

    frozen_regions = {chrom: tuple(regs) for chrom, regs in regions_map.items()}
    single_region: Optional[ReferenceRegion] = None
    if (
        records_count == 1
        and has_only_sliced
        and not unsupported
        and len(frozen_regions) == 1
    ):
        only_regions = next(iter(frozen_regions.values()))
        if len(only_regions) == 1:
            single_region = only_regions[0]

    return FastaReferenceScope(
        records_count=records_count,
        regions_by_chrom=frozen_regions,
        unsupported_contigs=tuple(unsupported),
        single_region=single_region,
    )


def reference_region_from_fasta(
    fasta_path: Union[Path, str],
    refseq_to_ucsc: Optional[Mapping[str, str]] = None,
    ucsc_to_refseq: Optional[Mapping[str, str]] = None,
) -> Optional[ReferenceRegion]:
    """Returns a single sliced ReferenceRegion, or None for whole/multi-chromosome FASTAs."""
    scope = inspect_fasta_reference_scope(
        fasta_path,
        refseq_to_ucsc=refseq_to_ucsc,
        ucsc_to_refseq=ucsc_to_refseq,
    )
    return scope.single_region


def _to_optional_int(value: object) -> Optional[int]:
    if value is None:
        return None
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, str):
        stripped = value.strip()
        if stripped and stripped.lstrip("-").isdigit():
            return int(stripped)
    return None


def _compute_spacer_and_seed_mismatches(
    guide_spacer_20: str,
    target_sequence: str,
    analyzer: MismatchAnalyzer,
) -> Tuple[int, int, int]:
    """Computes (total_spacer_mm, seed_mm, non_seed_mm) using GeneWeaver's seed definition."""
    try:
        analysis = analyzer.analyze_sequences(guide_spacer_20, target_sequence[:20])
        return (
            analysis.total_mismatches,
            analysis.seed_mismatches,
            analysis.non_seed_mismatches,
        )
    except InvalidSequenceError:
        # Fallback if a synthetic test supplies an IUPAC symbol inside the 20-nt spacer
        g20 = guide_spacer_20[:20].upper()
        t20 = target_sequence[:20].upper()
        total = 0
        seed = 0
        for idx, (gb, tb) in enumerate(zip(g20, t20), start=1):
            if gb != tb:
                total += 1
                if analyzer.seed_start <= idx <= analyzer.seed_end:
                    seed += 1
        return total, seed, total - seed


def _classify_structural(
    raw: RawChangeSeqRecord,
    offtarget_seq: str,
    target_seq: str,
) -> Tuple[RecordClassification, str]:
    """Classifies sequence and coordinate structure independently of regional bounds."""
    if offtarget_seq == "#NAME?":
        return (
            RecordClassification.CORRUPTED_NAME_ERROR,
            "Excel '#NAME?' formula error in offtarget_sequence",
        )

    if (
        raw.chrom is None
        or raw.chrom_start is None
        or raw.chrom_end is None
        or raw.name is None
        or raw.strand not in ("+", "-")
        or raw.chrom_start < 0
        or raw.chrom_end <= raw.chrom_start
        or not offtarget_seq
        or not target_seq
    ):
        return (
            RecordClassification.CORRUPTED_NAME_ERROR,
            "Missing or invalid coordinate, strand, guide, or sequence field",
        )

    invalid_chars = set(offtarget_seq) - set("ACGT-")
    if invalid_chars:
        return (
            RecordClassification.CORRUPTED_NAME_ERROR,
            f"Unexpected sequence characters {sorted(invalid_chars)}",
        )

    span = raw.chrom_end - raw.chrom_start
    slen = len(offtarget_seq)
    has_dash = "-" in offtarget_seq

    if not has_dash and span == 23 and slen == 23:
        return RecordClassification.VALID_GAPLESS, ""
    if has_dash and span == 22 and slen == 23:
        return RecordClassification.DNA_BULGE, "DNA bulge (1-nt deletion '-', span=22, len=23)"
    if not has_dash and span == 24 and slen == 24:
        return RecordClassification.RNA_BULGE, "RNA bulge (1-nt insertion, span=24, len=24)"
    return (
        RecordClassification.COMBINED_INDEL,
        f"Complex indel/gap structure (span={span}, seq_len={slen}, has_dash={has_dash})",
    )


def normalize_record(
    raw: RawChangeSeqRecord,
    reference_region: Optional[ReferenceRegion] = None,
    analyzer: MismatchAnalyzer = _SHARED_MISMATCH_ANALYZER,
    ucsc_to_refseq: Mapping[str, str] = UCSC_TO_REFSEQ,
    reference_regions: Optional[Mapping[str, Sequence[ReferenceRegion]]] = None,
) -> NormalizedChangeSeqRecord:
    """Normalizes and classifies a raw Table 3 record without altering the raw source data."""
    chrom_ucsc = (raw.chrom or "").strip()
    chrom_refseq = ucsc_to_refseq.get(chrom_ucsc)
    guide_id = (raw.name or "").strip()
    norm_guide = normalize_guide_id(guide_id) if guide_id else ""

    raw_target = (raw.target or "").strip().upper().replace("U", "T")
    guide_spacer_20 = raw_target[:20] if len(raw_target) >= 20 else raw_target
    guide_pam = raw_target[20:23] if len(raw_target) >= 23 else ""

    raw_ot = (raw.offtarget_sequence or "").strip()
    ot_norm = raw_ot if raw_ot == "#NAME?" else raw_ot.upper().replace("U", "T")

    strand_str = (raw.strand or "+").strip()
    strand_enum = Strand.from_symbol(strand_str) if strand_str in ("+", "-") else Strand.FORWARD

    if raw.chrom_start is not None and raw.chrom_end is not None and raw.chrom_end > raw.chrom_start and raw.chrom_start >= 0:
        start_1, end_1 = convert_bed_to_1based(raw.chrom_start, raw.chrom_end)
    else:
        start_1, end_1 = (raw.chrom_start or 0) + 1, (raw.chrom_end or 0)

    # Explicit contig check and regional scoping prior to structural classification
    classification: Optional[RecordClassification] = None
    note = ""
    if chrom_ucsc and chrom_refseq is None:
        classification = RecordClassification.UNSUPPORTED_CONTIG
        note = f"Unsupported chromosome or contig '{chrom_ucsc}'"
    elif reference_region is not None:
        if (
            raw.chrom_start is None
            or raw.chrom_end is None
            or chrom_ucsc != reference_region.ucsc_chromosome
            or end_1 < reference_region.start_1based
            or start_1 > reference_region.end_1based
        ):
            classification = RecordClassification.OUT_OF_REGION
            note = "Outside target reference region bounds"
        elif not (
            start_1 >= reference_region.start_1based
            and end_1 <= reference_region.end_1based
        ):
            classification = RecordClassification.PARTIAL_BOUNDARY_OVERLAP
            note = (
                f"Partially overlaps {reference_region.ucsc_chromosome}:"
                f"{reference_region.start_1based}-{reference_region.end_1based}"
            )
    elif reference_regions is not None:
        chrom_regions = reference_regions.get(chrom_ucsc, ())
        if raw.chrom_start is None or raw.chrom_end is None or not chrom_regions:
            classification = RecordClassification.OUT_OF_REGION
            note = "Outside target reference chromosome/region bounds"
        elif any(
            start_1 >= reg.start_1based and end_1 <= reg.end_1based
            for reg in chrom_regions
        ):
            classification = None
        else:
            overlapping = [
                reg
                for reg in chrom_regions
                if not (end_1 < reg.start_1based or start_1 > reg.end_1based)
            ]
            if overlapping:
                reg = overlapping[0]
                classification = RecordClassification.PARTIAL_BOUNDARY_OVERLAP
                note = (
                    f"Partially overlaps {reg.ucsc_chromosome}:"
                    f"{reg.start_1based}-{reg.end_1based}"
                )
            else:
                classification = RecordClassification.OUT_OF_REGION
                note = "Outside target reference region bounds"

    if classification is None:
        classification, note = _classify_structural(raw, ot_norm, raw_target)

    # PAM and mismatch extraction for gapless and structurally readable sequences
    pam_seq = ""
    pam_cat = PAMCategory.UNKNOWN
    if ot_norm != "#NAME?" and len(ot_norm) >= 3:
        pam_seq = ot_norm[-3:]
        if "-" not in pam_seq:
            pam_cat = classify_pam(pam_seq)

    spacer_mm: Optional[int] = None
    seed_mm: Optional[int] = None
    non_seed_mm: Optional[int] = None
    if (
        classification == RecordClassification.VALID_GAPLESS
        and len(guide_spacer_20) == 20
        and len(ot_norm) == 23
    ):
        spacer_mm, seed_mm, non_seed_mm = _compute_spacer_and_seed_mismatches(
            guide_spacer_20=guide_spacer_20,
            target_sequence=ot_norm,
            analyzer=analyzer,
        )

    site_key = ExperimentalSiteKey(
        guide_id=guide_id,
        chromosome=chrom_ucsc,
        start_1based=start_1,
        end_1based=end_1,
        strand=strand_enum.sign,
        target_sequence=ot_norm,
    )

    return NormalizedChangeSeqRecord(
        raw=raw,
        classification=classification,
        guide_id=guide_id,
        normalized_guide_id=norm_guide,
        guide_spacer_20=guide_spacer_20,
        guide_pam_pattern=guide_pam,
        chromosome_ucsc=chrom_ucsc,
        chromosome_refseq=chrom_refseq,
        start_1based=start_1,
        end_1based=end_1,
        strand=strand_enum,
        target_sequence=ot_norm,
        pam_sequence=pam_seq,
        pam_category=pam_cat,
        spacer_mismatch_count=spacer_mm,
        seed_mismatch_count=seed_mm,
        non_seed_mismatch_count=non_seed_mm,
        changeseq_distance=raw.distance,
        changeseq_reads=raw.changeseq_reads if raw.changeseq_reads is not None else 0,
        site_key=site_key,
        structural_note=note,
    )


def normalize_records(
    raw_records: Iterable[RawChangeSeqRecord],
    source_path: Optional[Path] = None,
    reference_region: Optional[ReferenceRegion] = None,
    analyzer: MismatchAnalyzer = _SHARED_MISMATCH_ANALYZER,
    ucsc_to_refseq: Mapping[str, str] = UCSC_TO_REFSEQ,
    reference_regions: Optional[Mapping[str, Sequence[ReferenceRegion]]] = None,
    unsupported_reference_contigs: Sequence[str] = (),
) -> ChangeSeqDataset:
    """Normalizes and classifies an iterable of `RawChangeSeqRecord` items into a `ChangeSeqDataset`."""
    raw_list: List[RawChangeSeqRecord] = []
    norm_list: List[NormalizedChangeSeqRecord] = []
    counts: Counter = Counter()

    for raw in raw_records:
        raw_list.append(raw)
        norm = normalize_record(
            raw=raw,
            reference_region=reference_region,
            analyzer=analyzer,
            ucsc_to_refseq=ucsc_to_refseq,
            reference_regions=reference_regions,
        )
        norm_list.append(norm)
        counts[norm.classification] += 1

    resolved_regions: Dict[str, Tuple[ReferenceRegion, ...]] = {}
    if reference_regions is not None:
        resolved_regions = {
            chrom: tuple(regs) for chrom, regs in reference_regions.items()
        }
    elif reference_region is not None:
        resolved_regions = {reference_region.ucsc_chromosome: (reference_region,)}

    return ChangeSeqDataset(
        source_path=source_path,
        raw_records=tuple(raw_list),
        normalized_records=tuple(norm_list),
        classification_counts=dict(counts),
        reference_region=reference_region,
        reference_regions=resolved_regions,
        unsupported_reference_contigs=tuple(unsupported_reference_contigs),
    )


def read_changeseq_table3_raw(
    xlsx_path: Union[Path, str],
    sheet_name: str = DEFAULT_TABLE3_SHEET,
) -> List[RawChangeSeqRecord]:
    """Reads all raw rows from CHANGE-seq Supplementary Table 3 strictly read-only."""
    resolved = Path(xlsx_path).resolve()
    if not resolved.exists():
        raise FileNotFoundError(f"CHANGE-seq workbook not found: {resolved}")

    wb = openpyxl.load_workbook(resolved, read_only=True, data_only=True)
    try:
        if sheet_name not in wb.sheetnames:
            raise KeyError(
                f"Worksheet '{sheet_name}' not found in {resolved.name}. Available: {wb.sheetnames}"
            )
        ws = wb[sheet_name]
        row_iter = ws.iter_rows(values_only=True)
        try:
            header_row = next(row_iter)
        except StopIteration as exc:
            raise ValueError(f"Worksheet '{sheet_name}' in {resolved.name} is empty") from exc

        col_index: Dict[str, int] = {}
        for idx, col_val in enumerate(header_row):
            if col_val is not None:
                col_index[str(col_val).strip()] = idx

        missing_cols = [c for c in _REQUIRED_TABLE3_COLUMNS if c not in col_index]
        if missing_cols:
            raise ValueError(
                f"Worksheet '{sheet_name}' missing required columns: {missing_cols}"
            )

        i_chrom = col_index["chrom"]
        i_start = col_index["chromStart"]
        i_end = col_index["chromEnd"]
        i_name = col_index["name"]
        i_reads = col_index["CHANGEseq_reads"]
        i_strand = col_index["strand"]
        i_ot = col_index["offtarget_sequence"]
        i_coord = col_index["chromStart:chromEnd"]
        i_dist = col_index["distance"]
        i_tgt = col_index["target"]

        raw_records: List[RawChangeSeqRecord] = []
        for row_num, row in enumerate(row_iter, start=2):
            if all(v is None for v in row):
                continue

            def _cell(i: int):
                return row[i] if i < len(row) else None

            raw_records.append(
                RawChangeSeqRecord(
                    source_row=row_num,
                    chrom=str(_cell(i_chrom)).strip() if _cell(i_chrom) is not None else None,
                    chrom_start=_to_optional_int(_cell(i_start)),
                    chrom_end=_to_optional_int(_cell(i_end)),
                    name=str(_cell(i_name)).strip() if _cell(i_name) is not None else None,
                    changeseq_reads=_to_optional_int(_cell(i_reads)),
                    strand=str(_cell(i_strand)).strip() if _cell(i_strand) is not None else None,
                    offtarget_sequence=(
                        str(_cell(i_ot)).strip() if _cell(i_ot) is not None else None
                    ),
                    coord_string=str(_cell(i_coord)).strip() if _cell(i_coord) is not None else None,
                    distance=_to_optional_int(_cell(i_dist)),
                    target=str(_cell(i_tgt)).strip() if _cell(i_tgt) is not None else None,
                )
            )
        return raw_records
    finally:
        wb.close()


def load_changeseq_table3(
    xlsx_path: Union[Path, str],
    sheet_name: str = DEFAULT_TABLE3_SHEET,
    reference_region: Optional[ReferenceRegion] = None,
    reference_fasta: Optional[Union[Path, str]] = None,
    ucsc_to_refseq: Mapping[str, str] = UCSC_TO_REFSEQ,
    refseq_to_ucsc: Mapping[str, str] = REFSEQ_TO_UCSC,
    reference_regions: Optional[Mapping[str, Sequence[ReferenceRegion]]] = None,
) -> ChangeSeqDataset:
    """Loads, normalizes, and classifies CHANGE-seq Supplementary Table 3."""
    unsupported_contigs: Tuple[str, ...] = ()
    if reference_region is None and reference_regions is None and reference_fasta is not None:
        scope = inspect_fasta_reference_scope(
            reference_fasta,
            refseq_to_ucsc=refseq_to_ucsc,
            ucsc_to_refseq=ucsc_to_refseq,
        )
        reference_region = scope.single_region
        reference_regions = scope.regions_by_chrom
        unsupported_contigs = scope.unsupported_contigs
    resolved = Path(xlsx_path).resolve()
    raw_records = read_changeseq_table3_raw(resolved, sheet_name=sheet_name)
    return normalize_records(
        raw_records=raw_records,
        source_path=resolved,
        reference_region=reference_region,
        ucsc_to_refseq=ucsc_to_refseq,
        reference_regions=reference_regions,
        unsupported_reference_contigs=unsupported_contigs,
    )
