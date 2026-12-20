"""Prediction normalization, coordinate alignment, and experimental matching."""

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

from geneweaver.evaluation.changeseq_loader import (
    REFSEQ_TO_UCSC,
    classify_pam,
    normalize_chromosome_to_ucsc,
)
from geneweaver.evaluation.dataset_models import (
    ChangeSeqDataset,
    EvaluationProfile,
    NormalizedChangeSeqRecord,
    PAMCategory,
    RecordClassification,
    ReferenceRegion,
)
from geneweaver.genomic_parser.fasta_reader import FastaReader
from geneweaver.genomic_parser.records import FastaRecord, FastaRecordMetadata
from geneweaver.pipeline.cpu_pipeline import CPUPipeline, PipelineConfig, PipelineResult
from geneweaver.result_manager.exporter import ResultExporter
from geneweaver.scoring.candidate_ranker import CandidateRankingResult
from geneweaver.scoring.mismatch_scorer import ScoredCandidateHit


@dataclass(frozen=True)
class NormalizedPrediction:
    """Normalized GeneWeaver candidate prediction aligned to CHANGE-seq comparison coordinates."""

    guide_id: str
    chromosome_ucsc: str
    full_window_start_1based: int
    full_window_end_1based: int
    strand: str
    target_sequence: str
    pam_sequence: str
    pam_category: PAMCategory
    mismatch_count: int
    seed_mismatches: int
    score: float
    raw_score: float
    rank: int

    @property
    def coordinate_key(self) -> Tuple[str, str, int, int, str]:
        """Matching key `(guide_id, chromosome_ucsc, full_start_1based, full_end_1based, strand)`."""
        return (
            self.guide_id,
            self.chromosome_ucsc,
            self.full_window_start_1based,
            self.full_window_end_1based,
            self.strand,
        )


@dataclass(frozen=True)
class MatchedSitePair:
    """Verified coordinate + sequence match between experimental record and GeneWeaver prediction."""

    experimental: NormalizedChangeSeqRecord
    prediction: NormalizedPrediction


@dataclass(frozen=True)
class SequenceDiscrepancy:
    """Records a coordinate-key match whose target_sequence differs from experimental data."""

    experimental: NormalizedChangeSeqRecord
    prediction: NormalizedPrediction


@dataclass(frozen=True)
class ComparisonResult:
    """Complete result of comparing GeneWeaver predictions against a CHANGE-seq dataset."""

    profile: EvaluationProfile
    total_experimental_records: int
    recoverable_records: Tuple[NormalizedChangeSeqRecord, ...]
    excluded_out_of_profile_records: Tuple[NormalizedChangeSeqRecord, ...]
    excluded_structural_counts: Dict[RecordClassification, int]
    matched_pairs: Tuple[MatchedSitePair, ...]
    missed_records: Tuple[NormalizedChangeSeqRecord, ...]
    sequence_discrepancies: Tuple[SequenceDiscrepancy, ...] = field(default_factory=tuple)
    predictions_by_guide: Dict[str, Tuple[NormalizedPrediction, ...]] = field(
        default_factory=dict
    )

    @property
    def recoverable_count(self) -> int:
        return len(self.recoverable_records)

    @property
    def recovered_count(self) -> int:
        return len(self.matched_pairs)

    @property
    def missed_count(self) -> int:
        return len(self.missed_records)


def _extract_full_window_from_row(row: Mapping[str, Any]) -> Tuple[int, int]:
    """Reconstructs 1-based inclusive 23-bp window bounds from exported CSV/JSON row fields."""
    g_start = int(row["genomic_start"])
    g_end = int(row["genomic_end"])
    p_start = row.get("genomic_pam_start")
    p_end = row.get("genomic_pam_end")
    starts = [g_start]
    ends = [g_end]
    if p_start is not None and int(p_start) > 0:
        starts.append(int(p_start))
    if p_end is not None and int(p_end) > 0:
        ends.append(int(p_end))
    return min(starts), max(ends)


def normalize_predictions(
    guide_id: str,
    predictions: Union[
        PipelineResult,
        CandidateRankingResult,
        Sequence[ScoredCandidateHit],
        Sequence[Mapping[str, Any]],
    ],
    fasta_records: Optional[Mapping[str, Union[FastaRecord, FastaRecordMetadata]]] = None,
    reference_region: Optional[ReferenceRegion] = None,
    refseq_to_ucsc: Mapping[str, str] = REFSEQ_TO_UCSC,
) -> Tuple[NormalizedPrediction, ...]:
    """Converts GeneWeaver predictions into normalized full-window 1-based prediction objects."""
    preserve_input_order = isinstance(predictions, (PipelineResult, CandidateRankingResult))
    if isinstance(predictions, PipelineResult):
        items: Sequence[Any] = predictions.hits
    elif isinstance(predictions, CandidateRankingResult):
        items = predictions.hits
    else:
        items = predictions

    if not items:
        return ()

    # Preserve input ranking if already sorted, otherwise sort deterministically by descending score
    if isinstance(items[0], Mapping):
        ordered_rows = sorted(
            items,
            key=lambda r: (
                int(r["rank"]) if r.get("rank") is not None else 0,
                -float(r.get("score", 0.0)),
            ),
        )
        normalized: List[NormalizedPrediction] = []
        for idx, row in enumerate(ordered_rows, start=1):
            chrom_source = str(row.get("accession") or row.get("chromosome", ""))
            chrom_ucsc = normalize_chromosome_to_ucsc(chrom_source, refseq_to_ucsc=refseq_to_ucsc)
            win_start, win_end = _extract_full_window_from_row(row)
            pam_seq = str(row.get("pam_sequence", "")).upper()
            normalized.append(
                NormalizedPrediction(
                    guide_id=guide_id,
                    chromosome_ucsc=chrom_ucsc,
                    full_window_start_1based=win_start,
                    full_window_end_1based=win_end,
                    strand=str(row["strand"]).strip(),
                    target_sequence=str(row["target_sequence"]).strip().upper(),
                    pam_sequence=pam_seq,
                    pam_category=classify_pam(pam_seq),
                    mismatch_count=int(row["mismatch_count"]),
                    seed_mismatches=int(row["seed_mismatches"]),
                    score=float(row["score"]),
                    raw_score=float(row.get("raw_score", row["score"])),
                    rank=int(row.get("rank", idx)),
                )
            )
        return tuple(normalized)

    # Preserve CandidateRanker order for PipelineResult/CandidateRankingResult; otherwise reproduce its 6-tuple sort
    ordered_hits = (
        items
        if preserve_input_order
        else sorted(
            items,
            key=lambda h: (
                -h.score,
                h.mismatch_count,
                h.seed_mismatches,
                h.chromosome,
                h.protospacer_start,
                h.strand.sign,
            ),
        )
    )
    out: List[NormalizedPrediction] = []
    for idx, hit in enumerate(ordered_hits, start=1):
        rec_meta = fasta_records.get(hit.chromosome) if fasta_records else None
        if rec_meta is None and reference_region is not None:
            hit_ucsc = normalize_chromosome_to_ucsc(
                getattr(hit.candidate, "accession", hit.chromosome),
                refseq_to_ucsc=refseq_to_ucsc,
            )
            if hit_ucsc == reference_region.ucsc_chromosome:
                rec_meta = FastaRecordMetadata(
                    identifier=f"{reference_region.refseq_accession}:{reference_region.start_1based}-{reference_region.end_1based}",
                    length=reference_region.end_1based - reference_region.start_0based,
                )
        if rec_meta is None:
            fallback_meta = FastaRecordMetadata(identifier=hit.chromosome)
            if fallback_meta.coordinates is not None:
                s_1, e_1 = fallback_meta.coordinates
                rec_meta = FastaRecordMetadata(
                    identifier=hit.chromosome,
                    length=max(1, e_1 - s_1 + 1),
                )

        coords = ResultExporter.calculate_genomic_coordinates(hit, rec_meta)
        win_start, win_end = _extract_full_window_from_row(coords)
        chrom_source = rec_meta.accession if rec_meta else getattr(hit.candidate, "accession", hit.chromosome)
        chrom_ucsc = normalize_chromosome_to_ucsc(chrom_source, refseq_to_ucsc=refseq_to_ucsc)
        pam_seq = hit.pam_sequence.upper()

        out.append(
            NormalizedPrediction(
                guide_id=guide_id,
                chromosome_ucsc=chrom_ucsc,
                full_window_start_1based=win_start,
                full_window_end_1based=win_end,
                strand=hit.strand.sign,
                target_sequence=hit.target_sequence.upper(),
                pam_sequence=pam_seq,
                pam_category=classify_pam(pam_seq),
                mismatch_count=hit.mismatch_count,
                seed_mismatches=hit.seed_mismatches,
                score=float(hit.score),
                raw_score=float(hit.raw_score),
                rank=idx,
            )
        )
    return tuple(out)


def _partition_experimental_records(
    dataset: ChangeSeqDataset,
    profile: EvaluationProfile,
    guide_ids: Optional[Iterable[str]] = None,
) -> Tuple[
    List[NormalizedChangeSeqRecord],
    List[NormalizedChangeSeqRecord],
    Counter,
]:
    """Partitions dataset records into recoverable, out-of-profile, and structural exclusions."""
    guide_filter = set(guide_ids) if guide_ids is not None else None
    recoverable: List[NormalizedChangeSeqRecord] = []
    out_of_profile: List[NormalizedChangeSeqRecord] = []
    excluded_counts: Counter = Counter()

    for rec in dataset.normalized_records:
        if rec.classification != RecordClassification.VALID_GAPLESS:
            excluded_counts[rec.classification] += 1
            continue
        if guide_filter is not None and rec.guide_id not in guide_filter:
            out_of_profile.append(rec)
            continue
        if profile.matches_experimental_record(rec):
            recoverable.append(rec)
        else:
            out_of_profile.append(rec)

    return recoverable, out_of_profile, excluded_counts


def compare_predictions(
    dataset: ChangeSeqDataset,
    predictions_by_guide: Mapping[str, Sequence[NormalizedPrediction]],
    profile: EvaluationProfile,
    guide_ids: Optional[Iterable[str]] = None,
) -> ComparisonResult:
    """Matches normalized GeneWeaver predictions against CHANGE-seq recoverable records.

    Matching uses `(guide_id, chromosome_ucsc, full_start_1based, full_end_1based, strand)`
    and verifies `target_sequence` equality. Records outside `profile`, outside `guide_ids`
    (when provided), or structurally invalid (bulges, corrupted `#NAME?`, boundary overlaps,
    out-of-region) are tracked separately and never counted in the missed-site denominator.
    """
    recoverable, out_of_profile, excluded_counts = _partition_experimental_records(
        dataset=dataset,
        profile=profile,
        guide_ids=guide_ids,
    )

    # Index predictions by 5-tuple coordinate key (keep highest-ranked if duplicates exist)
    pred_index: Dict[Tuple[str, str, int, int, str], NormalizedPrediction] = {}
    stored_preds: Dict[str, Tuple[NormalizedPrediction, ...]] = {}
    for guide_id, preds in predictions_by_guide.items():
        ordered = tuple(sorted(preds, key=lambda p: (p.rank, -p.score)))
        stored_preds[guide_id] = ordered
        for pred in ordered:
            pred_index.setdefault(pred.coordinate_key, pred)

    matched: List[MatchedSitePair] = []
    missed: List[NormalizedChangeSeqRecord] = []
    discrepancies: List[SequenceDiscrepancy] = []

    for exp_rec in recoverable:
        pred = pred_index.get(exp_rec.site_key.coordinate_key)
        if pred is None:
            missed.append(exp_rec)
        elif pred.target_sequence == exp_rec.target_sequence:
            matched.append(MatchedSitePair(experimental=exp_rec, prediction=pred))
        else:
            discrepancies.append(SequenceDiscrepancy(experimental=exp_rec, prediction=pred))
            missed.append(exp_rec)

    return ComparisonResult(
        profile=profile,
        total_experimental_records=dataset.total_records,
        recoverable_records=tuple(recoverable),
        excluded_out_of_profile_records=tuple(out_of_profile),
        excluded_structural_counts=dict(excluded_counts),
        matched_pairs=tuple(matched),
        missed_records=tuple(missed),
        sequence_discrepancies=tuple(discrepancies),
        predictions_by_guide=stored_preds,
    )


def compare_predictions_from_store(
    dataset: ChangeSeqDataset,
    pred_store: Any,
    profile_key: str,
    profile: EvaluationProfile,
    guide_ids: Optional[Iterable[str]] = None,
    retain_predictions_in_memory: bool = False,
) -> ComparisonResult:
    """Out-of-core comparison against a DiskBackedPredictionStore.

    Queries SQLite per recoverable experimental coordinate key instead of
    retaining all predictions across all guides in RAM.
    """
    recoverable, out_of_profile, excluded_counts = _partition_experimental_records(
        dataset=dataset,
        profile=profile,
        guide_ids=guide_ids,
    )

    matched: List[MatchedSitePair] = []
    missed: List[NormalizedChangeSeqRecord] = []
    discrepancies: List[SequenceDiscrepancy] = []

    for exp_rec in recoverable:
        gid, chrom, start_1b, end_1b, strand = exp_rec.site_key.coordinate_key
        pred = pred_store.get_best_match(
            profile_key=profile_key,
            guide_id=gid,
            chromosome_ucsc=chrom,
            start_1based=start_1b,
            end_1based=end_1b,
            strand=strand,
        )
        if pred is None:
            missed.append(exp_rec)
        elif pred.target_sequence == exp_rec.target_sequence:
            matched.append(MatchedSitePair(experimental=exp_rec, prediction=pred))
        else:
            discrepancies.append(SequenceDiscrepancy(experimental=exp_rec, prediction=pred))
            missed.append(exp_rec)

    stored_preds: Dict[str, Tuple[NormalizedPrediction, ...]] = {}
    if retain_predictions_in_memory:
        for gid in pred_store.guide_ids(profile_key):
            stored_preds[gid] = tuple(pred_store.iter_guide_predictions(profile_key, gid))

    return ComparisonResult(
        profile=profile,
        total_experimental_records=dataset.total_records,
        recoverable_records=tuple(recoverable),
        excluded_out_of_profile_records=tuple(out_of_profile),
        excluded_structural_counts=dict(excluded_counts),
        matched_pairs=tuple(matched),
        missed_records=tuple(missed),
        sequence_discrepancies=tuple(discrepancies),
        predictions_by_guide=stored_preds,
    )


def run_pipeline_evaluation(
    dataset: ChangeSeqDataset,
    reference_fasta: Union[Path, str],
    profile: EvaluationProfile,
    guide_ids: Optional[Iterable[str]] = None,
    chunk_size: int = 10_000_000,
    halo_size: int = 22,
    batch_size: int = 100_000,
    allow_top_k: bool = False,
    refseq_to_ucsc: Mapping[str, str] = REFSEQ_TO_UCSC,
) -> ComparisonResult:
    """Executes the unmodified GeneWeaver CPUPipeline per guide and compares against CHANGE-seq."""
    if profile.top_k is not None and not allow_top_k:
        raise ValueError(
            "top_k must be disabled (None) during complete recovery evaluation unless allow_top_k=True"
        )

    # Extract lightweight metadata once so coordinates match RefSeq headers cleanly
    fasta_meta_map: Dict[str, FastaRecordMetadata] = {}
    reader = FastaReader(reference_fasta, allow_ambiguity=True)
    for meta, segments in reader.stream_record_streams(segment_size=65_536):
        for _ in segments:
            pass
        fasta_meta_map[meta.identifier] = meta

    # Map guide_id -> 20-nt spacer ONLY (never pass 23-nt 'NGG' guide to TwoBitEncoder)
    guide_map = dataset.unique_guides_in_valid_gapless()
    if guide_ids is not None:
        wanted = set(guide_ids)
        guide_map = {gid: sp for gid, sp in guide_map.items() if gid in wanted}

    pipeline = CPUPipeline()
    preds_by_guide: Dict[str, Tuple[NormalizedPrediction, ...]] = {}

    for gid, spacer_20 in sorted(guide_map.items()):
        cfg = PipelineConfig(
            fasta_path=reference_fasta,
            guide_sequence=spacer_20,
            max_mismatches=profile.max_mismatches,
            max_seed_mismatches=profile.seed_max_mismatches,
            canonical_pam_only=profile.canonical_pam_only,
            filter_incompatible_pam=profile.filter_incompatible_pam,
            chunk_size=chunk_size,
            halo_size=halo_size,
            batch_size=batch_size,
            top_k=profile.top_k,
            allow_ambiguity=True,
        )
        res = pipeline.run(cfg)
        preds_by_guide[gid] = normalize_predictions(
            guide_id=gid,
            predictions=res,
            fasta_records=fasta_meta_map,
            reference_region=dataset.reference_region,
            refseq_to_ucsc=refseq_to_ucsc,
        )

    return compare_predictions(
        dataset=dataset,
        predictions_by_guide=preds_by_guide,
        profile=profile,
        guide_ids=guide_ids,
    )
