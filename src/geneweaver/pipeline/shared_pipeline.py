"""Shared-chunk multi-guide execution pipeline for GeneWeaver.

Streams each FASTA reference record once, partitions chunks once, encodes each
chunk (forward and optional reverse-complement) once, and evaluates multiple guide
configurations simultaneously with strict per-guide result isolation, cooperative
cancellation, bounded memory, and detailed stage telemetry.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import gc
import logging
from pathlib import Path
import time
import tracemalloc
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

from geneweaver.alignment.models import GuideTarget
from geneweaver.alignment.multi_guide_aligner import GuideScanSpec, MultiGuideChunkAligner
from geneweaver.genomic_parser.exceptions import InvalidSequenceError
from geneweaver.genomic_parser.fasta_reader import FastaReader
from geneweaver.genomic_parser.records import FastaRecordMetadata
from geneweaver.genomic_parser.validator import SequenceValidator
from geneweaver.pipeline.cpu_pipeline import (
    CPUPipeline,
    PipelineConfig,
    PipelineResult,
    PipelineStatistics,
)
from geneweaver.result_manager.candidate_store import DiskBackedCandidateStore
from geneweaver.result_manager.exporter import ResultExporter
from geneweaver.result_manager.manifest import RunManifest
from geneweaver.scoring.candidate_ranker import CandidateRanker, RankingConfig
from geneweaver.scoring.mismatch_analyzer import MismatchAnalyzer
from geneweaver.scoring.mismatch_scorer import (
    BaseMismatchScorer,
    MismatchScoringConfig,
    ScoredCandidateHit,
)
from geneweaver.scoring.pam_evaluator import NucleaseConfig, PAMValidator
from geneweaver.sequence_processor.chunker import GenomicChunker

try:
    import psutil
except ImportError:  # pragma: no cover
    psutil = None  # type: ignore[assignment]

logger = logging.getLogger("geneweaver.pipeline.shared")


class SharedScanCancelledError(InterruptedError):
    """Raised when cooperative cancellation interrupts a shared multi-guide scan."""


@dataclass
class SharedPipelineTelemetry:
    """Granular performance and resource telemetry for shared multi-guide execution."""

    fasta_read_count: int = 0
    guides_requested: int = 0
    guides_succeeded: int = 0
    guides_failed: int = 0
    total_records: int = 0
    total_chunks: int = 0
    total_base_pairs: int = 0
    fasta_io_chunk_seconds: float = 0.0
    encoding_seconds: float = 0.0
    alignment_seconds: float = 0.0
    scoring_ranking_seconds: float = 0.0
    export_seconds: float = 0.0
    total_elapsed_seconds: float = 0.0
    peak_memory_mb: float = 0.0
    peak_rss_mb: Optional[float] = None
    cancelled: bool = False
    errors_by_guide: Dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "fasta_read_count": self.fasta_read_count,
            "guides_requested": self.guides_requested,
            "guides_succeeded": self.guides_succeeded,
            "guides_failed": self.guides_failed,
            "total_records": self.total_records,
            "total_chunks": self.total_chunks,
            "total_base_pairs": self.total_base_pairs,
            "fasta_io_chunk_seconds": round(self.fasta_io_chunk_seconds, 4),
            "encoding_seconds": round(self.encoding_seconds, 4),
            "alignment_seconds": round(self.alignment_seconds, 4),
            "scoring_ranking_seconds": round(self.scoring_ranking_seconds, 4),
            "export_seconds": round(self.export_seconds, 4),
            "total_elapsed_seconds": round(self.total_elapsed_seconds, 4),
            "peak_memory_mb": round(self.peak_memory_mb, 2),
            "peak_rss_mb": round(self.peak_rss_mb, 2) if self.peak_rss_mb is not None else None,
            "cancelled": self.cancelled,
            "errors_by_guide": dict(self.errors_by_guide),
        }


@dataclass(frozen=True)
class SharedPipelineResult:
    """Combined outputs from evaluating multiple guides over shared reference chunks."""

    results_by_guide: Dict[str, PipelineResult]
    errors_by_guide: Dict[str, str]
    telemetry: SharedPipelineTelemetry
    fasta_records: Dict[str, FastaRecordMetadata]


@dataclass
class _PreparedGuideState:
    """Per-guide execution state kept isolated during a shared scan batch."""

    guide_id: str
    config: PipelineConfig
    guide_target: GuideTarget
    nuclease_cfg: NucleaseConfig
    scan_spec: GuideScanSpec
    pam_validator: PAMValidator
    analyzer: MismatchAnalyzer
    scorer: BaseMismatchScorer
    scoring_cfg: MismatchScoringConfig
    ranking_cfg: RankingConfig
    stats: PipelineStatistics
    scored_hits: List[ScoredCandidateHit] = field(default_factory=list)


def _sample_rss_mb() -> Optional[float]:
    if psutil is None:
        return None
    try:
        return psutil.Process().memory_info().rss / (1024.0 * 1024.0)
    except Exception:
        return None


class SharedMultiGuidePipeline:
    """Executes multi-guide CRISPR evaluation sharing FASTA reading, chunking, and encoding."""

    def __init__(
        self,
        chunk_aligner: Optional[MultiGuideChunkAligner] = None,
        use_numba: Optional[bool] = None,
    ) -> None:
        self._chunk_aligner = chunk_aligner or MultiGuideChunkAligner(use_numba=use_numba)
        self._cpu_helper = CPUPipeline()

    def run(
        self,
        guide_configs: Union[Mapping[str, PipelineConfig], Sequence[Tuple[str, PipelineConfig]]],
        guide_batch_size: Optional[int] = None,
        fail_fast: bool = False,
        cancel_check: Optional[Callable[[], bool]] = None,
        progress_callback: Optional[Callable[[str, float], None]] = None,
        on_guide_complete: Optional[Callable[[str, PipelineResult], None]] = None,
        on_guide_error: Optional[Callable[[str, Exception], None]] = None,
        use_disk_storage: bool = False,
        candidate_store_dir: Optional[Union[Path, str]] = None,
        retain_results: bool = True,
    ) -> SharedPipelineResult:
        """Evaluates multiple guides against shared FASTA chunks.

        Args:
            guide_configs: Mapping or `(guide_id, PipelineConfig)` pairs to evaluate. All
                configs must point to the same `fasta_path` and share chunking geometry.
            guide_batch_size: Optional cap on guides evaluated per FASTA pass to strictly
                bound intermediate candidate memory as guide counts scale to thousands.
                Defaults to `None` (all guides evaluated in one FASTA pass).
            fail_fast: If True, re-raises on the first per-guide failure instead of isolating it.
            cancel_check: Optional predicate polled per record/chunk returning True to cancel.
            progress_callback: Optional `(message, percent)` status callback.
            on_guide_complete: Optional callback invoked as each guide finishes ranking.
            on_guide_error: Optional callback invoked when an isolated guide fails.

        Returns:
            SharedPipelineResult containing isolated `PipelineResult`s, errors, and telemetry.
        """
        items: List[Tuple[str, PipelineConfig]] = (
            list(guide_configs.items())
            if isinstance(guide_configs, Mapping)
            else list(guide_configs)
        )
        telemetry = SharedPipelineTelemetry(guides_requested=len(items))
        if not items:
            return SharedPipelineResult(
                results_by_guide={},
                errors_by_guide={},
                telemetry=telemetry,
                fasta_records={},
            )

        if guide_batch_size is not None and guide_batch_size <= 0:
            raise ValueError(f"guide_batch_size must be positive, got {guide_batch_size}")

        # Validate consistent FASTA and chunking geometry across the shared batch
        seen_ids = set()
        resolved_fasta: Optional[Path] = None
        chunk_size: Optional[int] = None
        halo_size: Optional[int] = None
        for gid, cfg in items:
            if gid in seen_ids:
                raise ValueError(f"Duplicate guide_id '{gid}' in SharedMultiGuidePipeline.run()")
            seen_ids.add(gid)
            fasta_p = SequenceValidator.validate_fasta_path(cfg.fasta_path)
            if resolved_fasta is None:
                resolved_fasta = fasta_p
                chunk_size = cfg.chunk_size
                halo_size = cfg.halo_size
            else:
                if fasta_p != resolved_fasta:
                    raise ValueError(
                        f"All guides in a shared scan must use the same FASTA path: "
                        f"'{resolved_fasta}' vs '{fasta_p}' (guide '{gid}')"
                    )
                if cfg.chunk_size != chunk_size or cfg.halo_size != halo_size:
                    raise ValueError(
                        f"All guides in a shared scan must share chunk_size/halo_size: "
                        f"expected ({chunk_size}, {halo_size}), got ({cfg.chunk_size}, {cfg.halo_size}) for '{gid}'"
                    )

        assert resolved_fasta is not None and chunk_size is not None and halo_size is not None

        tracemalloc_started_here = not tracemalloc.is_tracing()
        if tracemalloc_started_here:
            tracemalloc.start()

        t_wall_start = time.perf_counter()
        start_time_utc = datetime.now(timezone.utc).isoformat()
        telemetry.peak_rss_mb = _sample_rss_mb()

        results_by_guide: Dict[str, PipelineResult] = {}
        errors_by_guide: Dict[str, str] = {}
        last_record_meta: Dict[str, FastaRecordMetadata] = {}

        def _check_cancel(stage: str) -> None:
            if cancel_check is not None and cancel_check():
                telemetry.cancelled = True
                raise SharedScanCancelledError(f"Shared multi-guide scan cancelled ({stage})")

        def _report(msg: str, pct: float) -> None:
            logger.info(msg)
            if progress_callback is not None:
                progress_callback(msg, pct)

        effective_group_size = guide_batch_size or len(items)
        total_items = len(items)

        try:
            for group_start in range(0, total_items, effective_group_size):
                _check_cancel("before guide batch")
                group_items = items[group_start : group_start + effective_group_size]
                prepared_states: List[_PreparedGuideState] = []

                for gid, cfg in group_items:
                    try:
                        guide_target = self._cpu_helper._resolve_guide_target(cfg.guide_sequence)
                        nuclease_cfg = CPUPipeline._resolve_nuclease_config(cfg.nuclease)
                        scorer = CPUPipeline._resolve_scorer(cfg.scoring_model)
                        seed_max = (
                            cfg.max_seed_mismatches
                            if cfg.max_seed_mismatches is not None
                            else cfg.max_mismatches
                        )
                        scan_spec = GuideScanSpec(
                            guide_id=gid,
                            guide_target=guide_target,
                            max_mismatches=cfg.max_mismatches,
                            seed_max_mismatches=seed_max,
                            seed_length=10,
                            canonical_pam_only=cfg.canonical_pam_only,
                            search_reverse_strand=cfg.search_reverse_strand,
                            batch_size=min(cfg.batch_size, 32_768),
                            allow_ambiguity=cfg.allow_ambiguity,
                        )
                        state = _PreparedGuideState(
                            guide_id=gid,
                            config=cfg,
                            guide_target=guide_target,
                            nuclease_cfg=nuclease_cfg,
                            scan_spec=scan_spec,
                            pam_validator=PAMValidator(config=nuclease_cfg),
                            analyzer=MismatchAnalyzer(seed_start=11, seed_end=20, spacer_length=20),
                            scorer=scorer,
                            scoring_cfg=MismatchScoringConfig(
                                model_name=cfg.scoring_model,
                                apply_pam_multiplier=True,
                                penalize_incompatible_pam=True,
                                incompatible_pam_score=0.0,
                            ),
                            ranking_cfg=RankingConfig(
                                min_score=cfg.min_score,
                                max_mismatches=cfg.max_mismatches,
                                max_seed_mismatches=cfg.max_seed_mismatches,
                                require_valid_pam=cfg.filter_incompatible_pam,
                                canonical_pam_only=cfg.canonical_pam_only,
                                top_k=cfg.top_k,
                            ),
                            stats=PipelineStatistics(),
                        )
                        prepared_states.append(state)
                    except Exception as exc:
                        if fail_fast:
                            raise
                        err_msg = f"{type(exc).__name__}: {exc}"
                        errors_by_guide[gid] = err_msg
                        telemetry.guides_failed += 1
                        if on_guide_error is not None:
                            on_guide_error(gid, exc)

                if not prepared_states:
                    continue

                allow_ambig = any(s.config.allow_ambiguity for s in prepared_states)
                strict_states = [s for s in prepared_states if not s.config.allow_ambiguity]
                need_reverse = any(s.config.search_reverse_strand for s in prepared_states)

                reader = FastaReader(file_path=resolved_fasta, allow_ambiguity=allow_ambig)
                chunker = GenomicChunker(chunk_size=chunk_size, halo_size=halo_size)
                segment_size = min(65_536, chunk_size)
                record_metadata_map: Dict[str, FastaRecordMetadata] = {}
                telemetry.fasta_read_count += 1
                group_io_start = time.perf_counter()
                group_chunks = 0
                group_records = 0
                group_bp = 0

                _report(
                    f"Shared scanning {len(prepared_states)} guides across {resolved_fasta.name}...",
                    5.0,
                )

                group_store: Optional[DiskBackedCandidateStore] = (
                    DiskBackedCandidateStore(base_dir=candidate_store_dir)
                    if use_disk_storage
                    else None
                )
                try:
                    rec_iter = iter(reader.stream_record_streams(segment_size=segment_size))
                    while True:
                        _check_cancel("next record")
                        t_io0 = time.perf_counter()
                        try:
                            record_meta, segments = next(rec_iter)
                        except StopIteration:
                            telemetry.fasta_io_chunk_seconds += time.perf_counter() - t_io0
                            break
                        telemetry.fasta_io_chunk_seconds += time.perf_counter() - t_io0

                        group_records += 1
                        record_metadata_map[record_meta.identifier] = record_meta
                        for st in prepared_states:
                            st.stats.total_records += 1

                        chunk_iter = iter(
                            chunker.stream_from_segments(segments, chromosome=record_meta.identifier)
                        )
                        while True:
                            _check_cancel(f"record {record_meta.identifier}")
                            t_c0 = time.perf_counter()
                            try:
                                chunk = next(chunk_iter)
                            except StopIteration:
                                telemetry.fasta_io_chunk_seconds += time.perf_counter() - t_c0
                                break
                            except InvalidSequenceError as exc:
                                telemetry.fasta_io_chunk_seconds += time.perf_counter() - t_c0
                                if fail_fast:
                                    raise
                                targets = strict_states if strict_states else prepared_states
                                for st in targets:
                                    if st.guide_id in errors_by_guide:
                                        continue
                                    errors_by_guide[st.guide_id] = f"{type(exc).__name__}: {exc}"
                                    telemetry.guides_failed += 1
                                    if on_guide_error is not None:
                                        on_guide_error(st.guide_id, exc)
                                break
                            telemetry.fasta_io_chunk_seconds += time.perf_counter() - t_c0

                            group_chunks += 1
                            active_states = [s for s in prepared_states if s.guide_id not in errors_by_guide]
                            if not active_states:
                                continue

                            # Encode forward (+ optional reverse-complement) chunk ONCE
                            encoded_chunk = self._chunk_aligner.encode_chunk(
                                chunk=chunk,
                                allow_ambiguity=allow_ambig,
                                need_reverse_strand=need_reverse,
                            )
                            telemetry.encoding_seconds += encoded_chunk.encode_seconds

                            # Enforce strict allow_ambiguity=False isolation if mixed guides exist
                            if encoded_chunk.ambig_mask is not None and strict_states:
                                for st in strict_states:
                                    if st.guide_id in errors_by_guide:
                                        continue
                                    inv_exc = InvalidSequenceError(
                                        f"Ambiguous nucleotide symbol encountered in chunk '{chunk.chunk_id}' "
                                        f"with allow_ambiguity=False for guide '{st.guide_id}'."
                                    )
                                    if fail_fast:
                                        raise inv_exc
                                    errors_by_guide[st.guide_id] = f"{type(inv_exc).__name__}: {inv_exc}"
                                    telemetry.guides_failed += 1
                                    if on_guide_error is not None:
                                        on_guide_error(st.guide_id, inv_exc)
                                active_states = [s for s in prepared_states if s.guide_id not in errors_by_guide]
                                if not active_states:
                                    continue

                            # Evaluate all active guides in this batch simultaneously on encoded_chunk
                            t_a0 = time.perf_counter()
                            try:
                                align_results = self._chunk_aligner.align_encoded_chunk(
                                    encoded_chunk=encoded_chunk,
                                    specs=[s.scan_spec for s in active_states],
                                    cancel_check=cancel_check,
                                )
                            except InterruptedError as exc:
                                telemetry.cancelled = True
                                raise SharedScanCancelledError(str(exc)) from exc
                            telemetry.alignment_seconds += time.perf_counter() - t_a0

                            # Per-guide PAM validation, mismatch analysis, and Hsu-Zhang scoring
                            t_s0 = time.perf_counter()
                            for st in active_states:
                                res = align_results[st.guide_id]
                                st.stats.total_chunks += 1
                                st.stats.total_windows_evaluated += res.total_windows_evaluated
                                raw_hits = res.hits
                                st.stats.raw_candidates_detected += len(raw_hits)
                                for rh in raw_hits:
                                    st.stats.mismatch_distribution[rh.mismatch_count] = (
                                        st.stats.mismatch_distribution.get(rh.mismatch_count, 0) + 1
                                    )
                                if not raw_hits:
                                    continue

                                val_hits = st.pam_validator.validate_candidates(
                                    raw_hits,
                                    canonical_only=st.config.canonical_pam_only,
                                    filter_incompatible=st.config.filter_incompatible_pam,
                                )
                                for vh in val_hits:
                                    if vh.is_valid_pam:
                                        st.stats.pam_compatible_candidates += 1
                                    else:
                                        st.stats.pam_incompatible_candidates += 1
                                if not val_hits:
                                    continue

                                analyses = st.analyzer.analyze_batch(val_hits, guide=st.guide_target)
                                chunk_scored = st.scorer.score_candidates(
                                    list(zip(val_hits, analyses)),
                                    config=st.scoring_cfg,
                                )
                                st.stats.total_scored_candidates += len(chunk_scored)
                                if group_store is not None:
                                    to_store = (
                                        CPUPipeline._classify_candidates(
                                            chunk_scored,
                                            config=st.config,
                                            fasta_records=record_metadata_map,
                                        )
                                        if st.config.target_start is not None
                                        else chunk_scored
                                    )
                                    group_store.append_candidates(st.guide_id, to_store)
                                else:
                                    st.scored_hits.extend(chunk_scored)
                            telemetry.scoring_ranking_seconds += time.perf_counter() - t_s0

                            rss_now = _sample_rss_mb()
                            if rss_now is not None:
                                telemetry.peak_rss_mb = (
                                    rss_now
                                    if telemetry.peak_rss_mb is None
                                    else max(telemetry.peak_rss_mb, rss_now)
                                )

                        group_bp += record_meta.length
                        for st in prepared_states:
                            if st.guide_id not in errors_by_guide:
                                st.stats.total_base_pairs += record_meta.length

                    telemetry.total_records = max(telemetry.total_records, group_records)
                    telemetry.total_chunks += group_chunks
                    telemetry.total_base_pairs = max(telemetry.total_base_pairs, group_bp)
                    last_record_meta = record_metadata_map

                    # Rank and finalize each guide independently
                    ranker = CandidateRanker()
                    for st in prepared_states:
                        _check_cancel(f"ranking {st.guide_id}")
                        if st.guide_id in errors_by_guide:
                            continue
                        try:
                            t_r0 = time.perf_counter()
                            if group_store is not None:
                                if st.config.target_start is None:
                                    group_store.classify_inferred_on_target(st.guide_id)
                                ranking_result = group_store.rank_guide(
                                    st.guide_id,
                                    config=st.ranking_cfg,
                                )
                            else:
                                classified_hits = CPUPipeline._classify_candidates(
                                    st.scored_hits,
                                    config=st.config,
                                    fasta_records=record_metadata_map,
                                )
                                ranking_result = ranker.rank(classified_hits, config=st.ranking_cfg)
                                st.scored_hits.clear()
                            st.stats.retained_candidates = ranking_result.retained_count
                            st.stats.on_target_candidates = sum(
                                1 for h in ranking_result.hits if h.is_on_target
                            )
                            st.stats.off_target_candidates = sum(
                                1 for h in ranking_result.hits if not h.is_on_target
                            )
                            st.stats.elapsed_seconds = time.perf_counter() - group_io_start
                            if tracemalloc.is_tracing():
                                _, cur_peak_b = tracemalloc.get_traced_memory()
                                st.stats.peak_memory_mb = cur_peak_b / (1024.0 * 1024.0)
                            telemetry.scoring_ranking_seconds += time.perf_counter() - t_r0

                            t_e0 = time.perf_counter()
                            csv_path = None
                            if st.config.output_csv:
                                csv_path = ResultExporter.export_csv(
                                    results=ranking_result,
                                    output_path=st.config.output_csv,
                                    fasta_records=record_metadata_map,
                                )

                            json_path = None
                            if st.config.output_json:
                                run_metadata = {
                                    "pipeline": "GeneWeaver CPU Shared Multi-Guide Alignment Pipeline",
                                    "version": "0.1.0",
                                    "fasta_path": str(resolved_fasta),
                                    "guide_sequence": st.config.guide_sequence,
                                    "spacer_sequence": st.guide_target.spacer,
                                    "nuclease": st.nuclease_cfg.name,
                                    "scoring_model": st.config.scoring_model,
                                    "search_reverse_strand": st.config.search_reverse_strand,
                                    "target_chromosome": st.config.target_chromosome,
                                    "target_start": st.config.target_start,
                                    "target_strand": (
                                        str(st.config.target_strand)
                                        if st.config.target_strand
                                        else None
                                    ),
                                }
                                json_path = ResultExporter.export_json(
                                    results=ranking_result,
                                    output_path=st.config.output_json,
                                    metadata=run_metadata,
                                    statistics=st.stats.to_dict(),
                                    fasta_records=record_metadata_map,
                                )

                            end_time_utc = datetime.now(timezone.utc).isoformat()
                            manifest_obj = RunManifest.create(
                                config=st.config,
                                guide_target=st.guide_target,
                                nuclease_config=st.nuclease_cfg,
                                statistics=st.stats,
                                ranking_result=ranking_result,
                                start_time_utc=start_time_utc,
                                end_time_utc=end_time_utc,
                                duration_seconds=st.stats.elapsed_seconds,
                                status="SUCCESS",
                                csv_path=csv_path,
                                json_path=json_path,
                                manifest_path=st.config.output_manifest,
                            )
                            manifest_path = None
                            if st.config.output_manifest:
                                manifest_path = manifest_obj.export_json(st.config.output_manifest)
                            telemetry.export_seconds += time.perf_counter() - t_e0

                            p_res = PipelineResult(
                                ranking_result=ranking_result,
                                statistics=st.stats,
                                config=st.config,
                                csv_path=csv_path,
                                json_path=json_path,
                                manifest_path=manifest_path,
                                manifest=manifest_obj.to_dict(),
                                guide_target=st.guide_target,
                            )
                            if retain_results:
                                results_by_guide[st.guide_id] = p_res
                            telemetry.guides_succeeded += 1
                            if on_guide_complete is not None:
                                on_guide_complete(st.guide_id, p_res)
                        except Exception as exc:
                            if fail_fast:
                                raise
                            err_msg = f"{type(exc).__name__}: {exc}"
                            errors_by_guide[st.guide_id] = err_msg
                            telemetry.guides_failed += 1
                            if on_guide_error is not None:
                                on_guide_error(st.guide_id, exc)
                finally:
                    if group_store is not None:
                        group_store.close()

                if guide_batch_size is not None:
                    gc.collect()

            _report("Shared multi-guide pipeline execution complete.", 100.0)
        finally:
            telemetry.total_elapsed_seconds = time.perf_counter() - t_wall_start
            telemetry.errors_by_guide = dict(errors_by_guide)
            rss_end = _sample_rss_mb()
            if rss_end is not None:
                telemetry.peak_rss_mb = (
                    rss_end
                    if telemetry.peak_rss_mb is None
                    else max(telemetry.peak_rss_mb, rss_end)
                )
            if tracemalloc.is_tracing():
                _, peak_bytes = tracemalloc.get_traced_memory()
                telemetry.peak_memory_mb = peak_bytes / (1024.0 * 1024.0)
                if tracemalloc_started_here:
                    tracemalloc.stop()

        return SharedPipelineResult(
            results_by_guide=results_by_guide,
            errors_by_guide=errors_by_guide,
            telemetry=telemetry,
            fasta_records=last_record_meta,
        )


__all__ = [
    "SharedScanCancelledError",
    "SharedPipelineTelemetry",
    "SharedPipelineResult",
    "SharedMultiGuidePipeline",
]
