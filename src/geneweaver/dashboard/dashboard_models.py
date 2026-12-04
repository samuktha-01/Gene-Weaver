"""Data models, validation, and honest stage-mapping helpers for the GeneWeaver dashboard."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
import re
from typing import Dict, Iterable, List, Optional, Sequence, Tuple
from uuid import uuid4

from geneweaver.genomic_parser.exceptions import (
    EmptyFastaFileError,
    InvalidFileFormatError,
    InvalidSequenceError,
)
from geneweaver.genomic_parser.validator import SequenceValidator
from geneweaver.pipeline.cpu_pipeline import PipelineConfig, PipelineResult
from geneweaver.result_manager.exporter import ResultExporter
from geneweaver.scoring.mismatch_scorer import ScoredCandidateHit

try:
    import psutil  # type: ignore[import-untyped]
except ImportError:  # pragma: no cover
    psutil = None


ALLOWED_NUCLEASES: Tuple[str, ...] = ("SpCas9", "Cas9")
ALLOWED_SCORING_MODELS: Tuple[str, ...] = ("hsu_zhang", "experimental_positional")
ALLOWED_GUIDE_BASES = frozenset("ACGTU")
PROJECT_ROOT: Path = Path(__file__).resolve().parents[3]


def _clean_path_text(raw_path: str) -> str:
    cleaned = raw_path.strip()
    if len(cleaned) >= 2 and (
        (cleaned[0] == '"' and cleaned[-1] == '"')
        or (cleaned[0] == "'" and cleaned[-1] == "'")
    ):
        cleaned = cleaned[1:-1].strip()
    return cleaned


def resolve_fasta_input_path(raw_path: str, project_root: Optional[Path] = None) -> Path:
    """Resolve user-entered FASTA path, supporting Windows separators, quotes, and project-root relative paths."""
    cleaned = _clean_path_text(raw_path)
    normalized = Path(cleaned.replace("\\", "/"))
    if normalized.is_absolute() or normalized.exists():
        return normalized.resolve()

    root = project_root if project_root is not None else PROJECT_ROOT
    candidate = root / normalized
    if candidate.exists():
        return candidate.resolve()

    return normalized.resolve()


def resolve_output_dir_path(raw_path: str, project_root: Optional[Path] = None) -> Path:
    """Resolve export directory path cleanly against CWD or GeneWeaver project root."""
    cleaned = _clean_path_text(raw_path)
    normalized = Path(cleaned.replace("\\", "/"))
    if normalized.is_absolute():
        return normalized.resolve()

    root = project_root if project_root is not None else PROJECT_ROOT
    root_candidate = root / normalized
    if root_candidate.exists():
        return root_candidate.resolve()

    return (Path.cwd() / normalized).resolve()


def build_run_export_stem(fasta_path: Path, guide_sequence: str) -> str:
    """Create a collision-free run-specific stem including FASTA name, guide prefix, and timestamp."""
    fasta_name = fasta_path.name
    for suffix in (".fasta.gz", ".fna.gz", ".fa.gz", ".fasta", ".fna", ".fa"):
        if fasta_name.lower().endswith(suffix):
            fasta_name = fasta_name[: -len(suffix)]
            break
    safe_fasta = re.sub(r"[^A-Za-z0-9._-]+", "_", fasta_name).strip("_") or "genome"
    safe_guide = re.sub(r"[^ACGTU]+", "", guide_sequence.strip().upper())[:10] or "guide"
    stamp = datetime.now(timezone.utc).astimezone().strftime("%Y%m%d_%H%M%S")
    token = uuid4().hex[:6]
    return f"geneweaver_{safe_fasta[:24]}_{safe_guide}_{stamp}_{token}"


class PipelineStatus(str, Enum):
    """Overall execution status displayed in the dashboard header and controls."""

    IDLE = "IDLE"
    VALIDATING = "VALIDATING"
    RUNNING = "RUNNING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"


class StageStatus(str, Enum):
    """Execution status of an individual pipeline stage."""

    IDLE = "IDLE"
    RUNNING = "RUNNING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"


PIPELINE_STAGES: Tuple[Tuple[str, str], ...] = (
    ("fasta_input", "FASTA Input Validation"),
    ("streaming_reader", "FASTA Streaming Reader"),
    ("sequence_chunker", "Sequence Chunker"),
    ("cpu_aligner", "CPU Aligner"),
    ("pam_validator", "PAM Validator"),
    ("mismatch_analyzer", "Mismatch Analyzer"),
    ("scoring_engine", "Hsu-Zhang Scoring"),
    ("candidate_ranker_export", "Candidate Ranker & Export"),
)


@dataclass(frozen=True)
class StageState:
    """Snapshot of a single monitored pipeline stage."""

    stage_id: str
    label: str
    status: StageStatus = StageStatus.IDLE
    detail: str = "Waiting"


def create_initial_stages() -> List[StageState]:
    """Return initial IDLE stage snapshots in pipeline architectural order."""
    return [StageState(stage_id=sid, label=label) for sid, label in PIPELINE_STAGES]


@dataclass
class DashboardInputConfig:
    """Validated user configuration captured from the dashboard input panel."""

    fasta_path: str
    guide_sequence: str
    nuclease: str = "SpCas9"
    max_mismatches: int = 4
    max_seed_mismatches: Optional[int] = 2
    canonical_pam_only: bool = False
    search_reverse_strand: bool = True
    scoring_model: str = "hsu_zhang"
    output_dir: Optional[str] = "outputs"
    export_csv: bool = True
    export_json: bool = True
    export_manifest: bool = False
    top_k: Optional[int] = None

    def validate(self) -> List[str]:
        """Validate all inputs against GeneWeaver validator and PipelineConfig constraints."""
        errors: List[str] = []

        fasta_str = _clean_path_text(self.fasta_path)
        if not fasta_str:
            errors.append("FASTA file path is required.")
        else:
            try:
                resolved_fasta = resolve_fasta_input_path(fasta_str)
                SequenceValidator.validate_fasta_path(resolved_fasta)
            except (
                EmptyFastaFileError,
                InvalidFileFormatError,
                OSError,
                ValueError,
            ) as exc:
                errors.append(f"FASTA path error: {exc}")

        guide_clean = self.guide_sequence.strip().upper()
        if not guide_clean:
            errors.append("sgRNA guide sequence is required.")
        elif len(guide_clean) not in (20, 23):
            errors.append(
                f"sgRNA guide sequence must be 20 nt (protospacer) or 23 nt (protospacer+PAM), got {len(guide_clean)} nt."
            )
        else:
            invalid_chars = sorted(set(guide_clean) - ALLOWED_GUIDE_BASES)
            if invalid_chars:
                errors.append(
                    f"sgRNA guide contains unsupported bases {invalid_chars}; expected canonical A/C/G/T/U."
                )
            else:
                try:
                    SequenceValidator.validate_guide(guide_clean, expected_len=len(guide_clean))
                except InvalidSequenceError as exc:
                    errors.append(f"Guide sequence error: {exc}")

        if self.nuclease.strip().lower() not in {n.lower() for n in ALLOWED_NUCLEASES}:
            errors.append(
                f"Unsupported nuclease '{self.nuclease}'. Choose one of {ALLOWED_NUCLEASES}."
            )

        if not (0 <= self.max_mismatches <= 20):
            errors.append(f"max_mismatches must be between 0 and 20, got {self.max_mismatches}.")

        if self.max_seed_mismatches is not None:
            if not (0 <= self.max_seed_mismatches <= self.max_mismatches):
                errors.append(
                    "max_seed_mismatches must be between 0 and max_mismatches "
                    f"({self.max_mismatches}), got {self.max_seed_mismatches}."
                )

        if self.scoring_model not in ALLOWED_SCORING_MODELS:
            errors.append(
                f"Unsupported scoring_model '{self.scoring_model}'. "
                f"Choose one of {ALLOWED_SCORING_MODELS}."
            )

        if self.top_k is not None and self.top_k <= 0:
            errors.append(f"top_k must be a positive integer, got {self.top_k}.")

        if self.export_csv or self.export_json or self.export_manifest:
            out_clean = _clean_path_text(self.output_dir or "")
            if not out_clean:
                errors.append(
                    "Output directory is required when CSV, JSON, or Manifest export is enabled."
                )
            else:
                resolved_out = resolve_output_dir_path(out_clean)
                if resolved_out.exists() and not resolved_out.is_dir():
                    errors.append(
                        f"Output directory path points to an existing file: {resolved_out}"
                    )

        return errors

    def to_pipeline_config(self) -> PipelineConfig:
        """Convert validated dashboard input into a CPUPipeline PipelineConfig."""
        errors = self.validate()
        if errors:
            raise ValueError("; ".join(errors))

        resolved_fasta = resolve_fasta_input_path(self.fasta_path)
        clean_guide = self.guide_sequence.strip().upper()

        out_csv: Optional[Path] = None
        out_json: Optional[Path] = None
        out_manifest: Optional[Path] = None

        out_clean = _clean_path_text(self.output_dir or "")
        if out_clean and (self.export_csv or self.export_json or self.export_manifest):
            out_base = resolve_output_dir_path(out_clean)
            run_stem = build_run_export_stem(resolved_fasta, clean_guide)
            if self.export_csv:
                out_csv = out_base / f"{run_stem}.csv"
            if self.export_json:
                out_json = out_base / f"{run_stem}.json"
            if self.export_manifest:
                out_manifest = out_base / f"{run_stem}_manifest.json"

        return PipelineConfig(
            fasta_path=resolved_fasta,
            guide_sequence=clean_guide,
            nuclease=self.nuclease.strip(),
            max_mismatches=self.max_mismatches,
            max_seed_mismatches=self.max_seed_mismatches,
            canonical_pam_only=self.canonical_pam_only,
            search_reverse_strand=self.search_reverse_strand,
            scoring_model=self.scoring_model,
            top_k=self.top_k,
            output_csv=out_csv,
            output_json=out_json,
            output_manifest=out_manifest,
        )


@dataclass(frozen=True)
class DashboardMetricsSnapshot:
    """Real execution metrics displayed in the Live Execution Metrics panel."""

    total_records: Optional[int] = None
    total_chunks: Optional[int] = None
    total_base_pairs: Optional[int] = None
    total_windows_evaluated: Optional[int] = None
    raw_candidates_detected: Optional[int] = None
    pam_compatible_candidates: Optional[int] = None
    total_scored_candidates: Optional[int] = None
    retained_candidates: Optional[int] = None
    on_target_candidates: Optional[int] = None
    off_target_candidates: Optional[int] = None
    mismatch_distribution: Dict[int, int] = field(default_factory=dict)
    avg_seed_mismatches: Optional[float] = None
    elapsed_seconds: Optional[float] = None
    peak_memory_mb: Optional[float] = None
    progress_percent: float = 0.0

    @classmethod
    def from_pipeline_result(
        cls,
        result: PipelineResult,
        rss_fallback_mb: Optional[float] = None,
    ) -> "DashboardMetricsSnapshot":
        """Build a metrics snapshot strictly from a real PipelineResult."""
        stats = result.statistics
        hits = result.hits
        avg_seed: Optional[float]
        if hits:
            avg_seed = sum(hit.seed_mismatches for hit in hits) / len(hits)
        else:
            avg_seed = 0.0

        peak_mem = stats.peak_memory_mb if stats.peak_memory_mb > 0 else rss_fallback_mb

        return cls(
            total_records=stats.total_records,
            total_chunks=stats.total_chunks,
            total_base_pairs=stats.total_base_pairs,
            total_windows_evaluated=stats.total_windows_evaluated,
            raw_candidates_detected=stats.raw_candidates_detected,
            pam_compatible_candidates=stats.pam_compatible_candidates,
            total_scored_candidates=stats.total_scored_candidates,
            retained_candidates=stats.retained_candidates,
            on_target_candidates=stats.on_target_candidates,
            off_target_candidates=stats.off_target_candidates,
            mismatch_distribution=dict(stats.mismatch_distribution),
            avg_seed_mismatches=avg_seed,
            elapsed_seconds=stats.elapsed_seconds,
            peak_memory_mb=peak_mem,
            progress_percent=100.0,
        )


@dataclass(frozen=True)
class CandidateRow:
    """Display model for one row in the Candidate Results Table."""

    rank: int
    chromosome: str
    start: int
    end: int
    strand: str
    target_sequence: str
    pam_sequence: str
    mismatches: int
    seed_mismatches: int
    score: float
    site_type: str
    is_valid_pam: bool

    @classmethod
    def from_scored_hit(cls, hit: ScoredCandidateHit, rank: int) -> "CandidateRow":
        """Create a CandidateRow using ResultExporter's exact 1-based genomic coordinates."""
        coords = ResultExporter.calculate_genomic_coordinates(hit)
        strand_str = getattr(hit.strand, "sign", str(hit.strand.value))
        return cls(
            rank=rank,
            chromosome=hit.chromosome,
            start=coords["genomic_start"],
            end=coords["genomic_end"],
            strand=strand_str,
            target_sequence=hit.target_sequence,
            pam_sequence=hit.pam_sequence,
            mismatches=hit.mismatch_count,
            seed_mismatches=hit.seed_mismatches,
            score=hit.score,
            site_type=hit.site_type,
            is_valid_pam=hit.is_valid_pam,
        )


@dataclass(frozen=True)
class LogEntry:
    """Timestamped execution log line."""

    timestamp: str
    level: str
    message: str

    @classmethod
    def create(cls, message: str, level: str = "INFO") -> "LogEntry":
        now = datetime.now(timezone.utc).astimezone().strftime("%H:%M:%S")
        return cls(timestamp=now, level=level, message=message)


def get_current_rss_mb() -> Optional[float]:
    """Return current process RSS memory in MB via psutil, or None if unavailable."""
    if psutil is None:
        return None
    try:
        rss_bytes = psutil.Process().memory_info().rss
        return rss_bytes / (1024 * 1024)
    except Exception:
        return None


def format_optional_int(value: Optional[int]) -> str:
    """Format an optional integer cleanly or return 'N/A'."""
    return f"{value:,}" if value is not None else "N/A"


def format_optional_float(value: Optional[float], decimals: int = 2, suffix: str = "") -> str:
    """Format an optional float cleanly or return 'N/A'."""
    if value is None:
        return "N/A"
    return f"{value:.{decimals}f}{suffix}"


def build_candidate_rows(hits: Sequence[ScoredCandidateHit]) -> List[CandidateRow]:
    """Convert ranked ScoredCandidateHit objects into CandidateRow display objects."""
    return [CandidateRow.from_scored_hit(hit, rank=idx) for idx, hit in enumerate(hits, start=1)]


def map_progress_to_stages(
    message: str,
    percent: float,
    overall_status: PipelineStatus = PipelineStatus.RUNNING,
) -> List[StageState]:
    """Map actual CPUPipeline progress callbacks to honest stage statuses.

    Note: CPUPipeline processes chunks through Chunker -> Aligner -> PAM ->
    MismatchAnalyzer -> Scoring within a single per-record loop without
    per-stage progress percentages. Rather than fabricating intermediate
    stage percentages, all chunk-loop stages are marked RUNNING while a record
    is streaming and COMPLETED once ranking begins.
    """
    msg_lower = message.lower()
    stages = create_initial_stages()

    if overall_status == PipelineStatus.IDLE:
        return stages

    def _set_statuses(
        completed_ids: Iterable[str] = (),
        running_ids: Iterable[str] = (),
        running_detail: str = "Active",
        completed_detail: str = "Done",
    ) -> List[StageState]:
        completed_set = set(completed_ids)
        running_set = set(running_ids)
        mapped: List[StageState] = []
        for st in stages:
            if st.stage_id in completed_set:
                mapped.append(
                    StageState(
                        stage_id=st.stage_id,
                        label=st.label,
                        status=StageStatus.COMPLETED,
                        detail=completed_detail,
                    )
                )
            elif st.stage_id in running_set:
                mapped.append(
                    StageState(
                        stage_id=st.stage_id,
                        label=st.label,
                        status=StageStatus.RUNNING,
                        detail=running_detail,
                    )
                )
            else:
                mapped.append(st)
        return mapped

    chunk_loop_ids = (
        "streaming_reader",
        "sequence_chunker",
        "cpu_aligner",
        "pam_validator",
        "mismatch_analyzer",
        "scoring_engine",
    )
    all_before_rank_ids = ("fasta_input",) + chunk_loop_ids

    if "complete" in msg_lower or percent >= 100.0:
        mapped = _set_statuses(completed_ids=[sid for sid, _ in PIPELINE_STAGES])
    elif "exporting" in msg_lower or 90.0 <= percent < 100.0:
        mapped = _set_statuses(
            completed_ids=all_before_rank_ids,
            running_ids=("candidate_ranker_export",),
            running_detail="Exporting outputs",
        )
    elif "ranking" in msg_lower or 85.0 <= percent < 90.0:
        mapped = _set_statuses(
            completed_ids=all_before_rank_ids,
            running_ids=("candidate_ranker_export",),
            running_detail="Ranking candidates",
        )
    elif "processing record" in msg_lower or 10.0 <= percent < 85.0:
        mapped = _set_statuses(
            completed_ids=("fasta_input",),
            running_ids=chunk_loop_ids,
            running_detail="Active in chunk stream",
        )
    elif "streaming genomic records" in msg_lower or 5.0 <= percent < 10.0:
        mapped = _set_statuses(
            completed_ids=("fasta_input",),
            running_ids=("streaming_reader",),
            running_detail="Opening FASTA stream",
        )
    else:
        mapped = _set_statuses(
            running_ids=("fasta_input",),
            running_detail="Validating inputs",
        )

    if overall_status in (PipelineStatus.FAILED, PipelineStatus.CANCELLED):
        terminal = (
            StageStatus.FAILED
            if overall_status == PipelineStatus.FAILED
            else StageStatus.CANCELLED
        )
        terminal_label = "Failed" if terminal == StageStatus.FAILED else "Cancelled"
        replaced_any = False
        finalized: List[StageState] = []
        for st in mapped:
            if st.status == StageStatus.RUNNING:
                finalized.append(
                    StageState(
                        stage_id=st.stage_id,
                        label=st.label,
                        status=terminal,
                        detail=terminal_label,
                    )
                )
                replaced_any = True
            else:
                finalized.append(st)
        if not replaced_any and finalized:
            for idx, st in enumerate(finalized):
                if st.status == StageStatus.IDLE:
                    finalized[idx] = StageState(
                        stage_id=st.stage_id,
                        label=st.label,
                        status=terminal,
                        detail=terminal_label,
                    )
                    break
        return finalized

    return mapped
