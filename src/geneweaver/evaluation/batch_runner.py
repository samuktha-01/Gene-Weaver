"""Reproducible batch evaluation runner for CHANGE-seq Table 3 guides."""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from datetime import datetime, timezone
import gc
import json
from pathlib import Path
import time
import tracemalloc
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union
import weakref

from geneweaver.evaluation.changeseq_loader import (
    DEFAULT_TABLE3_SHEET,
    REFSEQ_TO_UCSC,
    UCSC_TO_REFSEQ,
    load_changeseq_table3,
)
from geneweaver.evaluation.dataset_models import (
    PAMCategory,
    RELAXED_PROFILE,
    STRICT_PROFILE,
    ChangeSeqDataset,
    EvaluationProfile,
    RecordClassification,
)
from geneweaver.evaluation.dataset_validator import (
    DatasetValidationReport,
    validate_changeseq_dataset,
)
from geneweaver.evaluation.evaluation_metrics import (
    EvaluationReport,
    compute_evaluation_metrics,
)
from geneweaver.evaluation.prediction_comparator import (
    ComparisonResult,
    NormalizedPrediction,
    compare_predictions,
    compare_predictions_from_store,
    normalize_predictions,
)
from geneweaver.evaluation.prediction_store import DiskBackedPredictionStore
from geneweaver.genomic_parser.fasta_reader import FastaReader
from geneweaver.genomic_parser.records import FastaRecordMetadata
from geneweaver.pipeline.cpu_pipeline import CPUPipeline, PipelineConfig
from geneweaver.pipeline.shared_pipeline import (
    SharedMultiGuidePipeline,
    SharedPipelineTelemetry,
)
from geneweaver.scoring.candidate_ranker import CandidateRanker, RankingConfig

try:
    import psutil  # type: ignore[import-untyped]
except ImportError:  # pragma: no cover
    psutil = None


DEFAULT_XLSX_PATH = Path("data/raw/CHANGEseq/original/Supplementary_Tables_2_8.xlsx")
DEFAULT_FASTA_PATH = Path("data/raw/GRCh38/chr1_region.fasta.fa")
DEFAULT_OUTPUT_DIR = Path("outputs/evaluations")


def _sample_rss_mb() -> Optional[float]:
    if psutil is None:
        return None
    try:
        return psutil.Process().memory_info().rss / (1024.0 * 1024.0)
    except Exception:
        return None


def _profile_is_subset(
    sub_profile: EvaluationProfile,
    sup_profile: EvaluationProfile,
) -> bool:
    """Return True if all candidates passing sub_profile also pass sup_profile with identical scores."""
    if sub_profile.max_mismatches > sup_profile.max_mismatches:
        return False
    if sub_profile.seed_max_mismatches > sup_profile.seed_max_mismatches:
        return False
    if sup_profile.canonical_pam_only and not sub_profile.canonical_pam_only:
        return False
    if sup_profile.filter_incompatible_pam and not sub_profile.filter_incompatible_pam:
        return False
    if sup_profile.top_k is not None:
        return False
    return True


def _filter_hits_for_profile(
    hits: Sequence[Any],
    profile: EvaluationProfile,
) -> Tuple[Any, ...]:
    """Re-apply CandidateRanker deterministically for a stricter profile subset."""
    ranking_cfg = RankingConfig(
        min_score=None,
        max_mismatches=profile.max_mismatches,
        max_seed_mismatches=profile.seed_max_mismatches,
        require_valid_pam=profile.filter_incompatible_pam,
        canonical_pam_only=profile.canonical_pam_only,
        top_k=profile.top_k,
    )
    return CandidateRanker().rank(hits, config=ranking_cfg).hits


def _is_truncated_json_line(raw_line: str, exc: json.JSONDecodeError) -> bool:
    """Return True only when a JSONDecodeError reflects an incomplete trailing JSON object."""
    stripped = raw_line.rstrip()
    if not stripped.startswith("{") or stripped.endswith("}"):
        return False
    return exc.pos >= len(stripped) - 1 or "Unterminated string" in exc.msg


class CheckpointCorruptionError(ValueError):
    """Raised when a mid-file checkpoint JSONL entry is malformed or invalid."""


@dataclass(frozen=True)
class GuideExecutionRecord:
    """Per-guide execution status and summary counts during batch evaluation."""

    guide_id: str
    normalized_guide_id: str
    spacer_sequence: str
    status: str
    elapsed_seconds: float
    predictions_strict_count: int = 0
    predictions_relaxed_count: int = 0
    scored_candidates_count: int = 0
    error_message: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "guide_id": self.guide_id,
            "normalized_guide_id": self.normalized_guide_id,
            "spacer_sequence": self.spacer_sequence,
            "status": self.status,
            "elapsed_seconds": round(self.elapsed_seconds, 4),
            "predictions_strict_count": self.predictions_strict_count,
            "predictions_relaxed_count": self.predictions_relaxed_count,
            "scored_candidates_count": self.scored_candidates_count,
            "error_message": self.error_message,
        }


@dataclass(frozen=True)
class BatchEvaluationResult:
    """Complete reproducible result bundle from a multi-guide CHANGE-seq evaluation run."""

    dataset_path: str
    reference_fasta_path: str
    reference_region_label: Optional[str]
    validation_report: DatasetValidationReport
    guides_discovered: int
    guides_succeeded: int
    guides_failed: int
    guide_records: Tuple[GuideExecutionRecord, ...]
    strict_comparison: ComparisonResult
    relaxed_comparison: ComparisonResult
    strict_report: EvaluationReport
    relaxed_report: EvaluationReport
    total_elapsed_seconds: float
    peak_rss_mb: Optional[float]
    peak_python_tracemalloc_mb: Optional[float]
    limitations: Tuple[str, ...]
    memory_telemetry_note: str = ""
    shared_scan_telemetry: Optional[Dict[str, Any]] = None
    report_json_path: Optional[Path] = None
    report_csv_path: Optional[Path] = None
    report_md_path: Optional[Path] = None

    def to_dict(self) -> Dict[str, Any]:
        """Serialize complete batch evaluation metrics, exclusions, and per-guide status."""
        strict_guides = self.strict_report.by_guide
        relaxed_guides = self.relaxed_report.by_guide
        per_guide_rows: List[Dict[str, Any]] = []
        for grecord in self.guide_records:
            s_metric = strict_guides.get(grecord.guide_id)
            r_metric = relaxed_guides.get(grecord.guide_id)
            per_guide_rows.append(
                {
                    **grecord.to_dict(),
                    "strict": s_metric.to_dict() if s_metric else None,
                    "relaxed": r_metric.to_dict() if r_metric else None,
                }
            )

        return {
            "metadata": {
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "dataset_path": self.dataset_path,
                "reference_fasta_path": self.reference_fasta_path,
                "reference_region": self.reference_region_label,
                "guides_discovered": self.guides_discovered,
                "guides_succeeded": self.guides_succeeded,
                "guides_failed": self.guides_failed,
                "total_elapsed_seconds": round(self.total_elapsed_seconds, 4),
                "peak_rss_mb": round(self.peak_rss_mb, 2) if self.peak_rss_mb is not None else None,
                "peak_python_tracemalloc_mb": (
                    round(self.peak_python_tracemalloc_mb, 2)
                    if self.peak_python_tracemalloc_mb is not None
                    else None
                ),
                "memory_telemetry_note": self.memory_telemetry_note,
                "shared_scan_telemetry": self.shared_scan_telemetry,
            },
            "validation_report": self.validation_report.to_dict(),
            "strict_report": self.strict_report.to_dict(),
            "relaxed_report": self.relaxed_report.to_dict(),
            "per_guide_summary": per_guide_rows,
            "limitations": list(self.limitations),
        }

    def format_markdown_summary(self) -> str:
        """Render a concise Markdown summary report of STRICT and RELAXED evaluations."""
        lines = [
            "# GeneWeaver CHANGE-seq Evaluation Report",
            "",
            f"- **Dataset**: `{self.dataset_path}`",
            f"- **Reference FASTA**: `{self.reference_fasta_path}` (`{self.reference_region_label or 'full'}`)",
            f"- **Guides Discovered / Succeeded / Failed**: {self.guides_discovered} / {self.guides_succeeded} / {self.guides_failed}",
            f"- **Total Elapsed Time**: {self.total_elapsed_seconds:.2f} s",
            f"- **Peak Process RSS**: {f'{self.peak_rss_mb:.2f} MB' if self.peak_rss_mb is not None else 'Unavailable (psutil RSS not measured)'}",
            (
                f"- **Peak Python Heap (tracemalloc)**: {self.peak_python_tracemalloc_mb:.2f} MB"
                if self.peak_python_tracemalloc_mb is not None
                else "- **Peak Python Heap (tracemalloc)**: Unavailable (tracing interrupted or not active)"
            ),
            *(
                [f"- **Memory Telemetry Note**: {self.memory_telemetry_note}"]
                if self.memory_telemetry_note
                else []
            ),
            "",
            "## Dataset Classification & Exclusions",
            "",
            f"- **Total Table 3 Records**: {self.validation_report.total_records:,}",
        ]
        for cls_enum, cnt in sorted(
            self.validation_report.classification_counts.items(),
            key=lambda kv: kv[0].value,
        ):
            lines.append(f"- `{cls_enum.value}`: {cnt:,}")
        lines.append(
            f"- **FASTA Sequence Parity**: {self.validation_report.parity_matched:,} / "
            f"{self.validation_report.parity_checked:,} matched"
        )

        for label, rep in (("STRICT", self.strict_report), ("RELAXED", self.relaxed_report)):
            lines.extend(
                [
                    "",
                    f"## {label} Profile Metrics",
                    "",
                    f"- **Recoverable Denominator**: {rep.recoverable_count:,}",
                    f"- **Recovered / Missed**: {rep.recovered_count:,} / {rep.missed_count:,}",
                    f"- **Overall Recall**: {rep.overall_recall:.6f}",
                    f"- **Out-of-Profile Gapless Excluded**: {rep.out_of_profile_gapless_count:,}",
                    f"- **Recall@K (micro)**: "
                    + ", ".join(f"R@{k}={v:.4f}" for k, v in sorted(rep.recall_at_k.items())),
                    *(
                        [
                            f"- **Recall@K (macro, n={rep.macro_recall_guide_count} guides)**: "
                            + ", ".join(
                                f"R@{k}={v:.4f}" for k, v in sorted(rep.macro_recall_at_k.items())
                            )
                        ]
                        if rep.macro_recall_at_k
                        else []
                    ),
                    (
                        f"- **Spearman Correlation (exploratory pooled; clustered by guide)**: rho={rep.spearman_rho:.4f} "
                        f"(n={rep.spearman_sample_size}, p={rep.spearman_p_value:.4g})"
                        if rep.spearman_rho is not None and rep.spearman_p_value is not None
                        else (
                            f"- **Spearman Correlation (exploratory pooled; clustered by guide)**: rho={rep.spearman_rho:.4f} "
                            f"(n={rep.spearman_sample_size}, p=N/A)"
                            if rep.spearman_rho is not None
                            else f"- **Spearman Correlation**: N/A ({rep.spearman_note})"
                        )
                    ),
                    *(
                        [
                            f"- **Within-Guide Spearman (n>={rep.within_guide_spearman.min_matched_sites})**: "
                            f"eligible={rep.within_guide_spearman.eligible_guide_count}, "
                            f"median={rep.within_guide_spearman.median:.4f}, "
                            f"mean={rep.within_guide_spearman.mean:.4f}, "
                            f"std={rep.within_guide_spearman.std:.4f}, "
                            f"IQR={rep.within_guide_spearman.iqr:.4f}, "
                            f"range=[{rep.within_guide_spearman.minimum:.4f}, {rep.within_guide_spearman.maximum:.4f}]"
                            if rep.within_guide_spearman.eligible_guide_count > 0
                            and rep.within_guide_spearman.median is not None
                            else f"- **Within-Guide Spearman (n>={rep.within_guide_spearman.min_matched_sites})**: Unavailable (eligible=0)"
                        ]
                        if rep.within_guide_spearman is not None
                        else []
                    ),
                ]
            )
            if rep.by_mismatch_count:
                lines.append("- **By Mismatch Count**:")
                for mm, metric in sorted(rep.by_mismatch_count.items()):
                    lines.append(
                        f"  - `{mm} mm`: {metric.recovered_count}/{metric.recoverable_count} (recall={metric.recall:.4f})"
                    )
            if rep.by_pam_category:
                lines.append("- **By PAM Category**:")
                for pam, metric in sorted(rep.by_pam_category.items()):
                    lines.append(
                        f"  - `{pam}`: {metric.recovered_count}/{metric.recoverable_count} (recall={metric.recall:.4f})"
                    )

        lines.extend(["", "## Known Limitations & Exclusions", ""])
        for note in self.limitations:
            lines.append(f"- {note}")

        if self.guides_failed > 0:
            lines.extend(["", "## Failed Guides", ""])
            for g in self.guide_records:
                if g.status != "SUCCESS":
                    lines.append(f"- `{g.guide_id}`: {g.error_message}")

        return "\n".join(lines) + "\n"

    def export_reports(
        self,
        output_dir: Union[Path, str] = DEFAULT_OUTPUT_DIR,
        filename_prefix: str = "changeseq_97guide_eval",
    ) -> "BatchEvaluationResult":
        """Write JSON, per-guide CSV, and Markdown summary reports to output_dir."""
        out_path = Path(output_dir).resolve()
        out_path.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).astimezone().strftime("%Y%m%d_%H%M%S")
        stem = f"{filename_prefix}_{stamp}"

        json_file = out_path / f"{stem}.json"
        csv_file = out_path / f"{stem}_per_guide.csv"
        md_file = out_path / f"{stem}_summary.md"

        payload = self.to_dict()
        json_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")

        fieldnames = [
            "guide_id",
            "normalized_guide_id",
            "spacer_sequence",
            "status",
            "elapsed_seconds",
            "predictions_strict_count",
            "predictions_relaxed_count",
            "scored_candidates_count",
            "strict_recoverable",
            "strict_recovered",
            "strict_missed",
            "strict_recall",
            "relaxed_recoverable",
            "relaxed_recovered",
            "relaxed_missed",
            "relaxed_recall",
            "error_message",
        ]
        strict_guides = self.strict_report.by_guide
        relaxed_guides = self.relaxed_report.by_guide
        with open(csv_file, mode="wt", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            for grecord in self.guide_records:
                sm = strict_guides.get(grecord.guide_id)
                rm = relaxed_guides.get(grecord.guide_id)
                writer.writerow(
                    {
                        "guide_id": grecord.guide_id,
                        "normalized_guide_id": grecord.normalized_guide_id,
                        "spacer_sequence": grecord.spacer_sequence,
                        "status": grecord.status,
                        "elapsed_seconds": round(grecord.elapsed_seconds, 4),
                        "predictions_strict_count": grecord.predictions_strict_count,
                        "predictions_relaxed_count": grecord.predictions_relaxed_count,
                        "scored_candidates_count": grecord.scored_candidates_count,
                        "strict_recoverable": sm.recoverable_count if sm else 0,
                        "strict_recovered": sm.recovered_count if sm else 0,
                        "strict_missed": sm.missed_count if sm else 0,
                        "strict_recall": round(sm.recall, 6) if sm else "",
                        "relaxed_recoverable": rm.recoverable_count if rm else 0,
                        "relaxed_recovered": rm.recovered_count if rm else 0,
                        "relaxed_missed": rm.missed_count if rm else 0,
                        "relaxed_recall": round(rm.recall, 6) if rm else "",
                        "error_message": grecord.error_message or "",
                    }
                )

        md_file.write_text(self.format_markdown_summary(), encoding="utf-8")

        return BatchEvaluationResult(
            dataset_path=self.dataset_path,
            reference_fasta_path=self.reference_fasta_path,
            reference_region_label=self.reference_region_label,
            validation_report=self.validation_report,
            guides_discovered=self.guides_discovered,
            guides_succeeded=self.guides_succeeded,
            guides_failed=self.guides_failed,
            guide_records=self.guide_records,
            strict_comparison=self.strict_comparison,
            relaxed_comparison=self.relaxed_comparison,
            strict_report=self.strict_report,
            relaxed_report=self.relaxed_report,
            total_elapsed_seconds=self.total_elapsed_seconds,
            peak_rss_mb=self.peak_rss_mb,
            peak_python_tracemalloc_mb=self.peak_python_tracemalloc_mb,
            limitations=self.limitations,
            memory_telemetry_note=self.memory_telemetry_note,
            report_json_path=json_file,
            report_csv_path=csv_file,
            report_md_path=md_file,
        )


def _pred_to_dict(pred: NormalizedPrediction) -> Dict[str, Any]:
    return {
        "guide_id": pred.guide_id,
        "chromosome_ucsc": pred.chromosome_ucsc,
        "full_window_start_1based": pred.full_window_start_1based,
        "full_window_end_1based": pred.full_window_end_1based,
        "strand": pred.strand,
        "target_sequence": pred.target_sequence,
        "pam_sequence": pred.pam_sequence,
        "pam_category": pred.pam_category.value,
        "mismatch_count": pred.mismatch_count,
        "seed_mismatches": pred.seed_mismatches,
        "score": pred.score,
        "raw_score": pred.raw_score,
        "rank": pred.rank,
    }


def _dict_to_pred(raw: Mapping[str, Any]) -> NormalizedPrediction:
    return NormalizedPrediction(
        guide_id=str(raw["guide_id"]),
        chromosome_ucsc=str(raw["chromosome_ucsc"]),
        full_window_start_1based=int(raw["full_window_start_1based"]),
        full_window_end_1based=int(raw["full_window_end_1based"]),
        strand=str(raw["strand"]),
        target_sequence=str(raw["target_sequence"]),
        pam_sequence=str(raw["pam_sequence"]),
        pam_category=PAMCategory(str(raw["pam_category"])),
        mismatch_count=int(raw["mismatch_count"]),
        seed_mismatches=int(raw["seed_mismatches"]),
        score=float(raw["score"]),
        raw_score=float(raw["raw_score"]),
        rank=int(raw["rank"]),
    )


def _extract_lightweight_fasta_metadata(
    reference_fasta: Union[Path, str],
) -> Dict[str, FastaRecordMetadata]:
    """Stream FASTA headers once without retaining chromosome sequence strings."""
    fasta_meta_map: Dict[str, FastaRecordMetadata] = {}
    reader = FastaReader(reference_fasta, allow_ambiguity=True)
    for meta, segments in reader.stream_record_streams(segment_size=65_536):
        for _ in segments:
            pass
        fasta_meta_map[meta.identifier] = meta
    return fasta_meta_map


def run_batch_changeseq_evaluation(
    xlsx_path: Union[Path, str] = DEFAULT_XLSX_PATH,
    reference_fasta: Union[Path, str] = DEFAULT_FASTA_PATH,
    sheet_name: str = DEFAULT_TABLE3_SHEET,
    strict_profile: EvaluationProfile = STRICT_PROFILE,
    relaxed_profile: EvaluationProfile = RELAXED_PROFILE,
    guide_ids: Optional[Iterable[str]] = None,
    chunk_size: int = 10_000_000,
    halo_size: int = 22,
    batch_size: int = 100_000,
    output_dir: Optional[Union[Path, str]] = None,
    filename_prefix: str = "changeseq_97guide_eval",
    fail_fast: bool = False,
    pipeline_factory: Callable[[], CPUPipeline] = CPUPipeline,
    progress_callback: Optional[Callable[[int, int, str, str], None]] = None,
    status_callback: Optional[Callable[[str], None]] = None,
    checkpoint_path: Optional[Union[Path, str]] = None,
    resume: bool = True,
    refseq_to_ucsc: Mapping[str, str] = REFSEQ_TO_UCSC,
    ucsc_to_refseq: Mapping[str, str] = UCSC_TO_REFSEQ,
    use_shared_scan: bool = True,
    guide_batch_size: Optional[int] = None,
    cancel_check: Optional[Callable[[], bool]] = None,
    use_disk_storage: bool = False,
    candidate_store_dir: Optional[Union[Path, str]] = None,
) -> BatchEvaluationResult:
    """Execute reproducible STRICT + RELAXED CHANGE-seq evaluation across all eligible guides.

    Reuses `load_changeseq_table3`, `validate_changeseq_dataset`, `CPUPipeline`,
    `normalize_predictions`, `compare_predictions`, and `compute_evaluation_metrics`.
    When `strict_profile` is a strict threshold subset of `relaxed_profile`, each guide scans
    the reference FASTA once via `CPUPipeline` under `relaxed_profile`, extracts lightweight
    `NormalizedPrediction` tuples for both profiles, and releases `PipelineResult` objects
    immediately so intermediate sequences or chunk buffers do not accumulate in RAM.
    """
    tracemalloc_started_here = not tracemalloc.is_tracing()
    if tracemalloc_started_here:
        tracemalloc.start()
    tracemalloc_interrupted = False
    per_guide_traced_peaks: List[float] = []

    start_wall = time.perf_counter()
    peak_rss = _sample_rss_mb()

    resolved_xlsx = Path(xlsx_path).resolve()
    resolved_fasta = Path(reference_fasta).resolve()

    if status_callback is not None:
        status_callback(f"Loading CHANGE-seq workbook: {resolved_xlsx.name}...")
    dataset: ChangeSeqDataset = load_changeseq_table3(
        resolved_xlsx,
        sheet_name=sheet_name,
        reference_fasta=resolved_fasta,
        ucsc_to_refseq=ucsc_to_refseq,
        refseq_to_ucsc=refseq_to_ucsc,
    )
    if status_callback is not None:
        status_callback(
            f"Loaded {dataset.total_records:,} Table 3 rows "
            f"({len(dataset.valid_gapless_records):,} valid gapless); validating parity..."
        )
    validation_report = validate_changeseq_dataset(
        dataset,
        reference_fasta=resolved_fasta,
        refseq_to_ucsc=refseq_to_ucsc,
    )
    fasta_meta_map = _extract_lightweight_fasta_metadata(resolved_fasta)
    if status_callback is not None:
        status_callback(
            f"Parity verified ({validation_report.parity_matched:,}/{validation_report.parity_checked:,}); "
            "starting per-guide pipeline evaluation..."
        )

    # Map eligible VALID_GAPLESS guide_id -> (normalized_guide_id, spacer_20)
    eligible_guides_raw = dataset.unique_guides_in_valid_gapless()
    norm_id_by_guide: Dict[str, str] = {}
    for rec in dataset.valid_gapless_records:
        norm_id_by_guide.setdefault(rec.guide_id, rec.normalized_guide_id)

    selected_guide_ids = sorted(eligible_guides_raw.keys())
    if guide_ids is not None:
        wanted = set(guide_ids)
        selected_guide_ids = [gid for gid in selected_guide_ids if gid in wanted]

    can_share_scan = _profile_is_subset(strict_profile, relaxed_profile)
    strict_preds_by_guide: Dict[str, Tuple[NormalizedPrediction, ...]] = {}
    relaxed_preds_by_guide: Dict[str, Tuple[NormalizedPrediction, ...]] = {}
    guide_records_by_id: Dict[str, GuideExecutionRecord] = {}
    pred_store: Optional[DiskBackedPredictionStore] = (
        DiskBackedPredictionStore(temp_dir=candidate_store_dir)
        if use_disk_storage
        else None
    )
    if pred_store is not None:
        weakref.finalize(pred_store, pred_store.close)

    def _record_guide_predictions(
        gid: str,
        str_preds: Tuple[NormalizedPrediction, ...],
        rel_preds: Tuple[NormalizedPrediction, ...],
    ) -> None:
        if pred_store is not None:
            pred_store.add_predictions("strict", gid, str_preds)
            pred_store.add_predictions("relaxed", gid, rel_preds)
        else:
            strict_preds_by_guide[gid] = str_preds
            relaxed_preds_by_guide[gid] = rel_preds

    def _clear_guide_predictions(gid: str) -> None:
        if pred_store is not None:
            pred_store.add_predictions("strict", gid, ())
            pred_store.add_predictions("relaxed", gid, ())
        else:
            strict_preds_by_guide.pop(gid, None)
            relaxed_preds_by_guide.pop(gid, None)

    ckpt_file: Optional[Path] = Path(checkpoint_path).resolve() if checkpoint_path else None
    if ckpt_file is not None:
        ckpt_file.parent.mkdir(parents=True, exist_ok=True)
        if resume and ckpt_file.exists():
            pending_corrupt: Optional[Tuple[int, Exception]] = None
            with open(ckpt_file, mode="rt", encoding="utf-8") as handle:
                for line_no, line in enumerate(handle, start=1):
                    raw_line = line.strip()
                    if not raw_line:
                        continue
                    if pending_corrupt is not None:
                        bad_line, bad_exc = pending_corrupt
                        raise CheckpointCorruptionError(
                            f"Corrupt checkpoint entry at line {bad_line} in {ckpt_file}: {bad_exc}"
                        ) from bad_exc
                    try:
                        entry = json.loads(raw_line)
                    except json.JSONDecodeError as exc:
                        if not _is_truncated_json_line(raw_line, exc):
                            raise CheckpointCorruptionError(
                                f"Corrupt checkpoint entry at line {line_no} in {ckpt_file}: {exc}"
                            ) from exc
                        pending_corrupt = (line_no, exc)
                        continue

                    try:
                        if not isinstance(entry, dict):
                            raise TypeError("Checkpoint line must decode to a JSON object")
                        rec_d = entry["record"]
                        if not isinstance(rec_d, dict):
                            raise TypeError("Checkpoint 'record' must be a JSON object")
                        gid_saved = str(rec_d["guide_id"])
                        grec_saved = GuideExecutionRecord(
                            guide_id=gid_saved,
                            normalized_guide_id=str(rec_d["normalized_guide_id"]),
                            spacer_sequence=str(rec_d["spacer_sequence"]),
                            status=str(rec_d["status"]),
                            elapsed_seconds=float(rec_d["elapsed_seconds"]),
                            predictions_strict_count=int(rec_d["predictions_strict_count"]),
                            predictions_relaxed_count=int(rec_d["predictions_relaxed_count"]),
                            scored_candidates_count=int(rec_d["scored_candidates_count"]),
                            error_message=rec_d.get("error_message"),
                        )
                        raw_strict = entry.get("strict_predictions", ())
                        raw_relaxed = entry.get("relaxed_predictions", ())
                        if not isinstance(raw_strict, (list, tuple)) or not isinstance(
                            raw_relaxed, (list, tuple)
                        ):
                            raise TypeError("Checkpoint prediction lists must be JSON arrays")
                        str_tuple = tuple(_dict_to_pred(p) for p in raw_strict)
                        rel_tuple = tuple(_dict_to_pred(p) for p in raw_relaxed)
                    except (KeyError, TypeError, ValueError) as exc:
                        raise CheckpointCorruptionError(
                            f'Structurally invalid checkpoint entry at line {line_no} in {ckpt_file}: {exc}'
                        ) from exc

                    guide_records_by_id[gid_saved] = grec_saved
                    if grec_saved.status == "SUCCESS":
                        _record_guide_predictions(gid_saved, str_tuple, rel_tuple)
                    else:
                        _clear_guide_predictions(gid_saved)
                    if pred_store is not None and line_no % 20 == 0:
                        gc.collect()
        elif not resume and ckpt_file.exists():
            ckpt_file.unlink()

    pipeline = pipeline_factory()
    total_guides = len(selected_guide_ids)
    succeeded = sum(1 for gid in selected_guide_ids if gid in guide_records_by_id and guide_records_by_id[gid].status == "SUCCESS")
    failed = sum(1 for gid in selected_guide_ids if gid in guide_records_by_id and guide_records_by_id[gid].status != "SUCCESS")
    shared_telemetry_dict: Optional[Dict[str, Any]] = None

    def _append_checkpoint(
        grec: GuideExecutionRecord,
        str_preds: Sequence[NormalizedPrediction],
        rel_preds: Sequence[NormalizedPrediction],
    ) -> None:
        if ckpt_file is None:
            return
        payload_line = json.dumps(
            {
                "record": grec.to_dict(),
                "strict_predictions": [_pred_to_dict(p) for p in str_preds],
                "relaxed_predictions": [_pred_to_dict(p) for p in rel_preds],
            }
        )
        with open(ckpt_file, mode="at", encoding="utf-8") as handle:
            handle.write(payload_line + "\n")
            handle.flush()

    guide_index_map = {gid: idx for idx, gid in enumerate(selected_guide_ids, start=1)}
    pending_guide_ids: List[str] = []
    for idx, gid in enumerate(selected_guide_ids, start=1):
        if gid in guide_records_by_id:
            if progress_callback is not None:
                progress_callback(idx, total_guides, gid, f"RESUMED:{guide_records_by_id[gid].status}")
        else:
            pending_guide_ids.append(gid)

    if use_shared_scan and pipeline_factory is CPUPipeline and pending_guide_ids:
        shared_runner = SharedMultiGuidePipeline()
        relaxed_cfg_pairs: List[Tuple[str, PipelineConfig]] = [
            (
                gid,
                PipelineConfig(
                    fasta_path=resolved_fasta,
                    guide_sequence=eligible_guides_raw[gid],
                    max_mismatches=relaxed_profile.max_mismatches,
                    max_seed_mismatches=relaxed_profile.seed_max_mismatches,
                    canonical_pam_only=relaxed_profile.canonical_pam_only,
                    filter_incompatible_pam=relaxed_profile.filter_incompatible_pam,
                    chunk_size=chunk_size,
                    halo_size=halo_size,
                    batch_size=batch_size,
                    top_k=relaxed_profile.top_k,
                    allow_ambiguity=True,
                    use_disk_storage=use_disk_storage,
                    candidate_store_dir=candidate_store_dir,
                ),
            )
            for gid in pending_guide_ids
        ]

        if can_share_scan:
            def _on_shared_complete(gid: str, relaxed_res: Any) -> None:
                nonlocal succeeded
                spacer_20 = eligible_guides_raw[gid]
                norm_gid = norm_id_by_guide.get(gid, gid)
                scored_count = relaxed_res.statistics.total_scored_candidates
                guide_peak_mb = getattr(relaxed_res.statistics, "peak_memory_mb", 0.0)
                if isinstance(guide_peak_mb, (int, float)) and guide_peak_mb > 0.0:
                    per_guide_traced_peaks.append(float(guide_peak_mb))

                rel_norm = normalize_predictions(
                    guide_id=gid,
                    predictions=relaxed_res,
                    fasta_records=fasta_meta_map,
                    reference_region=dataset.reference_region,
                    refseq_to_ucsc=refseq_to_ucsc,
                )
                strict_hits = _filter_hits_for_profile(relaxed_res.hits, strict_profile)
                str_norm = normalize_predictions(
                    guide_id=gid,
                    predictions=strict_hits,
                    fasta_records=fasta_meta_map,
                    reference_region=dataset.reference_region,
                    refseq_to_ucsc=refseq_to_ucsc,
                )
                _record_guide_predictions(gid, str_norm, rel_norm)
                grec = GuideExecutionRecord(
                    guide_id=gid,
                    normalized_guide_id=norm_gid,
                    spacer_sequence=spacer_20,
                    status="SUCCESS",
                    elapsed_seconds=float(relaxed_res.statistics.elapsed_seconds),
                    predictions_strict_count=len(str_norm),
                    predictions_relaxed_count=len(rel_norm),
                    scored_candidates_count=scored_count,
                )
                guide_records_by_id[gid] = grec
                _append_checkpoint(grec, str_norm, rel_norm)
                succeeded += 1
                if progress_callback is not None:
                    progress_callback(guide_index_map[gid], total_guides, gid, "SUCCESS")

            def _on_shared_error(gid: str, exc: Exception) -> None:
                nonlocal failed
                spacer_20 = eligible_guides_raw[gid]
                norm_gid = norm_id_by_guide.get(gid, gid)
                grec = GuideExecutionRecord(
                    guide_id=gid,
                    normalized_guide_id=norm_gid,
                    spacer_sequence=spacer_20,
                    status="FAILED",
                    elapsed_seconds=0.0,
                    error_message=f"{type(exc).__name__}: {exc}",
                )
                guide_records_by_id[gid] = grec
                _append_checkpoint(grec, (), ())
                failed += 1
                if progress_callback is not None:
                    progress_callback(guide_index_map[gid], total_guides, gid, "FAILED")

            shared_res = shared_runner.run(
                guide_configs=relaxed_cfg_pairs,
                guide_batch_size=guide_batch_size,
                fail_fast=fail_fast,
                cancel_check=cancel_check,
                on_guide_complete=_on_shared_complete,
                on_guide_error=_on_shared_error,
                use_disk_storage=use_disk_storage,
                candidate_store_dir=candidate_store_dir,
                retain_results=False,
            )
            shared_telemetry_dict = shared_res.telemetry.to_dict()
            if shared_res.telemetry.peak_rss_mb is not None:
                peak_rss = (
                    shared_res.telemetry.peak_rss_mb
                    if peak_rss is None
                    else max(peak_rss, shared_res.telemetry.peak_rss_mb)
                )
            shared_res.results_by_guide.clear()
        else:
            # Non-subset STRICT vs RELAXED profiles still share one FASTA read per profile
            # and stream results through callbacks with retain_results=False.
            relaxed_meta: Dict[str, Tuple[float, int, int]] = {}
            relaxed_errors: Dict[str, str] = {}

            def _on_relaxed_complete(gid: str, rel_res: Any) -> None:
                guide_peak_mb = getattr(rel_res.statistics, "peak_memory_mb", 0.0)
                if isinstance(guide_peak_mb, (int, float)) and guide_peak_mb > 0.0:
                    per_guide_traced_peaks.append(float(guide_peak_mb))
                rel_norm = normalize_predictions(
                    guide_id=gid,
                    predictions=rel_res,
                    fasta_records=fasta_meta_map,
                    reference_region=dataset.reference_region,
                    refseq_to_ucsc=refseq_to_ucsc,
                )
                if pred_store is not None:
                    pred_store.add_predictions("relaxed", gid, rel_norm)
                else:
                    relaxed_preds_by_guide[gid] = rel_norm
                relaxed_meta[gid] = (
                    float(rel_res.statistics.elapsed_seconds),
                    len(rel_norm),
                    int(rel_res.statistics.total_scored_candidates),
                )

            def _on_relaxed_error(gid: str, exc: Exception) -> None:
                relaxed_errors[gid] = f"{type(exc).__name__}: {exc}"

            relaxed_shared = shared_runner.run(
                guide_configs=relaxed_cfg_pairs,
                guide_batch_size=guide_batch_size,
                fail_fast=fail_fast,
                cancel_check=cancel_check,
                on_guide_complete=_on_relaxed_complete,
                on_guide_error=_on_relaxed_error,
                use_disk_storage=use_disk_storage,
                candidate_store_dir=candidate_store_dir,
                retain_results=False,
            )

            strict_pending_ids = [gid for gid in pending_guide_ids if gid not in relaxed_errors]
            strict_cfg_pairs: List[Tuple[str, PipelineConfig]] = [
                (
                    gid,
                    PipelineConfig(
                        fasta_path=resolved_fasta,
                        guide_sequence=eligible_guides_raw[gid],
                        max_mismatches=strict_profile.max_mismatches,
                        max_seed_mismatches=strict_profile.seed_max_mismatches,
                        canonical_pam_only=strict_profile.canonical_pam_only,
                        filter_incompatible_pam=strict_profile.filter_incompatible_pam,
                        chunk_size=chunk_size,
                        halo_size=halo_size,
                        batch_size=batch_size,
                        top_k=strict_profile.top_k,
                        allow_ambiguity=True,
                        use_disk_storage=use_disk_storage,
                        candidate_store_dir=candidate_store_dir,
                    ),
                )
                for gid in strict_pending_ids
            ]

            strict_errors: Dict[str, str] = {}

            def _on_strict_complete(gid: str, str_res: Any) -> None:
                nonlocal succeeded
                guide_peak_mb = getattr(str_res.statistics, "peak_memory_mb", 0.0)
                if isinstance(guide_peak_mb, (int, float)) and guide_peak_mb > 0.0:
                    per_guide_traced_peaks.append(float(guide_peak_mb))
                str_norm = normalize_predictions(
                    guide_id=gid,
                    predictions=str_res,
                    fasta_records=fasta_meta_map,
                    reference_region=dataset.reference_region,
                    refseq_to_ucsc=refseq_to_ucsc,
                )
                if pred_store is not None:
                    pred_store.add_predictions("strict", gid, str_norm)
                else:
                    strict_preds_by_guide[gid] = str_norm

                rel_elapsed, rel_count, scored_count = relaxed_meta[gid]
                spacer_20 = eligible_guides_raw[gid]
                norm_gid = norm_id_by_guide.get(gid, gid)
                grec = GuideExecutionRecord(
                    guide_id=gid,
                    normalized_guide_id=norm_gid,
                    spacer_sequence=spacer_20,
                    status="SUCCESS",
                    elapsed_seconds=float(rel_elapsed + str_res.statistics.elapsed_seconds),
                    predictions_strict_count=len(str_norm),
                    predictions_relaxed_count=rel_count,
                    scored_candidates_count=scored_count,
                )
                if ckpt_file is not None:
                    rel_for_ckpt: Sequence[NormalizedPrediction] = (
                        list(pred_store.iter_guide_predictions("relaxed", gid))
                        if pred_store is not None
                        else relaxed_preds_by_guide[gid]
                    )
                    _append_checkpoint(grec, str_norm, rel_for_ckpt)
                guide_records_by_id[gid] = grec
                succeeded += 1
                if progress_callback is not None:
                    progress_callback(guide_index_map[gid], total_guides, gid, "SUCCESS")

            def _on_strict_error(gid: str, exc: Exception) -> None:
                strict_errors[gid] = f"{type(exc).__name__}: {exc}"

            try:
                strict_shared = shared_runner.run(
                    guide_configs=strict_cfg_pairs,
                    guide_batch_size=guide_batch_size,
                    fail_fast=fail_fast,
                    cancel_check=cancel_check,
                    on_guide_complete=_on_strict_complete,
                    on_guide_error=_on_strict_error,
                    use_disk_storage=use_disk_storage,
                    candidate_store_dir=candidate_store_dir,
                    retain_results=False,
                )
            except BaseException:
                for gid in pending_guide_ids:
                    if gid not in guide_records_by_id or guide_records_by_id[gid].status != "SUCCESS":
                        _clear_guide_predictions(gid)
                raise

            for gid in pending_guide_ids:
                if gid in guide_records_by_id:
                    continue
                _clear_guide_predictions(gid)
                err_msg = (
                    relaxed_errors.get(gid)
                    or strict_errors.get(gid)
                    or "Shared scan execution failed"
                )
                grec = GuideExecutionRecord(
                    guide_id=gid,
                    normalized_guide_id=norm_id_by_guide.get(gid, gid),
                    spacer_sequence=eligible_guides_raw[gid],
                    status="FAILED",
                    elapsed_seconds=0.0,
                    error_message=err_msg,
                )
                guide_records_by_id[gid] = grec
                _append_checkpoint(grec, (), ())
                failed += 1
                if progress_callback is not None:
                    progress_callback(guide_index_map[gid], total_guides, gid, "FAILED")

            shared_telemetry_dict = {
                "relaxed_pass": relaxed_shared.telemetry.to_dict(),
                "strict_pass": strict_shared.telemetry.to_dict(),
                "fasta_read_count": (
                    relaxed_shared.telemetry.fasta_read_count
                    + strict_shared.telemetry.fasta_read_count
                ),
            }
            for tel in (relaxed_shared.telemetry, strict_shared.telemetry):
                if tel.peak_rss_mb is not None:
                    peak_rss = tel.peak_rss_mb if peak_rss is None else max(peak_rss, tel.peak_rss_mb)
            relaxed_shared.results_by_guide.clear()
            strict_shared.results_by_guide.clear()
    else:
        for idx, gid in enumerate(selected_guide_ids, start=1):
            if gid in guide_records_by_id:
                continue

            if cancel_check is not None and cancel_check():
                raise InterruptedError("Batch evaluation cancelled")

            spacer_20 = eligible_guides_raw[gid]
            norm_gid = norm_id_by_guide.get(gid, gid)
            g_start = time.perf_counter()

            try:
                was_tracing_before = tracemalloc.is_tracing()
                relaxed_cfg = PipelineConfig(
                    fasta_path=resolved_fasta,
                    guide_sequence=spacer_20,
                    max_mismatches=relaxed_profile.max_mismatches,
                    max_seed_mismatches=relaxed_profile.seed_max_mismatches,
                    canonical_pam_only=relaxed_profile.canonical_pam_only,
                    filter_incompatible_pam=relaxed_profile.filter_incompatible_pam,
                    chunk_size=chunk_size,
                    halo_size=halo_size,
                    batch_size=batch_size,
                    top_k=relaxed_profile.top_k,
                    allow_ambiguity=True,
                    use_disk_storage=use_disk_storage,
                    candidate_store_dir=candidate_store_dir,
                )
                relaxed_res = pipeline.run(relaxed_cfg)
                if was_tracing_before and not tracemalloc.is_tracing():
                    tracemalloc_interrupted = True
                scored_count = relaxed_res.statistics.total_scored_candidates
                guide_peak_mb = getattr(relaxed_res.statistics, "peak_memory_mb", 0.0)
                if isinstance(guide_peak_mb, (int, float)) and guide_peak_mb > 0.0:
                    per_guide_traced_peaks.append(float(guide_peak_mb))

                rel_norm = normalize_predictions(
                    guide_id=gid,
                    predictions=relaxed_res,
                    fasta_records=fasta_meta_map,
                    reference_region=dataset.reference_region,
                    refseq_to_ucsc=refseq_to_ucsc,
                )

                if can_share_scan:
                    strict_hits = _filter_hits_for_profile(relaxed_res.hits, strict_profile)
                    str_norm = normalize_predictions(
                        guide_id=gid,
                        predictions=strict_hits,
                        fasta_records=fasta_meta_map,
                        reference_region=dataset.reference_region,
                        refseq_to_ucsc=refseq_to_ucsc,
                    )
                else:
                    strict_cfg = PipelineConfig(
                        fasta_path=resolved_fasta,
                        guide_sequence=spacer_20,
                        max_mismatches=strict_profile.max_mismatches,
                        max_seed_mismatches=strict_profile.seed_max_mismatches,
                        canonical_pam_only=strict_profile.canonical_pam_only,
                        filter_incompatible_pam=strict_profile.filter_incompatible_pam,
                        chunk_size=chunk_size,
                        halo_size=halo_size,
                        batch_size=batch_size,
                        top_k=strict_profile.top_k,
                        allow_ambiguity=True,
                        use_disk_storage=use_disk_storage,
                        candidate_store_dir=candidate_store_dir,
                    )
                    strict_was_tracing = tracemalloc.is_tracing()
                    strict_res = pipeline.run(strict_cfg)
                    if strict_was_tracing and not tracemalloc.is_tracing():
                        tracemalloc_interrupted = True
                    strict_peak_mb = getattr(strict_res.statistics, "peak_memory_mb", 0.0)
                    if isinstance(strict_peak_mb, (int, float)) and strict_peak_mb > 0.0:
                        per_guide_traced_peaks.append(float(strict_peak_mb))
                    str_norm = normalize_predictions(
                        guide_id=gid,
                        predictions=strict_res,
                        fasta_records=fasta_meta_map,
                        reference_region=dataset.reference_region,
                        refseq_to_ucsc=refseq_to_ucsc,
                    )
                    del strict_res

                _record_guide_predictions(gid, str_norm, rel_norm)
                del relaxed_res

                g_elapsed = time.perf_counter() - g_start
                grec = GuideExecutionRecord(
                    guide_id=gid,
                    normalized_guide_id=norm_gid,
                    spacer_sequence=spacer_20,
                    status="SUCCESS",
                    elapsed_seconds=g_elapsed,
                    predictions_strict_count=len(str_norm),
                    predictions_relaxed_count=len(rel_norm),
                    scored_candidates_count=scored_count,
                )
                guide_records_by_id[gid] = grec
                _append_checkpoint(grec, str_norm, rel_norm)
                succeeded += 1
                if progress_callback is not None:
                    progress_callback(idx, total_guides, gid, "SUCCESS")

            except Exception as exc:
                g_elapsed = time.perf_counter() - g_start
                err_msg = f"{type(exc).__name__}: {exc}"
                grec = GuideExecutionRecord(
                    guide_id=gid,
                    normalized_guide_id=norm_gid,
                    spacer_sequence=spacer_20,
                    status="FAILED",
                    elapsed_seconds=g_elapsed,
                    error_message=err_msg,
                )
                guide_records_by_id[gid] = grec
                _append_checkpoint(grec, (), ())
                failed += 1
                if progress_callback is not None:
                    progress_callback(idx, total_guides, gid, "FAILED")
                if fail_fast:
                    raise

            # Keep RSS and temporary allocations bounded across 97 guides
            rss_now = _sample_rss_mb()
            if rss_now is not None:
                peak_rss = rss_now if peak_rss is None else max(peak_rss, rss_now)
            if idx % 10 == 0:
                gc.collect()

    guide_records = [guide_records_by_id[gid] for gid in selected_guide_ids]

    evaluated_scope = selected_guide_ids if guide_ids is not None else None
    if pred_store is not None:
        strict_comparison = compare_predictions_from_store(
            dataset=dataset,
            pred_store=pred_store,
            profile_key="strict",
            profile=strict_profile,
            guide_ids=evaluated_scope,
            retain_predictions_in_memory=False,
        )
        relaxed_comparison = compare_predictions_from_store(
            dataset=dataset,
            pred_store=pred_store,
            profile_key="relaxed",
            profile=relaxed_profile,
            guide_ids=evaluated_scope,
            retain_predictions_in_memory=False,
        )
        pred_store.close()
    else:
        strict_comparison = compare_predictions(
            dataset=dataset,
            predictions_by_guide=strict_preds_by_guide,
            profile=strict_profile,
            guide_ids=evaluated_scope,
        )
        relaxed_comparison = compare_predictions(
            dataset=dataset,
            predictions_by_guide=relaxed_preds_by_guide,
            profile=relaxed_profile,
            guide_ids=evaluated_scope,
        )

    strict_report = compute_evaluation_metrics(strict_comparison)
    relaxed_report = compute_evaluation_metrics(relaxed_comparison)

    total_elapsed = time.perf_counter() - start_wall
    peak_traced_mb: Optional[float]
    telemetry_notes: List[str] = []

    if not tracemalloc_interrupted and tracemalloc.is_tracing():
        _, peak_traced_bytes = tracemalloc.get_traced_memory()
        outer_mb = peak_traced_bytes / (1024.0 * 1024.0)
        candidates_mb = [outer_mb, *per_guide_traced_peaks]
        positive_mb = [m for m in candidates_mb if m > 0.0]
        peak_traced_mb = max(positive_mb) if positive_mb else (outer_mb if tracemalloc.is_tracing() else None)
        telemetry_notes.append("tracemalloc session continuous across batch.")
    else:
        if per_guide_traced_peaks:
            peak_traced_mb = max(per_guide_traced_peaks)
            telemetry_notes.append(
                "Outer tracemalloc stopped per guide by CPUPipeline.run(); reported max per-guide PipelineStatistics peak_memory_mb."
            )
        else:
            peak_traced_mb = None
            telemetry_notes.append(
                "tracemalloc peak unavailable because tracing session was stopped/interrupted without per-guide peak telemetry."
            )

    if tracemalloc_started_here and tracemalloc.is_tracing():
        tracemalloc.stop()

    rss_final = _sample_rss_mb()
    if rss_final is not None:
        peak_rss = rss_final if peak_rss is None else max(peak_rss, rss_final)
    if peak_rss is None:
        telemetry_notes.append("psutil process RSS unavailable.")
    else:
        telemetry_notes.append("psutil peak RSS recorded.")
    memory_telemetry_note = " ".join(telemetry_notes)

    region_label: Optional[str] = None
    if dataset.reference_region is not None:
        rr = dataset.reference_region
        region_label = f"{rr.ucsc_chromosome}:{rr.start_1based}-{rr.end_1based} ({rr.refseq_accession})"
    elif dataset.reference_regions:
        chroms = list(dataset.reference_regions.keys())
        if len(chroms) == 1:
            regs = dataset.reference_regions[chroms[0]]
            if len(regs) == 1:
                rr = regs[0]
                region_label = f"{rr.ucsc_chromosome}:{rr.start_1based}-{rr.end_1based} ({rr.refseq_accession})"
            else:
                region_label = f"{chroms[0]} ({len(regs)} segments)"
        else:
            preview = ", ".join(chroms[:6])
            extra = f", ... (+{len(chroms) - 6} more)" if len(chroms) > 6 else ""
            region_label = f"multi-chromosome ({len(chroms)} chromosomes: {preview}{extra})"

    bulge_dna = validation_report.classification_counts.get(RecordClassification.DNA_BULGE, 0)
    bulge_rna = validation_report.classification_counts.get(RecordClassification.RNA_BULGE, 0)
    combined_indel = validation_report.classification_counts.get(RecordClassification.COMBINED_INDEL, 0)
    corrupted = validation_report.classification_counts.get(RecordClassification.CORRUPTED_NAME_ERROR, 0)
    out_of_region = validation_report.classification_counts.get(RecordClassification.OUT_OF_REGION, 0)
    partial_overlap = validation_report.classification_counts.get(RecordClassification.PARTIAL_BOUNDARY_OVERLAP, 0)
    unsupported_contig_rows = validation_report.classification_counts.get(RecordClassification.UNSUPPORTED_CONTIG, 0)

    if dataset.reference_region is None and out_of_region == 0 and partial_overlap == 0 and dataset.reference_regions:
        coverage_limitation = (
            f"Reference coverage: local FASTA covers {region_label} across "
            f"{len(dataset.reference_regions)} supported chromosome(s)."
        )
    else:
        prefix = (
            "Regional genome coverage only"
            if dataset.reference_region is not None
            else "Scoped genome coverage"
        )
        coverage_limitation = (
            f"{prefix}: local FASTA covers {region_label or 'subset region'}, "
            f"so {out_of_region:,} out-of-region and {partial_overlap:,} partial-overlap Table 3 records "
            "cannot be evaluated here (not whole-genome validation)."
        )

    limitations: List[str] = [
        coverage_limitation,
        (
            f"Gapless alignment constraint: CPUAligner performs fixed 23-bp gapless searches; "
            f"{bulge_dna} DNA bulge, {bulge_rna} RNA bulge, {combined_indel} combined indel, and "
            f"{corrupted} corrupted/#NAME? records in the target region are tracked separately and excluded "
            "rather than counted as false negatives."
        ),
        strict_report.negative_site_caveat,
        (
            "Supplementary Table 3 only: CHANGE-seq Supplementary Tables 4-8 are not integrated into "
            "this runner."
        ),
    ]
    if dataset.unsupported_reference_contigs or unsupported_contig_rows > 0:
        limitations.append(
            f"Unsupported contigs: retained {len(dataset.unsupported_reference_contigs)} unmapped FASTA contig(s) "
            f"outside canonical primary chromosomes and {unsupported_contig_rows} experimental record(s) on unsupported contigs."
        )
    if failed > 0:
        limitations.append(
            f"{failed} eligible guide(s) failed during execution and remain included in the denominator "
            "as missed sites rather than being silently excluded."
        )

    batch_result = BatchEvaluationResult(
        dataset_path=str(resolved_xlsx),
        reference_fasta_path=str(resolved_fasta),
        reference_region_label=region_label,
        validation_report=validation_report,
        guides_discovered=len(selected_guide_ids),
        guides_succeeded=succeeded,
        guides_failed=failed,
        guide_records=tuple(guide_records),
        strict_comparison=strict_comparison,
        relaxed_comparison=relaxed_comparison,
        strict_report=strict_report,
        relaxed_report=relaxed_report,
        total_elapsed_seconds=total_elapsed,
        peak_rss_mb=peak_rss,
        peak_python_tracemalloc_mb=peak_traced_mb,
        limitations=tuple(limitations),
        memory_telemetry_note=memory_telemetry_note,
        shared_scan_telemetry=shared_telemetry_dict,
    )

    if output_dir is not None:
        batch_result = batch_result.export_reports(
            output_dir=output_dir,
            filename_prefix=filename_prefix,
        )

    return batch_result


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI entrypoint for reproducible multi-guide CHANGE-seq evaluation."""
    parser = argparse.ArgumentParser(
        prog="geneweaver-changeseq-eval",
        description="Execute reproducible CHANGE-seq evaluation across all eligible guides.",
    )
    parser.add_argument("--xlsx", type=Path, default=DEFAULT_XLSX_PATH)
    parser.add_argument("--fasta", type=Path, default=DEFAULT_FASTA_PATH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--chunk-size", type=int, default=10_000_000)
    parser.add_argument("--batch-size", type=int, default=100_000)
    parser.add_argument("--prefix", type=str, default="changeseq_97guide_eval")
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--no-shared-scan", action="store_true")
    parser.add_argument("--disk-storage", action="store_true")
    parser.add_argument("--guide-batch-size", type=int, default=None)
    parser.add_argument("--guide", action="append", dest="guides", default=None)
    args = parser.parse_args(list(argv) if argv is not None else None)

    def _on_progress(idx: int, total: int, gid: str, status: str) -> None:
        print(f"[{idx:3d}/{total}] {gid:<24} -> {status}", flush=True)

    def _on_status(msg: str) -> None:
        print(f"[STATUS] {msg}", flush=True)

    result = run_batch_changeseq_evaluation(
        xlsx_path=args.xlsx,
        reference_fasta=args.fasta,
        guide_ids=args.guides,
        chunk_size=args.chunk_size,
        batch_size=args.batch_size,
        output_dir=args.output_dir,
        filename_prefix=args.prefix,
        checkpoint_path=args.checkpoint,
        resume=not args.no_resume,
        progress_callback=_on_progress,
        status_callback=_on_status,
        use_shared_scan=not args.no_shared_scan,
        guide_batch_size=args.guide_batch_size,
        use_disk_storage=args.disk_storage,
    )

    print()
    print(result.strict_report.format_summary())
    print()
    print(result.relaxed_report.format_summary())
    print()
    print(f"JSON Report : {result.report_json_path}")
    print(f"CSV Report  : {result.report_csv_path}")
    print(f"Summary MD  : {result.report_md_path}")
    return 0 if result.guides_failed == 0 else 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
