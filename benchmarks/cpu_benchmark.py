"""Reproducible CPU benchmarking orchestration engine for GeneWeaver.

Coordinates automated warm-up iterations, repeated benchmark runs, statistical aggregation,
chunk-size scaling experiments, mismatch-threshold comparisons, cross-configuration
correctness verification, and output serialization to CSV and JSON inside outputs/.
"""

import csv
from dataclasses import asdict
from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
import tempfile
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union
import uuid

import numpy as np

from benchmarks.models import (
    BENCHMARK_PROFILES,
    AggregatedBenchmarkResult,
    BenchmarkAlreadyRunningError,
    BenchmarkCancelledError,
    BenchmarkProfile,
    BenchmarkProgressSnapshot,
    BenchmarkRunResult,
    BenchmarkStatus,
    BenchmarkSuiteReport,
    BenchmarkTimeoutError,
    MetricStats,
    PipelineCounts,
)
from benchmarks.pipeline_profiler import PipelineProfiler
from benchmarks.synthetic_generator import SyntheticGenomicGenerator
from benchmarks.system_profiler import SystemProfiler
from geneweaver.pipeline.cpu_pipeline import PipelineConfig
from geneweaver.pipeline.shared_pipeline import (
    SharedMultiGuidePipeline,
    SharedScanCancelledError,
)

try:
    import psutil  # type: ignore[import-untyped]
except ImportError:  # pragma: no cover
    psutil = None

logger = logging.getLogger("geneweaver.benchmarks")


def _pid_is_alive(pid: int) -> bool:
    """Checks whether an OS process with the given PID is currently running."""
    if pid <= 0:
        return False
    if psutil is not None:
        try:
            return bool(psutil.pid_exists(pid))
        except Exception:
            pass
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


class BenchmarkProcessLock:
    """Atomic PID lock file guard preventing concurrent duplicate benchmark processes."""

    def __init__(self, lock_path: Optional[Union[Path, str]] = None) -> None:
        default_lock = Path(tempfile.gettempdir()) / "geneweaver_benchmark.lock"
        self.lock_path = Path(lock_path).resolve() if lock_path else default_lock
        self._acquired = False

    def acquire(self) -> None:
        """Acquires the PID lock file, reclaiming stale locks left by dead processes."""
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        for _attempt in range(2):
            try:
                fd = os.open(str(self.lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                try:
                    os.write(fd, str(os.getpid()).encode("ascii"))
                finally:
                    os.close(fd)
                self._acquired = True
                return
            except FileExistsError:
                existing_pid = 0
                try:
                    raw = self.lock_path.read_text(encoding="utf-8").strip()
                    existing_pid = int(raw) if raw else 0
                except (OSError, ValueError):
                    existing_pid = 0
                if existing_pid > 0 and _pid_is_alive(existing_pid):
                    raise BenchmarkAlreadyRunningError(
                        f"Another GeneWeaver benchmark process is already running "
                        f"(PID {existing_pid}, lock '{self.lock_path}')."
                    )
                # Stale lock left by a crashed process: remove cleanly and retry once
                try:
                    self.lock_path.unlink()
                except OSError as exc:
                    raise BenchmarkAlreadyRunningError(
                        f"Unable to clear stale benchmark lock '{self.lock_path}': {exc}"
                    ) from exc

        raise BenchmarkAlreadyRunningError(
            f"Could not acquire benchmark lock '{self.lock_path}'."
        )

    def release(self) -> None:
        """Releases the lock file if held by this instance."""
        if not self._acquired:
            return
        self._acquired = False
        try:
            if self.lock_path.exists():
                self.lock_path.unlink()
        except OSError:
            pass

    def __enter__(self) -> "BenchmarkProcessLock":
        self.acquire()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.release()


class CPUBenchmarkRunner:
    """Orchestrates comprehensive CPU alignment and pipeline performance benchmarks."""

    def __init__(self, profiler: Optional[PipelineProfiler] = None) -> None:
        self.profiler = profiler or PipelineProfiler()

    def run_benchmark_matrix(
        self,
        fasta_path: Union[Path, str],
        guide_sequence: str = "GCTTATCCAGTCTGCTACGC",
        chunk_sizes: Sequence[int] = (100_000, 250_000, 500_000, 1_000_000),
        mismatch_thresholds: Sequence[int] = (3,),
        iterations: int = 3,
        warmup_runs: int = 1,
        batch_size: int = 100_000,
        search_reverse_strand: bool = True,
        dataset_name: str = "dataset",
        output_dir: Optional[Union[Path, str]] = None,
        progress_callback: Optional[Callable[[str], None]] = None,
        profile: Optional[BenchmarkProfile] = None,
        allow_full: bool = False,
        timeout_seconds: Optional[float] = None,
        cancel_check: Optional[Callable[[], bool]] = None,
        snapshot_callback: Optional[Callable[[BenchmarkProgressSnapshot], None]] = None,
        progress_interval_seconds: float = 2.0,
        lock_path: Optional[Union[Path, str]] = None,
        use_lock: bool = True,
        checkpoint_path: Optional[Union[Path, str]] = None,
        resume: bool = True,
    ) -> BenchmarkSuiteReport:
        """Executes a matrix benchmark with profile guardrails, lock, timeouts, and checkpoints."""
        resolved_profile = profile or BenchmarkProfile.QUICK
        if resolved_profile == BenchmarkProfile.FULL and not allow_full:
            raise ValueError(
                "FULL benchmark profile requires explicit opt-in (allow_full=True / --allow-full)."
            )
        effective_timeout = (
            timeout_seconds
            if timeout_seconds is not None
            else BENCHMARK_PROFILES[resolved_profile].default_timeout_seconds
        )
        if effective_timeout is not None and effective_timeout <= 0.0:
            raise ValueError(f"timeout_seconds must be positive, got {effective_timeout}")

        def _log(msg: str) -> None:
            logger.info(msg)
            if progress_callback:
                progress_callback(msg)

        timestamp_str = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        env_info = SystemProfiler.get_environment_info()

        report = BenchmarkSuiteReport(
            benchmark_title=f"GeneWeaver CPU Benchmark - {dataset_name}",
            timestamp_utc=timestamp_str,
            environment=env_info,
            profile=resolved_profile.value,
            status=BenchmarkStatus.SUCCESS,
        )

        all_raw_runs: List[BenchmarkRunResult] = []
        aggregated_results: List[AggregatedBenchmarkResult] = []

        # Optional config-level checkpointing so interrupted matrices resume safely
        ckpt_file = Path(checkpoint_path).resolve() if checkpoint_path else None
        completed_keys: Dict[Tuple[int, int], Dict[str, Any]] = {}
        if ckpt_file is not None:
            ckpt_file.parent.mkdir(parents=True, exist_ok=True)
            if resume and ckpt_file.exists():
                with open(ckpt_file, mode="rt", encoding="utf-8") as handle:
                    for raw_line in handle:
                        ln = raw_line.strip()
                        if not ln:
                            continue
                        entry = json.loads(ln)
                        key = (int(entry["max_mismatches"]), int(entry["chunk_size"]))
                        completed_keys[key] = entry
            elif not resume and ckpt_file.exists():
                # Preserve historical checkpoint by archiving instead of silent overwrite
                backup = ckpt_file.with_name(
                    f"{ckpt_file.stem}_prev_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%f')}{ckpt_file.suffix}"
                )
                ckpt_file.rename(backup)

        total_configs = len(chunk_sizes) * len(mismatch_thresholds)
        config_idx = 0
        start_wall = time.perf_counter()
        deadline = (start_wall + effective_timeout) if effective_timeout is not None else None

        def _run_matrix_body() -> None:
            nonlocal config_idx
            for max_mm in mismatch_thresholds:
                reference_signatures: Optional[Tuple[str, ...]] = None
                reference_counts: Optional[PipelineCounts] = None

                for chunk_sz in chunk_sizes:
                    config_idx += 1
                    if cancel_check is not None and cancel_check():
                        raise BenchmarkCancelledError("Benchmark cancelled before configuration start.")
                    if deadline is not None and time.perf_counter() >= deadline:
                        raise BenchmarkTimeoutError(
                            f"Benchmark exceeded timeout ({effective_timeout:.2f}s)."
                        )

                    if (max_mm, chunk_sz) in completed_keys:
                        _log(
                            f"[{config_idx}/{total_configs}] Resumed chunk_size={chunk_sz:,} bp, "
                            f"max_mismatches={max_mm} from checkpoint."
                        )
                        saved_agg = completed_keys[(max_mm, chunk_sz)]["aggregated"]
                        agg = _agg_from_dict(saved_agg)
                        aggregated_results.append(agg)
                        continue

                    _log(
                        f"[{config_idx}/{total_configs}] Benchmarking chunk_size={chunk_sz:,} bp, "
                        f"max_mismatches={max_mm} ({iterations} runs + {warmup_runs} warmup)..."
                    )

                    pipe_config = PipelineConfig(
                        fasta_path=fasta_path,
                        guide_sequence=guide_sequence,
                        max_mismatches=max_mm,
                        chunk_size=chunk_sz,
                        halo_size=22,
                        batch_size=batch_size,
                        search_reverse_strand=search_reverse_strand,
                    )

                    # 1. Warm-up runs
                    for w_idx in range(warmup_runs):
                        _log(f"  Warm-up run {w_idx + 1}/{warmup_runs}...")
                        w_res = self.profiler.profile_run(
                            config=pipe_config,
                            run_id=w_idx,
                            is_warmup=True,
                            dataset_name=dataset_name,
                            cancel_check=cancel_check,
                            deadline=deadline,
                            snapshot_callback=snapshot_callback,
                            progress_interval_seconds=progress_interval_seconds,
                            guide_id="guide_1",
                            guide_index=1,
                            total_guides=1,
                        )
                        all_raw_runs.append(w_res)

                    # 2. Measured iterations
                    measured_runs: List[BenchmarkRunResult] = []
                    for it in range(1, iterations + 1):
                        _log(f"  Iteration {it}/{iterations}...")
                        m_res = self.profiler.profile_run(
                            config=pipe_config,
                            run_id=it,
                            is_warmup=False,
                            dataset_name=dataset_name,
                            cancel_check=cancel_check,
                            deadline=deadline,
                            snapshot_callback=snapshot_callback,
                            progress_interval_seconds=progress_interval_seconds,
                            guide_id="guide_1",
                            guide_index=1,
                            total_guides=1,
                        )
                        measured_runs.append(m_res)
                        all_raw_runs.append(m_res)

                    # 3. Correctness Verification
                    current_sigs = measured_runs[0].candidate_signatures
                    current_counts = measured_runs[0].counts

                    if reference_signatures is None:
                        reference_signatures = current_sigs
                        reference_counts = current_counts
                        correctness_verified = True
                        correctness_notes = "Established as baseline configuration"
                    else:
                        counts_match = (
                            current_counts.retained_candidates == reference_counts.retained_candidates
                            and current_counts.on_target_candidates == reference_counts.on_target_candidates
                        )
                        sigs_match = current_sigs == reference_signatures

                        if counts_match and sigs_match:
                            correctness_verified = True
                            correctness_notes = (
                                f"Verified: identical {current_counts.retained_candidates} candidates "
                                "and coordinates across chunk sizes"
                            )
                        else:
                            correctness_verified = False
                            correctness_notes = (
                                f"Discrepancy: candidate count (got {current_counts.retained_candidates}, "
                                f"expected {reference_counts.retained_candidates}) or signature mismatch"
                            )
                            _log(f"  [WARNING] Correctness discrepancy detected: {correctness_notes}")

                    # 4. Statistical aggregation across measured runs
                    agg = self._aggregate_runs(
                        runs=measured_runs,
                        dataset_name=dataset_name,
                        chunk_size=chunk_sz,
                        max_mismatches=max_mm,
                        batch_size=batch_size,
                        search_reverse_strand=search_reverse_strand,
                        correctness_verified=correctness_verified,
                        correctness_notes=correctness_notes,
                    )
                    aggregated_results.append(agg)

                    if ckpt_file is not None:
                        with open(ckpt_file, mode="at", encoding="utf-8") as handle:
                            handle.write(
                                json.dumps(
                                    {
                                        "max_mismatches": max_mm,
                                        "chunk_size": chunk_sz,
                                        "aggregated": agg.to_dict(),
                                    }
                                )
                                + "\n"
                            )
                            handle.flush()

        lock_ctx: Any = (
            BenchmarkProcessLock(lock_path=lock_path)
            if use_lock
            else _NoOpLock()
        )
        try:
            with lock_ctx:
                _run_matrix_body()
        except BenchmarkCancelledError as exc:
            report.status = BenchmarkStatus.CANCELLED
            report.error_message = str(exc)
            _log(f"[CANCELLED] {exc}")
        except BenchmarkTimeoutError as exc:
            report.status = BenchmarkStatus.TIMEOUT
            report.error_message = str(exc)
            _log(f"[TIMEOUT] {exc}")

        report.elapsed_seconds = time.perf_counter() - start_wall
        report.raw_runs = all_raw_runs
        report.aggregated_results = aggregated_results

        # Export benchmark artifacts if requested (even on timeout/cancel so partial status is explicit)
        if output_dir:
            out_d = Path(output_dir).resolve()
            out_d.mkdir(parents=True, exist_ok=True)
            csv_p, json_p = self.export_reports(
                report,
                out_d,
                dataset_name=f"{dataset_name}_{resolved_profile.value}",
            )
            report.report_csv_path = str(csv_p)
            report.report_json_path = str(json_p)

        return report

    @staticmethod
    def _aggregate_runs(
        runs: List[BenchmarkRunResult],
        dataset_name: str,
        chunk_size: int,
        max_mismatches: int,
        batch_size: int,
        search_reverse_strand: bool,
        correctness_verified: bool,
        correctness_notes: str,
    ) -> AggregatedBenchmarkResult:
        """Computes statistical metrics across repeated runs of one configuration."""
        total_times = [r.timings.total_execution_s for r in runs]
        fwd_times = [r.timings.forward_alignment_s for r in runs]
        rev_times = [r.timings.reverse_alignment_s for r in runs]
        align_times = [r.timings.total_alignment_s for r in runs]
        pam_times = [r.timings.pam_validation_s for r in runs]
        score_times = [r.timings.mismatch_analysis_and_scoring_s for r in runs]
        mbp_rates = [r.throughput.mbp_per_second for r in runs]
        win_rates = [r.throughput.windows_per_second for r in runs]

        peak_mems = [r.memory.python_peak_memory_mb for r in runs]
        rss_mems = [r.memory.process_memory_rss_mb for r in runs]
        buf_bps = [r.memory.max_sequence_buffer_bp for r in runs]

        return AggregatedBenchmarkResult(
            dataset_name=dataset_name,
            chunk_size=chunk_size,
            max_mismatches=max_mismatches,
            batch_size=batch_size,
            search_reverse_strand=search_reverse_strand,
            iterations_measured=len(runs),
            total_execution_stats=MetricStats.from_values(total_times),
            forward_alignment_stats=MetricStats.from_values(fwd_times),
            reverse_alignment_stats=MetricStats.from_values(rev_times),
            total_alignment_stats=MetricStats.from_values(align_times),
            pam_validation_stats=MetricStats.from_values(pam_times),
            scoring_stats=MetricStats.from_values(score_times),
            throughput_mbp_stats=MetricStats.from_values(mbp_rates),
            throughput_windows_stats=MetricStats.from_values(win_rates),
            python_peak_memory_mb=float(np.median(peak_mems)) if peak_mems else 0.0,
            process_memory_rss_mb=float(np.median(rss_mems)) if rss_mems else 0.0,
            counts=runs[0].counts,
            max_sequence_buffer_bp=int(max(buf_bps)) if buf_bps else 0,
            correctness_verified=correctness_verified,
            correctness_notes=correctness_notes,
        )

    @classmethod
    def export_reports(
        cls,
        report: BenchmarkSuiteReport,
        output_dir: Path,
        dataset_name: str,
    ) -> Tuple[Path, Path]:
        """Exports benchmark metrics to structured CSV and JSON files in outputs/."""
        timestamp_slug = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
        unique_suffix = f"{timestamp_slug}_{uuid.uuid4().hex[:6]}"
        csv_path = output_dir / f"benchmark_{dataset_name}_{unique_suffix}.csv"
        json_path = output_dir / f"benchmark_{dataset_name}_{unique_suffix}.json"

        # 1. JSON Export
        with open(json_path, mode="wt", encoding="utf-8") as handle:
            json.dump(report.to_dict(), handle, indent=2)

        # 2. CSV Export (Tabular Aggregated Results)
        csv_rows = []
        for agg in report.aggregated_results:
            row = {
                "dataset": agg.dataset_name,
                "chunk_size_bp": agg.chunk_size,
                "max_mismatches": agg.max_mismatches,
                "iterations": agg.iterations_measured,
                "median_total_time_s": agg.total_execution_stats.median,
                "mean_total_time_s": agg.total_execution_stats.mean,
                "stddev_total_time_s": agg.total_execution_stats.stddev,
                "median_total_alignment_s": agg.total_alignment_stats.median,
                "median_forward_align_s": agg.forward_alignment_stats.median,
                "median_reverse_align_s": agg.reverse_alignment_stats.median,
                "median_pam_val_s": agg.pam_validation_stats.median,
                "median_scoring_s": agg.scoring_stats.median,
                "median_throughput_mbp_s": agg.throughput_mbp_stats.median,
                "median_windows_per_s": agg.throughput_windows_stats.median,
                "python_peak_mem_mb": agg.python_peak_memory_mb,
                "process_rss_mem_mb": agg.process_memory_rss_mb,
                "max_sequence_buffer_bp": agg.max_sequence_buffer_bp,
                "total_bp": agg.counts.total_base_pairs,
                "total_chunks": agg.counts.total_chunks,
                "raw_candidates": agg.counts.raw_candidates,
                "retained_candidates": agg.counts.retained_candidates,
                "on_target_candidates": agg.counts.on_target_candidates,
                "off_target_candidates": agg.counts.off_target_candidates,
                "correctness_verified": agg.correctness_verified,
            }
            csv_rows.append(row)

        if csv_rows:
            fieldnames = list(csv_rows[0].keys())
            with open(csv_path, mode="wt", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(csv_rows)

        return csv_path, json_path

    @classmethod
    def format_summary_table(cls, report: BenchmarkSuiteReport) -> str:
        """Formats aggregated benchmark results into an ASCII table."""
        if not report.aggregated_results:
            return "No benchmark results to display."

        headers = [
            "Chunk Size",
            "MM",
            "Median Time",
            "StdDev",
            "Throughput",
            "Alignment",
            "PAM Val",
            "Scoring",
            "Peak PyRAM",
            "Process RSS",
            "Candidates",
            "Correct",
        ]

        rows = []
        for agg in report.aggregated_results:
            rows.append(
                [
                    f"{agg.chunk_size:,} bp",
                    str(agg.max_mismatches),
                    f"{agg.total_execution_stats.median:.3f} s",
                    f"±{agg.total_execution_stats.stddev:.3f} s",
                    f"{agg.throughput_mbp_stats.median:.2f} Mbp/s",
                    f"{agg.total_alignment_stats.median:.3f} s",
                    f"{agg.pam_validation_stats.median:.4f} s",
                    f"{agg.scoring_stats.median:.4f} s",
                    f"{agg.python_peak_memory_mb:.1f} MB",
                    f"{agg.process_memory_rss_mb:.1f} MB",
                    f"{agg.counts.retained_candidates}",
                    "YES" if agg.correctness_verified else "FAIL",
                ]
            )

        col_widths = [len(h) for h in headers]
        for row in rows:
            for idx, val in enumerate(row):
                col_widths[idx] = max(col_widths[idx], len(str(val)))

        header_line = " | ".join(h.ljust(col_widths[i]) for i, h in enumerate(headers))
        sep_line = "-+-".join("-" * col_widths[i] for i in range(len(headers)))
        row_lines = [
            " | ".join(str(val).ljust(col_widths[i]) for i, val in enumerate(row))
            for row in rows
        ]

        return "\n".join([header_line, sep_line] + row_lines)


class _NoOpLock:
    def __enter__(self) -> "_NoOpLock":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        return None


def _agg_from_dict(d: Dict[str, Any]) -> AggregatedBenchmarkResult:
    """Reconstructs an AggregatedBenchmarkResult from a checkpoint dictionary."""
    def _ms(m: Dict[str, Any]) -> MetricStats:
        return MetricStats(
            median=float(m["median"]),
            mean=float(m["mean"]),
            stddev=float(m["stddev"]),
            min_val=float(m["min"]),
            max_val=float(m["max"]),
            iqr=float(m["iqr"]),
        )

    c = d["counts"]
    return AggregatedBenchmarkResult(
        dataset_name=str(d["dataset_name"]),
        chunk_size=int(d["chunk_size"]),
        max_mismatches=int(d["max_mismatches"]),
        batch_size=int(d["batch_size"]),
        search_reverse_strand=bool(d["search_reverse_strand"]),
        iterations_measured=int(d["iterations_measured"]),
        total_execution_stats=_ms(d["total_execution_time_s"]),
        forward_alignment_stats=_ms(d["forward_alignment_s"]),
        reverse_alignment_stats=_ms(d["reverse_alignment_s"]),
        total_alignment_stats=_ms(d["total_alignment_s"]),
        pam_validation_stats=_ms(d["pam_validation_s"]),
        scoring_stats=_ms(d["mismatch_scoring_s"]),
        throughput_mbp_stats=_ms(d["throughput_mbp_sec"]),
        throughput_windows_stats=_ms(d["throughput_windows_sec"]),
        python_peak_memory_mb=float(d["python_peak_memory_mb"]),
        process_memory_rss_mb=float(d["process_memory_rss_mb"]),
        counts=PipelineCounts(
            total_base_pairs=int(c["total_base_pairs"]),
            total_chunks=int(c["total_chunks"]),
            total_windows=int(c["total_windows"]),
            raw_candidates=int(c["raw_candidates"]),
            pam_compatible_candidates=int(c["pam_compatible_candidates"]),
            retained_candidates=int(c["retained_candidates"]),
            on_target_candidates=int(c["on_target_candidates"]),
            off_target_candidates=int(c["off_target_candidates"]),
            mismatch_distribution=dict(c.get("mismatch_distribution", {})),
        ),
        max_sequence_buffer_bp=int(d.get("max_sequence_buffer_bp", 0)),
        correctness_verified=bool(d.get("correctness_verified", True)),
        correctness_notes=str(d.get("correctness_notes", "Resumed from checkpoint")),
    )


class MultiGuideBenchmarkRunner:
    """Bounded multi-guide shared-scan benchmark runner with profiles, timeouts, and checkpoints."""

    def run(
        self,
        fasta_path: Union[Path, str],
        guide_sequences: Sequence[Tuple[str, str]],
        profile: BenchmarkProfile = BenchmarkProfile.QUICK,
        allow_full: bool = False,
        timeout_seconds: Optional[float] = None,
        cancel_check: Optional[Callable[[], bool]] = None,
        snapshot_callback: Optional[Callable[[BenchmarkProgressSnapshot], None]] = None,
        max_mismatches: int = 4,
        max_seed_mismatches: int = 2,
        chunk_size: Optional[int] = None,
        use_disk_storage: bool = False,
        guide_batch_size: Optional[int] = None,
        checkpoint_path: Optional[Union[Path, str]] = None,
        resume: bool = True,
        output_dir: Optional[Union[Path, str]] = None,
        lock_path: Optional[Union[Path, str]] = None,
        use_lock: bool = True,
    ) -> Dict[str, Any]:
        """Executes a multi-guide shared benchmark honoring profile limits and safe cancellation."""
        if profile == BenchmarkProfile.FULL and not allow_full:
            raise ValueError(
                "FULL benchmark profile requires explicit opt-in (allow_full=True / --allow-full)."
            )

        spec = BENCHMARK_PROFILES[profile]
        effective_timeout = timeout_seconds if timeout_seconds is not None else spec.default_timeout_seconds
        if effective_timeout is not None and effective_timeout <= 0.0:
            raise ValueError(f"timeout_seconds must be positive, got {effective_timeout}")

        effective_chunk_size = chunk_size if chunk_size is not None else spec.chunk_sizes[-1]
        selected_guides = list(guide_sequences[: spec.num_guides])
        total_guides = len(selected_guides)

        ckpt_file = Path(checkpoint_path).resolve() if checkpoint_path else None
        completed_guides: Dict[str, Dict[str, Any]] = {}
        if ckpt_file is not None:
            ckpt_file.parent.mkdir(parents=True, exist_ok=True)
            if resume and ckpt_file.exists():
                with open(ckpt_file, mode="rt", encoding="utf-8") as handle:
                    for raw_ln in handle:
                        ln = raw_ln.strip()
                        if not ln:
                            continue
                        obj = json.loads(ln)
                        completed_guides[str(obj["guide_id"])] = obj
            elif not resume and ckpt_file.exists():
                backup = ckpt_file.with_name(
                    f"{ckpt_file.stem}_prev_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%f')}{ckpt_file.suffix}"
                )
                ckpt_file.rename(backup)

        pending = [(gid, seq) for gid, seq in selected_guides if gid not in completed_guides]
        start_wall = time.perf_counter()
        deadline = (start_wall + effective_timeout) if effective_timeout is not None else None
        status = BenchmarkStatus.SUCCESS
        error_msg: Optional[str] = None
        telemetry_dict: Optional[Dict[str, Any]] = None
        processed_candidates = sum(int(v.get("scored_candidates", 0)) for v in completed_guides.values())
        completed_count = len(completed_guides)

        def _guard_cancel() -> bool:
            if cancel_check is not None and cancel_check():
                raise BenchmarkCancelledError("Multi-guide benchmark cancelled.")
            if deadline is not None and time.perf_counter() >= deadline:
                raise BenchmarkTimeoutError(
                    f"Multi-guide benchmark exceeded timeout ({effective_timeout:.2f}s)."
                )
            return False

        lock_ctx: Any = BenchmarkProcessLock(lock_path=lock_path) if use_lock else _NoOpLock()
        try:
            with lock_ctx:
                _guard_cancel()
                if pending:
                    cfg_pairs = [
                        (
                            gid,
                            PipelineConfig(
                                fasta_path=fasta_path,
                                guide_sequence=seq,
                                max_mismatches=max_mismatches,
                                max_seed_mismatches=max_seed_mismatches,
                                chunk_size=effective_chunk_size,
                                halo_size=22,
                                allow_ambiguity=True,
                            ),
                        )
                        for gid, seq in pending
                    ]

                    def _on_complete(gid: str, res: Any) -> None:
                        nonlocal completed_count, processed_candidates
                        completed_count += 1
                        scored = int(res.statistics.total_scored_candidates)
                        processed_candidates += scored
                        rec_entry = {
                            "guide_id": gid,
                            "scored_candidates": scored,
                            "retained_candidates": int(res.statistics.retained_candidates),
                            "elapsed_seconds": round(float(res.statistics.elapsed_seconds), 4),
                        }
                        completed_guides[gid] = rec_entry
                        if ckpt_file is not None:
                            with open(ckpt_file, mode="at", encoding="utf-8") as handle:
                                handle.write(json.dumps(rec_entry) + "\n")
                                handle.flush()
                        if snapshot_callback is not None:
                            mem_rss = (
                                psutil.Process().memory_info().rss / (1024.0 * 1024.0)
                                if psutil is not None
                                else 0.0
                            )
                            snapshot_callback(
                                BenchmarkProgressSnapshot(
                                    guide_id=gid,
                                    guide_index=completed_count,
                                    total_guides=total_guides,
                                    chromosome="all",
                                    processed_candidates=processed_candidates,
                                    elapsed_seconds=time.perf_counter() - start_wall,
                                    rss_mb=mem_rss,
                                    python_memory_mb=float(res.statistics.peak_memory_mb),
                                    status="completed_guide",
                                )
                            )

                    shared_res = SharedMultiGuidePipeline().run(
                        guide_configs=cfg_pairs,
                        guide_batch_size=guide_batch_size,
                        cancel_check=_guard_cancel,
                        on_guide_complete=_on_complete,
                        use_disk_storage=use_disk_storage,
                        retain_results=False,
                    )
                    telemetry_dict = shared_res.telemetry.to_dict()
        except (BenchmarkCancelledError, SharedScanCancelledError) as exc:
            status = BenchmarkStatus.CANCELLED
            error_msg = str(exc)
        except BenchmarkTimeoutError as exc:
            status = BenchmarkStatus.TIMEOUT
            error_msg = str(exc)

        elapsed = time.perf_counter() - start_wall
        result: Dict[str, Any] = {
            "profile": profile.value,
            "status": status.value,
            "error_message": error_msg,
            "guides_requested": total_guides,
            "guides_completed": len(completed_guides),
            "processed_candidates": processed_candidates,
            "elapsed_seconds": round(elapsed, 4),
            "use_disk_storage": use_disk_storage,
            "telemetry": telemetry_dict,
            "report_json_path": None,
        }
        if output_dir is not None:
            out_d = Path(output_dir).resolve()
            out_d.mkdir(parents=True, exist_ok=True)
            unique_slug = f"{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%f')}_{uuid.uuid4().hex[:6]}"
            out_json = out_d / f"benchmark_multiguide_{profile.value}_{unique_slug}.json"
            result["report_json_path"] = str(out_json)
            out_json.write_text(json.dumps(result, indent=2), encoding="utf-8")
        return result
