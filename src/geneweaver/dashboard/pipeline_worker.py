"""Background execution adapter connecting the Textual dashboard to CPUPipeline."""

from __future__ import annotations

from dataclasses import dataclass
import threading
import time
from typing import Callable, List, Optional, Sequence

from geneweaver.pipeline.cpu_pipeline import CPUPipeline, PipelineConfig, PipelineResult

from .dashboard_models import (
    CandidateRow,
    DashboardInputConfig,
    DashboardMetricsSnapshot,
    PipelineStatus,
    StageState,
    build_candidate_rows,
    get_current_rss_mb,
    map_progress_to_stages,
)


class PipelineCancelledError(RuntimeError):
    """Raised internally via progress_callback when cancellation is requested."""


class PipelineAlreadyRunningError(RuntimeError):
    """Raised when a pipeline run is triggered while another run is active."""


@dataclass(frozen=True)
class PipelineProgressEvent:
    """Thread-safe progress payload emitted from the worker to the UI."""

    run_id: int
    message: str
    percent: float
    elapsed_seconds: float
    rss_mb: Optional[float]
    stages: List[StageState]


@dataclass(frozen=True)
class PipelineCompletionEvent:
    """Thread-safe terminal payload emitted when a pipeline run finishes or stops."""

    run_id: int
    status: PipelineStatus
    elapsed_seconds: float
    stages: List[StageState]
    metrics: Optional[DashboardMetricsSnapshot] = None
    candidate_rows: Sequence[CandidateRow] = ()
    result: Optional[PipelineResult] = None
    error_message: Optional[str] = None
    output_paths: Sequence[str] = ()


def sanitize_log_message(message: str, max_length: int = 240) -> str:
    """Keep log lines single-line and bounded so no oversized sequence payload leaks."""
    single_line = " ".join(str(message).splitlines()).strip()
    if len(single_line) > max_length:
        return single_line[: max_length - 3] + "..."
    return single_line


class PipelineRunnerAdapter:
    """Coordinates safe synchronous or threaded CPUPipeline execution for the UI."""

    def __init__(self, pipeline_factory: Callable[[], CPUPipeline] = CPUPipeline) -> None:
        self._pipeline_factory = pipeline_factory
        self._lock = threading.Lock()
        self._running = False
        self._run_counter = 0
        self._cancel_event = threading.Event()

    @property
    def is_running(self) -> bool:
        """Return whether a pipeline execution is currently active."""
        with self._lock:
            return self._running

    @property
    def active_run_id(self) -> int:
        """Return the most recently assigned run identifier."""
        with self._lock:
            return self._run_counter

    @property
    def cancel_requested(self) -> bool:
        """Return whether cancellation has been requested for the active run."""
        return self._cancel_event.is_set()

    def begin_run(self) -> int:
        """Reserve an execution slot; raises PipelineAlreadyRunningError if busy."""
        with self._lock:
            if self._running:
                raise PipelineAlreadyRunningError(
                    "A pipeline execution is already running. Cancel it or wait for completion."
                )
            self._running = True
            self._cancel_event.clear()
            self._run_counter += 1
            return self._run_counter

    def request_cancel(self) -> bool:
        """Request cooperative cancellation of the currently active run."""
        with self._lock:
            if not self._running:
                return False
            self._cancel_event.set()
            return True

    def execute_run(
        self,
        input_config: DashboardInputConfig,
        on_progress: Optional[Callable[[PipelineProgressEvent], None]] = None,
        run_id: Optional[int] = None,
    ) -> PipelineCompletionEvent:
        """Validate config and execute CPUPipeline synchronously inside a worker thread.

        If ``run_id`` is None, this acquires a run slot automatically via ``begin_run()``.
        If ``run_id`` is provided, the caller must have already called ``begin_run()``.
        """
        assigned_id = self.begin_run() if run_id is None else run_id
        start_time = time.perf_counter()
        last_message = "Validating input configuration and sequences..."
        last_percent = 0.0
        peak_rss_observed = get_current_rss_mb()

        try:
            pipeline_config: PipelineConfig = input_config.to_pipeline_config()
            pipeline = self._pipeline_factory()

            def _progress_hook(message: str, percent: float) -> None:
                nonlocal last_message, last_percent, peak_rss_observed
                if self._cancel_event.is_set():
                    raise PipelineCancelledError("Pipeline cancelled by user request.")

                clean_msg = sanitize_log_message(message)
                clamped_pct = max(0.0, min(100.0, float(percent)))
                last_message = clean_msg
                last_percent = clamped_pct

                rss_now = get_current_rss_mb()
                if rss_now is not None:
                    if peak_rss_observed is None or rss_now > peak_rss_observed:
                        peak_rss_observed = rss_now

                elapsed = time.perf_counter() - start_time
                stages = map_progress_to_stages(
                    clean_msg,
                    clamped_pct,
                    overall_status=PipelineStatus.RUNNING,
                )
                if on_progress is not None:
                    on_progress(
                        PipelineProgressEvent(
                            run_id=assigned_id,
                            message=clean_msg,
                            percent=clamped_pct,
                            elapsed_seconds=elapsed,
                            rss_mb=rss_now,
                            stages=stages,
                        )
                    )

            result = pipeline.run(pipeline_config, progress_callback=_progress_hook)
            elapsed_total = time.perf_counter() - start_time

            if self._cancel_event.is_set():
                return PipelineCompletionEvent(
                    run_id=assigned_id,
                    status=PipelineStatus.CANCELLED,
                    elapsed_seconds=elapsed_total,
                    stages=map_progress_to_stages(
                        last_message,
                        last_percent,
                        overall_status=PipelineStatus.CANCELLED,
                    ),
                    error_message="Pipeline cancelled before results were committed.",
                )

            metrics = DashboardMetricsSnapshot.from_pipeline_result(
                result,
                rss_fallback_mb=peak_rss_observed,
            )
            rows = build_candidate_rows(result.hits)
            exported: List[str] = []
            for p in (result.csv_path, result.json_path, result.manifest_path):
                if p is not None:
                    exported.append(str(p))

            return PipelineCompletionEvent(
                run_id=assigned_id,
                status=PipelineStatus.COMPLETED,
                elapsed_seconds=result.statistics.elapsed_seconds,
                stages=map_progress_to_stages(
                    "Pipeline execution complete.",
                    100.0,
                    overall_status=PipelineStatus.COMPLETED,
                ),
                metrics=metrics,
                candidate_rows=rows,
                result=result,
                output_paths=exported,
            )

        except PipelineCancelledError as exc:
            elapsed_total = time.perf_counter() - start_time
            return PipelineCompletionEvent(
                run_id=assigned_id,
                status=PipelineStatus.CANCELLED,
                elapsed_seconds=elapsed_total,
                stages=map_progress_to_stages(
                    last_message,
                    last_percent,
                    overall_status=PipelineStatus.CANCELLED,
                ),
                error_message=str(exc),
            )

        except Exception as exc:
            elapsed_total = time.perf_counter() - start_time
            return PipelineCompletionEvent(
                run_id=assigned_id,
                status=PipelineStatus.FAILED,
                elapsed_seconds=elapsed_total,
                stages=map_progress_to_stages(
                    last_message,
                    last_percent,
                    overall_status=PipelineStatus.FAILED,
                ),
                error_message=sanitize_log_message(f"{type(exc).__name__}: {exc}", max_length=300),
            )

        finally:
            with self._lock:
                self._running = False
                self._cancel_event.clear()
