"""Main screen layout, event handling, and background worker wiring for GeneWeaver."""

from __future__ import annotations

from typing import Callable, Optional

from textual import work
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.screen import Screen
from textual.widgets import Button, DataTable, Footer, Input, RichLog
from textual.worker import Worker

from geneweaver.pipeline.cpu_pipeline import CPUPipeline, PipelineResult

from .dashboard_models import (
    DashboardInputConfig,
    DashboardMetricsSnapshot,
    LogEntry,
    PipelineStatus,
    create_initial_stages,
    get_current_rss_mb,
    map_progress_to_stages,
)
from .pipeline_worker import (
    PipelineAlreadyRunningError,
    PipelineCompletionEvent,
    PipelineProgressEvent,
    PipelineRunnerAdapter,
    sanitize_log_message,
)
from .widgets import (
    CandidateResultsPanel,
    DashboardHeaderBanner,
    ExecutionLogPanel,
    InputConfigPanel,
    LiveMetricsPanel,
    StageMonitorPanel,
)


class DashboardScreen(Screen[None]):
    """Primary interactive monitoring and execution screen for GeneWeaver."""

    BINDINGS = [
        Binding("ctrl+r", "run_pipeline", "Run Pipeline", priority=True),
        Binding("f5", "run_pipeline", "Run", show=False, priority=True),
        Binding("ctrl+x", "cancel_pipeline", "Cancel Run", priority=True),
        Binding("ctrl+l", "reset_dashboard", "Reset", priority=True),
        Binding("f1", "focus_panel('input')", "Focus Inputs", priority=True),
        Binding("f2", "focus_panel('results')", "Focus Results", priority=True),
        Binding("f3", "focus_panel('logs')", "Focus Logs", priority=True),
        Binding("ctrl+q", "quit_app", "Quit", priority=True),
    ]

    def __init__(
        self,
        runner: Optional[PipelineRunnerAdapter] = None,
        pipeline_factory: Callable[[], CPUPipeline] = CPUPipeline,
        **kwargs: object,
    ) -> None:
        super().__init__(**kwargs)
        self.runner = runner or PipelineRunnerAdapter(pipeline_factory=pipeline_factory)
        self.status: PipelineStatus = PipelineStatus.IDLE
        self.last_result: Optional[PipelineResult] = None
        self.last_error: Optional[str] = None
        self._active_worker: Optional[Worker[None]] = None
        self._active_run_id: Optional[int] = None

    def compose(self) -> ComposeResult:
        yield DashboardHeaderBanner(status=self.status, id="header-banner")
        with Horizontal(id="main-layout"):
            yield InputConfigPanel(id="input-panel")
            with Vertical(id="workspace-pane"):
                with Horizontal(id="top-monitors"):
                    yield StageMonitorPanel(id="stage-panel")
                    yield LiveMetricsPanel(id="metrics-panel")
                with Horizontal(id="bottom-monitors"):
                    yield CandidateResultsPanel(id="results-panel")
                    yield ExecutionLogPanel(id="log-panel")
        yield Footer()

    def on_mount(self) -> None:
        self._append_log("GeneWeaver dashboard ready (CPU Execution Mode).", level="INFO")

    def on_unmount(self) -> None:
        if self.runner.is_running:
            self.runner.request_cancel()

    def on_button_pressed(self, event: Button.Pressed) -> None:
        """Route configuration panel button clicks to actions."""
        button_id = event.button.id
        if button_id == "btn-run":
            self.action_run_pipeline()
        elif button_id == "btn-cancel":
            self.action_cancel_pipeline()
        elif button_id == "btn-reset":
            self.action_reset_dashboard()

    def action_focus_panel(self, target: str) -> None:
        """Move keyboard focus cleanly between primary panels."""
        if target == "input":
            self.query_one("#input-fasta", Input).focus()
        elif target == "results":
            self.query_one("#results-table", DataTable).focus()
        elif target == "logs":
            self.query_one("#execution-log", RichLog).focus()

    def action_run_pipeline(self) -> None:
        """Validate form inputs and launch non-blocking pipeline execution."""
        if self.runner.is_running:
            self._append_log("Ignoring duplicate run request while pipeline is running.", level="WARN")
            return

        input_panel = self.query_one("#input-panel", InputConfigPanel)
        self._set_status(PipelineStatus.VALIDATING)

        try:
            config = input_panel.build_input_config()
            errors = config.validate()
        except ValueError as exc:
            errors = [str(exc)]
            config = None  # type: ignore[assignment]

        if errors:
            input_panel.show_validation_errors(errors)
            self._set_status(PipelineStatus.FAILED)
            self.last_error = "; ".join(errors)
            self._append_log(f"Validation failed: {self.last_error}", level="ERROR")
            return

        input_panel.show_validation_errors(())
        self.last_error = None
        self.last_result = None

        try:
            run_id = self.runner.begin_run()
        except PipelineAlreadyRunningError:
            self._append_log("Pipeline run already active.", level="WARN")
            return

        self._active_run_id = run_id
        input_panel.set_running_state(True)
        self._set_status(PipelineStatus.RUNNING)

        self.query_one("#results-panel", CandidateResultsPanel).update_rows(())
        self.query_one("#metrics-panel", LiveMetricsPanel).update_metrics(
            DashboardMetricsSnapshot(peak_memory_mb=get_current_rss_mb())
        )
        self.query_one("#stage-panel", StageMonitorPanel).update_stages(
            map_progress_to_stages(
                "Validating input configuration and sequences...",
                0.0,
                overall_status=PipelineStatus.RUNNING,
            ),
            "Starting CPU pipeline...",
            0.0,
        )
        self._append_log(
            f"Run #{run_id} started: FASTA='{sanitize_log_message(config.fasta_path, 120)}', "
            f"guide_len={len(config.guide_sequence.strip())}, nuclease={config.nuclease}, "
            f"max_mm={config.max_mismatches}, scoring={config.scoring_model}.",
            level="INFO",
        )

        self._active_worker = self._execute_pipeline_worker(config, run_id)

    def action_cancel_pipeline(self) -> None:
        """Request safe cooperative cancellation of the running pipeline."""
        if self.runner.request_cancel():
            self._append_log(
                "Cancellation requested; waiting for active step to halt safely...",
                level="WARN",
            )
        else:
            self._append_log("No active pipeline execution to cancel.", level="INFO")

    def action_reset_dashboard(self) -> None:
        """Reset panels and inputs back to IDLE state when not running."""
        if self.runner.is_running:
            self._append_log("Cannot reset dashboard while pipeline execution is active.", level="WARN")
            return

        self.query_one("#input-panel", InputConfigPanel).reset_fields()
        self.query_one("#results-panel", CandidateResultsPanel).update_rows(())
        self.query_one("#stage-panel", StageMonitorPanel).update_stages(
            create_initial_stages(),
            "Ready to run CPUPipeline.",
            0.0,
        )
        self.query_one("#metrics-panel", LiveMetricsPanel).update_metrics(
            DashboardMetricsSnapshot(peak_memory_mb=get_current_rss_mb())
        )
        self.query_one("#log-panel", ExecutionLogPanel).clear_logs()
        self.last_result = None
        self.last_error = None
        self._set_status(PipelineStatus.IDLE)
        self._append_log("Dashboard reset to IDLE.", level="INFO")

    def action_quit_app(self) -> None:
        """Cancel any active run and exit the Textual application."""
        if self.runner.is_running:
            self.runner.request_cancel()
        self.app.exit()

    @work(thread=True, exclusive=False)
    def _execute_pipeline_worker(self, input_config: DashboardInputConfig, run_id: int) -> None:
        """Background thread worker calling CPUPipeline via PipelineRunnerAdapter."""

        def _emit_progress(event: PipelineProgressEvent) -> None:
            try:
                self.app.call_from_thread(self._handle_progress_event, event)
            except RuntimeError:
                pass

        completion = self.runner.execute_run(
            input_config,
            on_progress=_emit_progress,
            run_id=run_id,
        )
        try:
            self.app.call_from_thread(self._handle_completion_event, completion)
        except RuntimeError:
            pass

    def _handle_progress_event(self, event: PipelineProgressEvent) -> None:
        """Apply a progress callback snapshot on the main UI thread."""
        if self._active_run_id != event.run_id or self.status != PipelineStatus.RUNNING:
            return

        self.query_one("#stage-panel", StageMonitorPanel).update_stages(
            event.stages,
            event.message,
            event.percent,
        )
        self.query_one("#metrics-panel", LiveMetricsPanel).update_metrics(
            DashboardMetricsSnapshot(
                elapsed_seconds=event.elapsed_seconds,
                peak_memory_mb=event.rss_mb,
                progress_percent=event.percent,
            )
        )
        self._append_log(f"[{event.percent:5.1f}%] {event.message}", level="INFO")

    def _handle_completion_event(self, event: PipelineCompletionEvent) -> None:
        """Apply terminal state, metrics, and candidate table rows on the main UI thread."""
        if self._active_run_id != event.run_id:
            return

        input_panel = self.query_one("#input-panel", InputConfigPanel)
        input_panel.set_running_state(False)
        self._active_worker = None

        self._set_status(event.status)
        stage_panel = self.query_one("#stage-panel", StageMonitorPanel)

        if event.status == PipelineStatus.COMPLETED and event.metrics is not None:
            self.last_result = event.result
            self.last_error = None
            stage_panel.update_stages(
                event.stages,
                "Pipeline execution complete.",
                100.0,
            )
            self.query_one("#metrics-panel", LiveMetricsPanel).update_metrics(event.metrics)
            self.query_one("#results-panel", CandidateResultsPanel).update_rows(event.candidate_rows)
            self._append_log(
                f"Run #{event.run_id} completed in {event.elapsed_seconds:.3f}s: "
                f"{len(event.candidate_rows):,} candidate(s) retained.",
                level="INFO",
            )
            if event.output_paths:
                for out_path in event.output_paths:
                    self._append_log(f"Exported artifact: {out_path}", level="INFO")
            else:
                self._append_log(
                    "No CSV/JSON/Manifest files written (export options disabled).",
                    level="WARN",
                )

        elif event.status == PipelineStatus.CANCELLED:
            self.last_result = None
            self.last_error = event.error_message
            stage_panel.update_stages(
                event.stages,
                event.error_message or "Pipeline cancelled.",
                0.0,
            )
            self._append_log(
                f"Run #{event.run_id} cancelled after {event.elapsed_seconds:.3f}s.",
                level="WARN",
            )

        else:
            self.last_result = event.result
            self.last_error = event.error_message or "Pipeline execution failed."
            if event.metrics is not None:
                self.query_one("#metrics-panel", LiveMetricsPanel).update_metrics(event.metrics)
            if event.candidate_rows:
                self.query_one("#results-panel", CandidateResultsPanel).update_rows(event.candidate_rows)
            for out_path in event.output_paths:
                self._append_log(f"Exported partial artifact: {out_path}", level="INFO")
            stage_panel.update_stages(
                event.stages,
                self.last_error,
                0.0,
            )
            self._append_log(f"Run #{event.run_id} failed: {self.last_error}", level="ERROR")

    def _set_status(self, status: PipelineStatus) -> None:
        self.status = status
        self.query_one("#header-banner", DashboardHeaderBanner).set_status(status)

    def _append_log(self, message: str, level: str = "INFO") -> None:
        log_panel = self.query_one("#log-panel", ExecutionLogPanel)
        log_panel.append_entry(LogEntry.create(sanitize_log_message(message), level=level))
