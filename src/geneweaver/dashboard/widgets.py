"""Reusable Textual widgets for the GeneWeaver CRISPR alignment dashboard."""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence

from rich.text import Text
from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.widgets import Button, DataTable, Input, ProgressBar, RichLog, Select, Static, Switch

from geneweaver import __version__

from .dashboard_models import (
    CandidateRow,
    DashboardInputConfig,
    DashboardMetricsSnapshot,
    LogEntry,
    PipelineStatus,
    StageState,
    StageStatus,
    create_initial_stages,
    format_optional_float,
    format_optional_int,
    get_current_rss_mb,
)

STATUS_COLORS: Dict[str, str] = {
    PipelineStatus.IDLE.value: "bright_black",
    PipelineStatus.VALIDATING.value: "yellow",
    PipelineStatus.RUNNING.value: "cyan",
    PipelineStatus.COMPLETED.value: "green",
    PipelineStatus.FAILED.value: "red",
    PipelineStatus.CANCELLED.value: "magenta",
    StageStatus.IDLE.value: "bright_black",
    StageStatus.RUNNING.value: "cyan",
    StageStatus.COMPLETED.value: "green",
    StageStatus.FAILED.value: "red",
    StageStatus.CANCELLED.value: "magenta",
}


class DashboardHeaderBanner(Static):
    """Top status banner identifying the engine, version, CPU mode, and pipeline state."""

    def __init__(self, status: PipelineStatus = PipelineStatus.IDLE, **kwargs: object) -> None:
        super().__init__(**kwargs)
        self._status = status

    def on_mount(self) -> None:
        self.set_status(self._status)

    def set_status(self, status: PipelineStatus) -> None:
        """Update the displayed pipeline status badge cleanly."""
        self._status = status
        color = STATUS_COLORS.get(status.value, "white")
        banner = Text()
        banner.append("GENEWEAVER", style="bold cyan")
        banner.append("  |  ", style="bright_black")
        banner.append("CRISPR ALIGNMENT ENGINE", style="bold white")
        banner.append("  |  ", style="bright_black")
        banner.append(f"v{__version__}", style="green")
        banner.append("  |  ", style="bright_black")
        banner.append("CPU Execution Mode", style="yellow")
        banner.append("  |  Status: ", style="white")
        banner.append(f"[{status.value}]", style=f"bold {color}")
        self.update(banner)


class InputConfigPanel(Vertical):
    """Left-pane configuration panel for FASTA input, guide sequence, and search options."""

    def compose(self) -> ComposeResult:
        yield Static("INPUT & SEARCH PARAMETERS", classes="panel-title")

        with VerticalScroll(id="input-fields-scroll"):
            yield Static("FASTA File Path (.fa/.fasta/.fna/.gz)", classes="field-label")
            yield Input(
                placeholder="Enter FASTA path (e.g. data/raw/sample.fa)",
                id="input-fasta",
            )

            yield Static("sgRNA Guide Sequence (20 nt or 23 nt)", classes="field-label")
            yield Input(
                placeholder="e.g. GAGTCCGAGCAGAAGAAGAA",
                id="input-guide",
            )

            yield Static("Nuclease", classes="field-label")
            yield Select(
                [("SpCas9", "SpCas9"), ("Cas9", "Cas9")],
                value="SpCas9",
                allow_blank=False,
                id="select-nuclease",
            )

            yield Static("Scoring Model", classes="field-label")
            yield Select(
                [
                    ("Hsu-Zhang", "hsu_zhang"),
                    ("Experimental Positional", "experimental_positional"),
                ],
                value="hsu_zhang",
                allow_blank=False,
                id="select-scoring",
            )

            with Horizontal(classes="two-col-row"):
                with Vertical(classes="col-left"):
                    yield Static("Max Mismatches (0-20)", classes="field-label")
                    yield Input(value="4", id="input-max-mm")
                with Vertical(classes="col-right"):
                    yield Static("Max Seed Mismatches", classes="field-label")
                    yield Input(value="2", placeholder="blank = None", id="input-seed-mm")

            with Horizontal(classes="switch-row"):
                yield Static("Canonical PAM Only (NGG)", classes="switch-label")
                yield Switch(value=False, id="switch-canonical-pam")

            with Horizontal(classes="switch-row"):
                yield Static("Search Reverse Strand", classes="switch-label")
                yield Switch(value=True, id="switch-reverse-strand")

            yield Static("Output Directory", classes="field-label")
            yield Input(
                value="outputs",
                placeholder="Folder for CSV / JSON / Manifest",
                id="input-output-dir",
            )

            with Horizontal(classes="switch-row"):
                yield Static("Export CSV", classes="switch-label")
                yield Switch(value=True, id="switch-export-csv")

            with Horizontal(classes="switch-row"):
                yield Static("Export JSON", classes="switch-label")
                yield Switch(value=True, id="switch-export-json")

            with Horizontal(classes="switch-row"):
                yield Static("Export Run Manifest", classes="switch-label")
                yield Switch(value=False, id="switch-export-manifest")

        yield Static("", id="validation-error", classes="error-banner")

        with Horizontal(classes="button-row"):
            yield Button("Run Pipeline", variant="success", id="btn-run")
            yield Button("Cancel", variant="error", id="btn-cancel", disabled=True)
            yield Button("Reset", variant="default", id="btn-reset")

    def build_input_config(self) -> DashboardInputConfig:
        """Read widget values and build a DashboardInputConfig (raises ValueError on bad int)."""
        fasta_path = self.query_one("#input-fasta", Input).value
        guide_sequence = self.query_one("#input-guide", Input).value
        nuclease_val = self.query_one("#select-nuclease", Select).value
        scoring_val = self.query_one("#select-scoring", Select).value
        max_mm_raw = self.query_one("#input-max-mm", Input).value.strip()
        seed_mm_raw = self.query_one("#input-seed-mm", Input).value.strip()

        try:
            max_mismatches = int(max_mm_raw)
        except ValueError as exc:
            raise ValueError(f"Max mismatches must be an integer, got '{max_mm_raw}'.") from exc

        max_seed_mismatches: Optional[int]
        if seed_mm_raw == "":
            max_seed_mismatches = None
        else:
            try:
                max_seed_mismatches = int(seed_mm_raw)
            except ValueError as exc:
                raise ValueError(
                    f"Max seed mismatches must be an integer or blank, got '{seed_mm_raw}'."
                ) from exc

        return DashboardInputConfig(
            fasta_path=fasta_path,
            guide_sequence=guide_sequence,
            nuclease=str(nuclease_val),
            max_mismatches=max_mismatches,
            max_seed_mismatches=max_seed_mismatches,
            canonical_pam_only=self.query_one("#switch-canonical-pam", Switch).value,
            search_reverse_strand=self.query_one("#switch-reverse-strand", Switch).value,
            scoring_model=str(scoring_val),
            output_dir=self.query_one("#input-output-dir", Input).value.strip() or None,
            export_csv=self.query_one("#switch-export-csv", Switch).value,
            export_json=self.query_one("#switch-export-json", Switch).value,
            export_manifest=self.query_one("#switch-export-manifest", Switch).value,
        )

    def show_validation_errors(self, errors: Sequence[str]) -> None:
        """Display validation issues inline in the configuration panel."""
        banner = self.query_one("#validation-error", Static)
        if not errors:
            banner.update("")
        else:
            banner.update("Validation Error: " + " | ".join(errors))

    def set_running_state(self, running: bool) -> None:
        """Enable/disable run and cancel controls safely."""
        self.query_one("#btn-run", Button).disabled = running
        self.query_one("#btn-cancel", Button).disabled = not running
        self.query_one("#btn-reset", Button).disabled = running

    def reset_fields(self) -> None:
        """Reset all editable configuration fields back to safe defaults."""
        self.query_one("#input-fasta", Input).value = ""
        self.query_one("#input-guide", Input).value = ""
        self.query_one("#select-nuclease", Select).value = "SpCas9"
        self.query_one("#select-scoring", Select).value = "hsu_zhang"
        self.query_one("#input-max-mm", Input).value = "4"
        self.query_one("#input-seed-mm", Input).value = "2"
        self.query_one("#switch-canonical-pam", Switch).value = False
        self.query_one("#switch-reverse-strand", Switch).value = True
        self.query_one("#input-output-dir", Input).value = "outputs"
        self.query_one("#switch-export-csv", Switch).value = True
        self.query_one("#switch-export-json", Switch).value = True
        self.query_one("#switch-export-manifest", Switch).value = False
        self.show_validation_errors(())


class StageMonitorPanel(Vertical):
    """Middle-pane widget displaying honest stage states derived from CPUPipeline callbacks."""

    def compose(self) -> ComposeResult:
        yield Static("PIPELINE STAGE MONITOR", classes="panel-title")
        yield Static("Ready to run CPUPipeline.", id="progress-status-label")
        yield ProgressBar(total=100.0, show_eta=False, id="pipeline-progress")
        yield Static("", id="stage-list-display")

    def on_mount(self) -> None:
        self.update_stages(create_initial_stages(), "Ready to run CPUPipeline.", 0.0)

    def update_stages(
        self,
        stages: Sequence[StageState],
        status_message: str,
        percent: float,
    ) -> None:
        """Refresh stage list rendering and overall pipeline callback progress bar."""
        self.query_one("#progress-status-label", Static).update(
            f"[{percent:5.1f}%] {status_message}"
        )
        bar = self.query_one("#pipeline-progress", ProgressBar)
        bar.update(progress=max(0.0, min(100.0, percent)))

        text = Text()
        for idx, stage in enumerate(stages, start=1):
            color = STATUS_COLORS.get(stage.status.value, "white")
            badge = f"[{stage.status.value:9s}]"
            text.append(f"{idx}. {stage.label:<26} ", style="bold white")
            text.append(badge, style=f"bold {color}")
            if stage.detail:
                text.append(f"  {stage.detail}", style="dim")
            if idx < len(stages):
                text.append("\n")
        self.query_one("#stage-list-display", Static).update(text)


class LiveMetricsPanel(Vertical):
    """Right/middle metrics panel rendering real PipelineStatistics and RSS memory."""

    def compose(self) -> ComposeResult:
        yield Static("LIVE EXECUTION METRICS", classes="panel-title")
        yield Static("", id="metrics-display")

    def on_mount(self) -> None:
        rss_now = get_current_rss_mb()
        self.update_metrics(DashboardMetricsSnapshot(peak_memory_mb=rss_now))

    def update_metrics(self, metrics: DashboardMetricsSnapshot) -> None:
        """Render current metrics snapshot, showing 'N/A' for unavailable numbers."""
        if metrics.mismatch_distribution:
            mm_summary = " | ".join(
                f"{mm}mm:{cnt:,}"
                for mm, cnt in sorted(metrics.mismatch_distribution.items())
            )
        else:
            mm_summary = "N/A"

        lines = [
            f"Records Processed   : {format_optional_int(metrics.total_records)}",
            f"Chunks Processed    : {format_optional_int(metrics.total_chunks)}",
            f"Base Pairs Scanned  : {format_optional_int(metrics.total_base_pairs)}",
            f"Windows Evaluated   : {format_optional_int(metrics.total_windows_evaluated)}",
            f"Raw Candidates      : {format_optional_int(metrics.raw_candidates_detected)}",
            f"PAM-Compatible      : {format_optional_int(metrics.pam_compatible_candidates)}",
            f"Scored / Retained   : {format_optional_int(metrics.total_scored_candidates)} / "
            f"{format_optional_int(metrics.retained_candidates)}",
            f"On-Target / Off-Tgt : {format_optional_int(metrics.on_target_candidates)} / "
            f"{format_optional_int(metrics.off_target_candidates)}",
            f"Avg Seed Mismatches : {format_optional_float(metrics.avg_seed_mismatches, 2)}",
            f"Elapsed Time        : {format_optional_float(metrics.elapsed_seconds, 3, ' s')}",
            f"Process / Peak RSS  : {format_optional_float(metrics.peak_memory_mb, 2, ' MB')}",
            f"Mismatch Breakdown  : {mm_summary}",
        ]
        self.query_one("#metrics-display", Static).update("\n".join(lines))


class CandidateResultsPanel(Vertical):
    """Bottom-left scrollable candidate results DataTable."""

    COLUMNS = (
        "Rank",
        "Chr",
        "Start",
        "End",
        "Strand",
        "Target Sequence",
        "PAM",
        "MM",
        "Seed MM",
        "Score",
        "Type",
        "Valid PAM",
    )

    def compose(self) -> ComposeResult:
        with Horizontal(classes="results-header"):
            yield Static("CANDIDATE RESULTS", classes="panel-title")
            yield Static("0 candidates", id="results-summary")
        yield DataTable(id="results-table", cursor_type="row", zebra_stripes=True)

    def on_mount(self) -> None:
        table = self.query_one("#results-table", DataTable)
        table.add_columns(*self.COLUMNS)

    def update_rows(self, rows: Sequence[CandidateRow]) -> None:
        """Populate candidate DataTable with ranked ScoredCandidateHit rows."""
        table = self.query_one("#results-table", DataTable)
        table.clear(columns=False)
        for row in rows:
            table.add_row(
                str(row.rank),
                row.chromosome,
                f"{row.start:,}",
                f"{row.end:,}",
                row.strand,
                row.target_sequence,
                row.pam_sequence,
                str(row.mismatches),
                str(row.seed_mismatches),
                f"{row.score:.4f}",
                row.site_type,
                "Yes" if row.is_valid_pam else "No",
            )
        summary = self.query_one("#results-summary", Static)
        summary.update(f"{len(rows):,} candidate(s)")


class ExecutionLogPanel(Vertical):
    """Bottom-right scrollable execution log panel."""

    MAX_STORED_LINES = 500

    def __init__(self, **kwargs: object) -> None:
        super().__init__(**kwargs)
        self.log_lines: List[str] = []

    def compose(self) -> ComposeResult:
        yield Static("EXECUTION LOG", classes="panel-title")
        yield RichLog(id="execution-log", highlight=False, markup=False, auto_scroll=True)

    def append_entry(self, entry: LogEntry) -> None:
        """Append a sanitized timestamped log line."""
        line = f"[{entry.timestamp}] [{entry.level:<5}] {entry.message}"
        self.log_lines.append(line)
        if len(self.log_lines) > self.MAX_STORED_LINES:
            self.log_lines = self.log_lines[-self.MAX_STORED_LINES :]
        rich_log = self.query_one("#execution-log", RichLog)
        rich_log.write(line)

    def clear_logs(self) -> None:
        """Clear displayed execution logs."""
        self.log_lines.clear()
        self.query_one("#execution-log", RichLog).clear()
