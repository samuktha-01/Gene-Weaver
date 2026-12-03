"""Textual Application entry point for the GeneWeaver CRISPR alignment dashboard."""

from __future__ import annotations

import argparse
from typing import Callable, Optional, Sequence

from textual.app import App

from geneweaver import __version__
from geneweaver.pipeline.cpu_pipeline import CPUPipeline

from .pipeline_worker import PipelineRunnerAdapter
from .screens import DashboardScreen


DASHBOARD_CSS = """
Screen {
    background: $surface;
    color: $text;
    layout: vertical;
}

#header-banner {
    height: 3;
    content-align: left middle;
    padding: 0 2;
    background: $boost;
    border-bottom: solid $primary;
}

#main-layout {
    height: 1fr;
    width: 100%;
}

#input-panel {
    width: 34%;
    min-width: 40;
    max-width: 56;
    height: 1fr;
    padding: 1 2;
    border-right: solid $primary-darken-2;
    background: $panel;
}

#input-fields-scroll {
    height: 1fr;
    width: 100%;
    scrollbar-gutter: stable;
}

#input-fields-scroll Input,
#input-fields-scroll Select {
    width: 100%;
}

#input-fields-scroll Select > SelectOverlay {
    width: 100%;
    min-width: 32;
}

#workspace-pane {
    width: 1fr;
    height: 1fr;
    layout: vertical;
}

#top-monitors {
    height: auto;
    min-height: 14;
    max-height: 18;
    width: 100%;
    border-bottom: solid $primary-darken-2;
}

#stage-panel {
    width: 1fr;
    height: auto;
    padding: 1 2;
    border-right: solid $primary-darken-2;
}

#metrics-panel {
    width: 1fr;
    height: auto;
    padding: 1 2;
}

#bottom-monitors {
    height: 1fr;
    width: 100%;
}

#results-panel {
    width: 2fr;
    height: 100%;
    padding: 1 2;
    border-right: solid $primary-darken-2;
}

#log-panel {
    width: 1fr;
    height: 100%;
    padding: 1 2;
}

.panel-title {
    text-style: bold;
    color: $accent;
    margin-bottom: 1;
}

.field-label {
    margin-top: 1;
    color: $text-muted;
    width: 100%;
}

.two-col-row {
    width: 100%;
    height: auto;
    margin-top: 1;
}

.col-left {
    width: 1fr;
    height: auto;
    margin-right: 1;
}

.col-right {
    width: 1fr;
    height: auto;
}

.switch-row {
    width: 100%;
    height: 3;
    align: left middle;
    margin-top: 1;
}

.switch-label {
    width: 1fr;
    content-align: left middle;
}

.button-row {
    width: 100%;
    height: auto;
    margin-top: 1;
}

.button-row Button {
    min-width: 0;
    margin-right: 1;
}

.button-row #btn-run {
    width: auto;
    min-width: 14;
}

.button-row #btn-cancel {
    width: 1fr;
    min-width: 8;
}

.button-row #btn-reset {
    width: 1fr;
    min-width: 7;
    margin-right: 0;
}

.error-banner {
    color: $error;
    text-style: bold;
    margin-top: 1;
    height: auto;
}

.results-header {
    height: 2;
    width: 100%;
}

#results-summary {
    dock: right;
    color: $success;
    text-style: bold;
}

#results-table {
    height: 1fr;
}

#execution-log {
    height: 1fr;
    border: round $primary-darken-2;
    background: $surface-darken-1;
}

#progress-status-label {
    margin-bottom: 1;
}

#pipeline-progress {
    margin-bottom: 1;
}
"""


class GeneWeaverApp(App[None]):
    """GeneWeaver interactive Textual terminal dashboard."""

    TITLE = "GeneWeaver CRISPR Alignment Engine"
    SUB_TITLE = f"v{__version__} | CPU Execution Mode"
    CSS = DASHBOARD_CSS

    def __init__(
        self,
        runner: Optional[PipelineRunnerAdapter] = None,
        pipeline_factory: Callable[[], CPUPipeline] = CPUPipeline,
        **kwargs: object,
    ) -> None:
        super().__init__(**kwargs)
        self._runner = runner
        self._pipeline_factory = pipeline_factory

    def on_mount(self) -> None:
        self.push_screen(
            DashboardScreen(
                runner=self._runner,
                pipeline_factory=self._pipeline_factory,
            )
        )

    @property
    def dashboard_screen(self) -> DashboardScreen:
        """Return the active DashboardScreen instance."""
        screen = self.screen
        if not isinstance(screen, DashboardScreen):
            raise RuntimeError("Active screen is not a DashboardScreen.")
        return screen


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Console entry point for launching the GeneWeaver Textual dashboard."""
    parser = argparse.ArgumentParser(
        prog="geneweaver",
        description="Launch the GeneWeaver CRISPR Alignment Engine Textual dashboard.",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )
    parser.parse_args(list(argv) if argv is not None else None)

    app = GeneWeaverApp()
    app.run()
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
