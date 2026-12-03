"""Async Textual UI tests for GeneWeaverApp and DashboardScreen."""

from __future__ import annotations

import asyncio
from pathlib import Path
import threading
import time
from typing import Callable, Optional

import pytest
from textual.containers import VerticalScroll
from textual.widgets import Button, DataTable, Input, ProgressBar, Select, Static

from geneweaver.dashboard.app import GeneWeaverApp, main
from geneweaver.dashboard.dashboard_models import PipelineStatus
from geneweaver.dashboard.widgets import ExecutionLogPanel


def _write_synthetic_fasta(path: Path) -> Path:
    guide_full = "GAGTCCGAGCAGAAGAAGAAGGG"
    off_target = "GAGTCCGAGCAGAAGAAGCATGG"  # 1 mismatch
    seq = ("A" * 10) + guide_full + ("T" * 20) + off_target + ("C" * 20)
    path.write_text(f">chr_ui\n{seq}\n", encoding="utf-8")
    return path


async def _wait_for_status(
    app: GeneWeaverApp,
    target_statuses: tuple[PipelineStatus, ...],
    timeout_seconds: float = 10.0,
) -> None:
    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        if app.dashboard_screen.status in target_statuses and not app.dashboard_screen.runner.is_running:
            return
        await asyncio.sleep(0.05)
    raise AssertionError(
        f"Timed out waiting for status {target_statuses}; current={app.dashboard_screen.status}"
    )


@pytest.mark.asyncio
async def test_dashboard_initial_layout_and_validation_error() -> None:
    app = GeneWeaverApp()
    async with app.run_test(size=(150, 45)) as pilot:
        await pilot.pause()
        screen = app.dashboard_screen

        assert screen.status == PipelineStatus.IDLE
        banner_text = str(screen.query_one("#header-banner", Static).render())
        assert "GENEWEAVER" in banner_text
        assert "CPU Execution Mode" in banner_text
        assert "IDLE" in banner_text

        metrics_text = str(screen.query_one("#metrics-display", Static).render())
        assert "Records Processed" in metrics_text
        assert "N/A" in metrics_text

        stage_text = str(screen.query_one("#stage-list-display", Static).render())
        assert "FASTA Input Validation" in stage_text
        assert "Candidate Ranker & Export" in stage_text

        # Trigger run without filling required fields
        await pilot.click("#btn-run")
        await pilot.pause()

        assert screen.status == PipelineStatus.FAILED
        err_text = str(screen.query_one("#validation-error", Static).render())
        assert "Validation Error" in err_text


@pytest.mark.asyncio
async def test_dashboard_runs_real_pipeline_and_resets(tmp_path: Path) -> None:
    fasta = _write_synthetic_fasta(tmp_path / "ui_test.fa")
    app = GeneWeaverApp()

    async with app.run_test(size=(150, 45)) as pilot:
        await pilot.pause()
        screen = app.dashboard_screen

        screen.query_one("#input-fasta", Input).value = str(fasta)
        screen.query_one("#input-guide", Input).value = "GAGTCCGAGCAGAAGAAGAA"
        screen.query_one("#input-max-mm", Input).value = "2"
        screen.query_one("#input-seed-mm", Input).value = "2"

        await pilot.click("#btn-run")
        await _wait_for_status(app, (PipelineStatus.COMPLETED, PipelineStatus.FAILED))
        await pilot.pause()

        assert screen.status == PipelineStatus.COMPLETED
        assert screen.last_result is not None
        assert screen.last_error is None

        table = screen.query_one("#results-table", DataTable)
        assert table.row_count >= 2

        summary = str(screen.query_one("#results-summary", Static).render())
        assert "candidate" in summary

        metrics_text = str(screen.query_one("#metrics-display", Static).render())
        assert "Records Processed   : 1" in metrics_text

        bar = screen.query_one("#pipeline-progress", ProgressBar)
        assert bar.progress == pytest.approx(100.0)

        log_panel = screen.query_one("#log-panel", ExecutionLogPanel)
        assert any("completed" in line.lower() for line in log_panel.log_lines)

        # Keyboard focus shortcuts F1 / F2 / F3
        await pilot.press("f2")
        await pilot.pause()
        assert app.focused is table

        # Reset dashboard back to IDLE
        await pilot.click("#btn-reset")
        await pilot.pause()
        assert screen.status == PipelineStatus.IDLE
        assert table.row_count == 0
        assert screen.query_one("#input-fasta", Input).value == ""


@pytest.mark.asyncio
async def test_dashboard_duplicate_run_guard_and_cancellation(tmp_path: Path) -> None:
    fasta = _write_synthetic_fasta(tmp_path / "ui_cancel.fa")
    started_event = threading.Event()
    release_event = threading.Event()

    class _SlowPipeline:
        def run(
            self,
            pipeline_config: object,
            progress_callback: Optional[Callable[[str, float], None]] = None,
        ) -> object:
            if progress_callback is not None:
                progress_callback("Streaming genomic records...", 5.0)
            started_event.set()
            release_event.wait(timeout=5.0)
            if progress_callback is not None:
                progress_callback("Processing record 'chr1'...", 10.0)
            raise AssertionError("Should have cancelled in progress_callback")

    app = GeneWeaverApp(pipeline_factory=_SlowPipeline)  # type: ignore[arg-type]
    async with app.run_test(size=(150, 45)) as pilot:
        await pilot.pause()
        screen = app.dashboard_screen

        screen.query_one("#input-fasta", Input).value = str(fasta)
        screen.query_one("#input-guide", Input).value = "GAGTCCGAGCAGAAGAAGAA"

        await pilot.click("#btn-run")
        deadline = time.monotonic() + 5.0
        while not started_event.is_set() and time.monotonic() < deadline:
            await asyncio.sleep(0.02)
        assert started_event.is_set()
        await pilot.pause()

        assert screen.status == PipelineStatus.RUNNING
        assert screen.query_one("#btn-run", Button).disabled is True
        assert screen.query_one("#btn-cancel", Button).disabled is False

        # Duplicate ctrl+r should be ignored cleanly while running
        await pilot.press("ctrl+r")
        await pilot.pause()
        log_panel = screen.query_one("#log-panel", ExecutionLogPanel)
        assert any("ignoring duplicate run" in line.lower() for line in log_panel.log_lines)

        # Request cancellation and unblock pipeline callback
        await pilot.click("#btn-cancel")
        release_event.set()
        await _wait_for_status(app, (PipelineStatus.CANCELLED, PipelineStatus.FAILED))
        await pilot.pause()

        assert screen.status == PipelineStatus.CANCELLED
        assert screen.query_one("#btn-run", Button).disabled is False
        assert screen.query_one("#btn-cancel", Button).disabled is True


def test_cli_entry_point_version_flag(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc_info:
        main(["--version"])
    assert exc_info.value.code == 0
    captured = capsys.readouterr()
    assert "0.1.0" in captured.out


@pytest.mark.asyncio
@pytest.mark.parametrize("terminal_size", [(110, 35), (150, 45), (180, 50)])
async def test_dashboard_responsive_input_layout_and_dropdown_selection(
    terminal_size: tuple[int, int],
) -> None:
    app = GeneWeaverApp()
    async with app.run_test(size=terminal_size) as pilot:
        await pilot.pause()
        screen = app.dashboard_screen

        fasta_input = screen.query_one("#input-fasta", Input)
        guide_input = screen.query_one("#input-guide", Input)
        nuclease_select = screen.query_one("#select-nuclease", Select)
        scoring_select = screen.query_one("#select-scoring", Select)
        output_input = screen.query_one("#input-output-dir", Input)

        # All primary input controls share identical horizontal origin and width
        expected_x = fasta_input.region.x
        expected_width = fasta_input.region.width
        assert expected_width >= 32
        for widget in (guide_input, nuclease_select, scoring_select, output_input):
            assert widget.region.x == expected_x
            assert widget.region.width == expected_width

        # Scoring dropdown must be wide enough for "Experimental Positional" on a single line
        scoring_select.value = "experimental_positional"
        nuclease_select.value = "Cas9"
        await pilot.pause()
        assert scoring_select.region.height == 3
        assert nuclease_select.region.height == 3

        # Open scoring overlay and verify no clipping/wrapping on its option list
        scoring_select.action_show_overlay()
        await pilot.pause()
        overlay = scoring_select.query_one("SelectOverlay")
        assert overlay.region.width >= 30
        assert overlay.region.right <= screen.region.right

        # Dismiss overlay cleanly
        await pilot.press("escape")
        await pilot.pause()

        # Verify action buttons stay inside visible screen and never overlap
        btn_run = screen.query_one("#btn-run", Button)
        btn_cancel = screen.query_one("#btn-cancel", Button)
        btn_reset = screen.query_one("#btn-reset", Button)
        for btn in (btn_run, btn_cancel, btn_reset):
            assert btn.region in screen.region
            assert btn.region.width >= 7
        assert btn_run.region.right <= btn_cancel.region.x
        assert btn_cancel.region.right <= btn_reset.region.x

        # Verify scrollable container activates when content exceeds height (e.g. 35 rows)
        scroll_area = screen.query_one("#input-fields-scroll", VerticalScroll)
        assert scroll_area.region.height > 0
        if terminal_size[1] <= 35:
            assert scroll_area.max_scroll_y > 0

        # Verify major dashboard panels stay within viewport without horizontal overflow
        for panel_id in ("#input-panel", "#stage-panel", "#metrics-panel", "#results-panel", "#log-panel"):
            panel = screen.query_one(panel_id)
            assert panel.region.width > 0
            assert panel.region.height > 0
            assert panel.region.right <= screen.region.right
            assert panel.region.bottom <= screen.region.bottom


@pytest.mark.asyncio
async def test_dashboard_fasta_populated_guide_empty_shows_only_guide_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fasta = _write_synthetic_fasta(tmp_path / "rel_sample.fa")
    monkeypatch.chdir(tmp_path)

    app = GeneWeaverApp()
    async with app.run_test(size=(150, 45)) as pilot:
        await pilot.pause()
        screen = app.dashboard_screen

        fasta_input = screen.query_one("#input-fasta", Input)
        guide_input = screen.query_one("#input-guide", Input)
        assert fasta_input.value == ""
        assert "Enter FASTA path" in fasta_input.placeholder

        fasta_input.value = r".\rel_sample.fa"
        guide_input.value = ""

        await pilot.click("#btn-run")
        await pilot.pause()

        assert screen.status == PipelineStatus.FAILED
        assert fasta_input.value == r".\rel_sample.fa"
        err_text = str(screen.query_one("#validation-error", Static).render())
        assert "sgRNA guide sequence is required." in err_text
        assert "FASTA" not in err_text


@pytest.mark.asyncio
async def test_dashboard_relative_windows_fasta_and_guide_populated_succeeds(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sub_dir = tmp_path / "genomes"
    sub_dir.mkdir()
    _write_synthetic_fasta(sub_dir / "win_rel.fa")
    monkeypatch.chdir(tmp_path)

    app = GeneWeaverApp()
    async with app.run_test(size=(150, 45)) as pilot:
        await pilot.pause()
        screen = app.dashboard_screen

        screen.query_one("#input-fasta", Input).value = r"genomes\win_rel.fa"
        screen.query_one("#input-guide", Input).value = "GAGTCCGAGCAGAAGAAGAA"

        await pilot.click("#btn-run")
        await _wait_for_status(app, (PipelineStatus.COMPLETED, PipelineStatus.FAILED))
        await pilot.pause()

        assert str(screen.query_one("#validation-error", Static).render()) == ""
        assert screen.last_error is None
        assert screen.status == PipelineStatus.COMPLETED
        assert screen.last_result is not None
        assert len(screen.last_result.hits) >= 2
