"""Unit tests for the GeneWeaver dashboard background pipeline worker adapter."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Callable, List, Optional

import pytest

from geneweaver.dashboard.dashboard_models import DashboardInputConfig, PipelineStatus, StageStatus
from geneweaver.dashboard.pipeline_worker import (
    PipelineAlreadyRunningError,
    PipelineProgressEvent,
    PipelineRunnerAdapter,
    sanitize_log_message,
)


def _write_synthetic_fasta(path: Path) -> Path:
    guide_full = "GAGTCCGAGCAGAAGAAGAAGGG"
    off_target = "GAGTCCGAGCAGAAGAAGTATGG"  # 1 mismatch
    seq = ("C" * 15) + guide_full + ("A" * 25) + off_target + ("T" * 15)
    path.write_text(f">chr_worker\n{seq}\n", encoding="utf-8")
    return path


def test_worker_executes_real_cpu_pipeline_and_exports(tmp_path: Path) -> None:
    fasta = _write_synthetic_fasta(tmp_path / "worker.fa")
    out_dir = tmp_path / "out"
    config = DashboardInputConfig(
        fasta_path=str(fasta),
        guide_sequence="GAGTCCGAGCAGAAGAAGAA",
        max_mismatches=2,
        max_seed_mismatches=2,
        output_dir=str(out_dir),
        export_csv=True,
        export_json=True,
        export_manifest=True,
    )

    events: List[PipelineProgressEvent] = []
    adapter = PipelineRunnerAdapter()
    completion = adapter.execute_run(config, on_progress=events.append)

    assert not adapter.is_running
    assert completion.status == PipelineStatus.COMPLETED
    assert completion.metrics is not None
    assert completion.metrics.total_records == 1
    assert completion.metrics.on_target_candidates == 1
    assert len(completion.candidate_rows) >= 2
    assert len(completion.output_paths) == 3
    for path_str in completion.output_paths:
        assert Path(path_str).exists()

    assert events[0].percent == 0.0
    assert events[-1].percent == 100.0
    assert all(st.status == StageStatus.COMPLETED for st in completion.stages)

    # Verify exported CSV & JSON content matches PipelineResult statistics and ranked hits
    csv_path = completion.result.csv_path
    json_path = completion.result.json_path
    assert csv_path is not None and csv_path.is_file()
    assert json_path is not None and json_path.is_file()

    with open(csv_path, mode="rt", encoding="utf-8", newline="") as handle:
        csv_rows = list(csv.DictReader(handle))
    assert len(csv_rows) == completion.result.statistics.retained_candidates == len(completion.candidate_rows)

    json_payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert json_payload["metadata"]["guide_sequence"] == "GAGTCCGAGCAGAAGAAGAA"
    assert json_payload["statistics"]["total_scored_candidates"] == completion.result.statistics.total_scored_candidates
    assert json_payload["statistics"]["retained_candidates"] == completion.result.statistics.retained_candidates
    assert len(json_payload["results"]) == len(completion.candidate_rows)


def test_worker_repeated_runs_do_not_overwrite_previous_results(tmp_path: Path) -> None:
    fasta = _write_synthetic_fasta(tmp_path / "repeat.fa")
    out_dir = tmp_path / "out"
    config = DashboardInputConfig(
        fasta_path=str(fasta),
        guide_sequence="GAGTCCGAGCAGAAGAAGAA",
        max_mismatches=2,
        max_seed_mismatches=2,
        output_dir=str(out_dir),
        export_csv=True,
        export_json=True,
    )

    adapter = PipelineRunnerAdapter()
    first = adapter.execute_run(config)
    second = adapter.execute_run(config)

    assert first.status == PipelineStatus.COMPLETED
    assert second.status == PipelineStatus.COMPLETED
    assert set(first.output_paths).isdisjoint(set(second.output_paths))
    csv_files = sorted(out_dir.glob("*.csv"))
    json_files = sorted(out_dir.glob("*.json"))
    assert len(csv_files) == 2
    assert len(json_files) == 2


def test_worker_reports_failure_when_requested_export_file_missing(tmp_path: Path) -> None:
    from geneweaver.pipeline.cpu_pipeline import CPUPipeline, PipelineConfig

    fasta = _write_synthetic_fasta(tmp_path / "missing_export.fa")
    out_dir = tmp_path / "out"
    config = DashboardInputConfig(
        fasta_path=str(fasta),
        guide_sequence="GAGTCCGAGCAGAAGAAGAA",
        output_dir=str(out_dir),
        export_csv=True,
        export_json=True,
    )

    # Real pipeline computes result, but simulate missing output file persistence
    real_result = CPUPipeline().run(
        PipelineConfig(fasta_path=fasta, guide_sequence="GAGTCCGAGCAGAAGAAGAA")
    )

    class _NoFileExportPipeline:
        def run(
            self,
            pipeline_config: object,
            progress_callback: Optional[Callable[[str, float], None]] = None,
        ) -> object:
            return real_result  # csv_path=None, json_path=None despite requested exports

    adapter = PipelineRunnerAdapter(pipeline_factory=_NoFileExportPipeline)  # type: ignore[arg-type]
    completion = adapter.execute_run(config)

    assert completion.status == PipelineStatus.FAILED
    assert completion.output_paths == ()
    assert len(completion.export_errors) == 2
    assert completion.error_message is not None
    assert "CSV export requested" in completion.error_message
    assert "JSON export requested" in completion.error_message


def test_worker_prevents_duplicate_concurrent_runs() -> None:
    adapter = PipelineRunnerAdapter()
    run_id = adapter.begin_run()
    assert run_id == 1
    assert adapter.is_running
    with pytest.raises(PipelineAlreadyRunningError):
        adapter.begin_run()


def test_worker_cancellation_stops_cleanly_without_orphans(tmp_path: Path) -> None:
    fasta = _write_synthetic_fasta(tmp_path / "cancel.fa")
    config = DashboardInputConfig(
        fasta_path=str(fasta),
        guide_sequence="GAGTCCGAGCAGAAGAAGAA",
    )

    adapter = PipelineRunnerAdapter()
    observed_events: List[PipelineProgressEvent] = []

    def _on_progress(event: PipelineProgressEvent) -> None:
        observed_events.append(event)
        if event.percent >= 5.0:
            adapter.request_cancel()

    completion = adapter.execute_run(config, on_progress=_on_progress)

    assert not adapter.is_running
    assert completion.status == PipelineStatus.CANCELLED
    assert completion.result is None
    assert any(st.status == StageStatus.CANCELLED for st in completion.stages)


def test_worker_handles_pipeline_exceptions_cleanly(tmp_path: Path) -> None:
    fasta = _write_synthetic_fasta(tmp_path / "fail.fa")
    config = DashboardInputConfig(
        fasta_path=str(fasta),
        guide_sequence="GAGTCCGAGCAGAAGAAGAA",
    )

    class _ExplodingPipeline:
        def run(
            self,
            pipeline_config: object,
            progress_callback: Optional[Callable[[str, float], None]] = None,
        ) -> object:
            if progress_callback is not None:
                progress_callback("Streaming genomic records...", 5.0)
            raise RuntimeError("Simulated I/O failure")

    adapter = PipelineRunnerAdapter(pipeline_factory=_ExplodingPipeline)  # type: ignore[arg-type]
    completion = adapter.execute_run(config)

    assert not adapter.is_running
    assert completion.status == PipelineStatus.FAILED
    assert completion.error_message is not None
    assert "Simulated I/O failure" in completion.error_message
    assert any(st.status == StageStatus.FAILED for st in completion.stages)


def test_sanitize_log_message_flattens_and_bounds() -> None:
    raw = "Line1\nLine2\r\n" + ("A" * 500)
    sanitized = sanitize_log_message(raw, max_length=60)
    assert "\n" not in sanitized
    assert "\r" not in sanitized
    assert len(sanitized) == 60
    assert sanitized.endswith("...")
