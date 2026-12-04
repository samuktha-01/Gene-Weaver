"""Unit tests for GeneWeaver dashboard data models, validation, and stage mapping."""

from __future__ import annotations

from pathlib import Path

import pytest

from geneweaver.dashboard.dashboard_models import (
    DashboardInputConfig,
    DashboardMetricsSnapshot,
    PIPELINE_STAGES,
    PROJECT_ROOT,
    PipelineStatus,
    StageStatus,
    build_candidate_rows,
    create_initial_stages,
    format_optional_float,
    format_optional_int,
    map_progress_to_stages,
    resolve_fasta_input_path,
)
from geneweaver.pipeline.cpu_pipeline import CPUPipeline, PipelineConfig


def _write_synthetic_fasta(path: Path) -> Path:
    # Target protospacer + AGG PAM at 1-based positions 11..33, plus a 1-mm off-target with TGG PAM
    guide_full = "GAGTCCGAGCAGAAGAAGAAGGG"
    off_target = "GAGTCCGAGCAGAAGAAGCATGG"  # 1 mismatch + TGG
    seq = ("A" * 10) + guide_full + ("T" * 20) + off_target + ("C" * 20)
    path.write_text(f">chr_test\n{seq}\n", encoding="utf-8")
    return path


def test_dashboard_input_config_validates_and_converts(tmp_path: Path) -> None:
    fasta = _write_synthetic_fasta(tmp_path / "sample.fa")
    out_dir = tmp_path / "exports"

    cfg = DashboardInputConfig(
        fasta_path=str(fasta),
        guide_sequence="gagtccgagcagaagaagaa",
        nuclease="SpCas9",
        max_mismatches=4,
        max_seed_mismatches=2,
        canonical_pam_only=False,
        search_reverse_strand=True,
        scoring_model="hsu_zhang",
        output_dir=str(out_dir),
        export_csv=True,
        export_json=True,
        export_manifest=True,
    )

    assert cfg.validate() == []
    pipeline_cfg = cfg.to_pipeline_config()
    assert pipeline_cfg.fasta_path == fasta
    assert pipeline_cfg.guide_sequence == "GAGTCCGAGCAGAAGAAGAA"
    assert pipeline_cfg.output_csv is not None
    assert pipeline_cfg.output_json is not None
    assert pipeline_cfg.output_manifest is not None
    assert pipeline_cfg.output_csv.parent == out_dir.resolve()
    assert pipeline_cfg.output_json.parent == out_dir.resolve()
    assert pipeline_cfg.output_manifest.parent == out_dir.resolve()
    assert pipeline_cfg.output_csv.name.endswith(".csv")
    assert pipeline_cfg.output_json.name.endswith(".json")
    assert pipeline_cfg.output_manifest.name.endswith("_manifest.json")
    assert "GAGTCCGAGC" in pipeline_cfg.output_csv.name

    # Repeated conversions generate unique filenames so prior runs are never overwritten
    second_cfg = cfg.to_pipeline_config()
    assert second_cfg.output_csv != pipeline_cfg.output_csv
    assert second_cfg.output_json != pipeline_cfg.output_json
    assert second_cfg.output_manifest != pipeline_cfg.output_manifest


def test_dashboard_input_config_rejects_invalid_fields(tmp_path: Path) -> None:
    missing_fasta = tmp_path / "missing.fa"
    bad_cfg = DashboardInputConfig(
        fasta_path=str(missing_fasta),
        guide_sequence="ACGTN",
        nuclease="FakeCas",
        max_mismatches=25,
        max_seed_mismatches=30,
        scoring_model="unknown_model",
        export_csv=True,
        output_dir=None,
    )
    errors = bad_cfg.validate()
    assert len(errors) >= 6
    with pytest.raises(ValueError):
        bad_cfg.to_pipeline_config()


def test_dashboard_input_config_rejects_ambiguous_guide_bases(tmp_path: Path) -> None:
    fasta = _write_synthetic_fasta(tmp_path / "sample.fa")
    bad_guide = DashboardInputConfig(
        fasta_path=str(fasta),
        guide_sequence="GAGTCCGAGCAGAAGAAGAN",
    )
    errors = bad_guide.validate()
    assert any("unsupported bases" in err.lower() for err in errors)


def test_map_progress_to_stages_honest_transitions() -> None:
    idle_stages = create_initial_stages()
    assert len(idle_stages) == len(PIPELINE_STAGES) == 8
    assert all(st.status == StageStatus.IDLE for st in idle_stages)

    val_stages = map_progress_to_stages("Validating input configuration...", 0.0, PipelineStatus.RUNNING)
    assert val_stages[0].status == StageStatus.RUNNING
    assert all(st.status == StageStatus.IDLE for st in val_stages[1:])

    stream_stages = map_progress_to_stages("Streaming genomic records...", 5.0, PipelineStatus.RUNNING)
    assert stream_stages[0].status == StageStatus.COMPLETED
    assert stream_stages[1].status == StageStatus.RUNNING

    proc_stages = map_progress_to_stages("Processing record 'chr1'...", 10.0, PipelineStatus.RUNNING)
    assert proc_stages[0].status == StageStatus.COMPLETED
    assert all(st.status == StageStatus.RUNNING for st in proc_stages[1:7])
    assert proc_stages[7].status == StageStatus.IDLE

    rank_stages = map_progress_to_stages("Ranking 4 accumulated candidate hits...", 85.0, PipelineStatus.RUNNING)
    assert all(st.status == StageStatus.COMPLETED for st in rank_stages[:7])
    assert rank_stages[7].status == StageStatus.RUNNING

    done_stages = map_progress_to_stages("Pipeline execution complete.", 100.0, PipelineStatus.COMPLETED)
    assert all(st.status == StageStatus.COMPLETED for st in done_stages)

    failed_stages = map_progress_to_stages("Processing record 'chr1'...", 10.0, PipelineStatus.FAILED)
    assert failed_stages[0].status == StageStatus.COMPLETED
    assert any(st.status == StageStatus.FAILED for st in failed_stages[1:7])

    cancelled_stages = map_progress_to_stages("Ranking 4 accumulated candidate hits...", 85.0, PipelineStatus.CANCELLED)
    assert all(st.status == StageStatus.COMPLETED for st in cancelled_stages[:7])
    assert cancelled_stages[7].status == StageStatus.CANCELLED


def test_metrics_and_candidate_rows_from_real_pipeline_result(tmp_path: Path) -> None:
    fasta = _write_synthetic_fasta(tmp_path / "sample.fa")
    result = CPUPipeline().run(
        PipelineConfig(
            fasta_path=fasta,
            guide_sequence="GAGTCCGAGCAGAAGAAGAA",
            max_mismatches=2,
            max_seed_mismatches=2,
        )
    )
    snapshot = DashboardMetricsSnapshot.from_pipeline_result(result)
    assert snapshot.total_records == 1
    assert snapshot.total_scored_candidates == len(result.hits)
    assert snapshot.on_target_candidates == 1
    assert snapshot.off_target_candidates == len(result.hits) - 1
    assert snapshot.avg_seed_mismatches is not None
    assert snapshot.elapsed_seconds == result.statistics.elapsed_seconds

    rows = build_candidate_rows(result.hits)
    assert len(rows) == len(result.hits)
    assert rows[0].rank == 1
    assert rows[0].chromosome == "chr_test"
    assert rows[0].start == 11
    assert rows[0].end == 30
    assert rows[0].pam_sequence == "GGG"
    assert rows[0].site_type == "ON_TARGET"


def test_optional_formatters_render_na() -> None:
    assert format_optional_int(None) == "N/A"
    assert format_optional_int(1234) == "1,234"
    assert format_optional_float(None) == "N/A"
    assert format_optional_float(12.3456, 2, " MB") == "12.35 MB"


def test_fasta_populated_guide_empty_reports_only_guide_error(tmp_path: Path) -> None:
    fasta = _write_synthetic_fasta(tmp_path / "sample.fa")
    cfg = DashboardInputConfig(
        fasta_path=str(fasta),
        guide_sequence="",
    )
    errors = cfg.validate()
    assert errors == ["sgRNA guide sequence is required."]


def test_relative_windows_fasta_path_resolves_from_project_root(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sub_dir = tmp_path / "nested" / "sub"
    sub_dir.mkdir(parents=True)
    fasta = _write_synthetic_fasta(sub_dir / "sample.fa")
    other_cwd = tmp_path / "elsewhere"
    other_cwd.mkdir()
    monkeypatch.chdir(other_cwd)

    resolved = resolve_fasta_input_path(r'"nested\sub\sample.fa"', project_root=tmp_path)
    assert resolved == fasta.resolve()

    repo_rel = Path("data/raw/GRCh38/chr1_region.fasta.fa")
    if (PROJECT_ROOT / repo_rel).exists():
        cfg = DashboardInputConfig(
            fasta_path=r"data\raw\GRCh38\chr1_region.fasta.fa",
            guide_sequence="GAGTCCGAGCAGAAGAAGAA",
        )
        assert cfg.validate() == []
        assert cfg.to_pipeline_config().fasta_path == (PROJECT_ROOT / repo_rel).resolve()
