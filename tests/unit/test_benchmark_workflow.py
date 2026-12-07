"""Unit tests for benchmark profiles, timeouts, cancellation, PID locking, and checkpointing."""

from __future__ import annotations

import os
from pathlib import Path
import time

import pytest

from benchmarks.cli import main as bench_cli_main
from benchmarks.cpu_benchmark import (
    BenchmarkProcessLock,
    CPUBenchmarkRunner,
    MultiGuideBenchmarkRunner,
)
from benchmarks.models import (
    BENCHMARK_PROFILES,
    BenchmarkAlreadyRunningError,
    BenchmarkProfile,
    BenchmarkProgressSnapshot,
    BenchmarkStatus,
)
from benchmarks.synthetic_generator import SyntheticGenomicGenerator


def _make_tiny_fasta(tmp_path: Path, length_bp: int = 8_000) -> Path:
    fasta_path = tmp_path / "bench_tiny.fa"
    SyntheticGenomicGenerator.create_benchmark_fasta(
        output_path=fasta_path,
        length_bp=length_bp,
        guide_spacer="GCTTATCCAGTCTGCTACGC",
        seed=42,
        header_identifier="chr_tiny",
    )
    return fasta_path


def test_benchmark_profiles_and_full_opt_in_guard(tmp_path: Path) -> None:
    assert BENCHMARK_PROFILES[BenchmarkProfile.QUICK].num_guides == 5
    assert BENCHMARK_PROFILES[BenchmarkProfile.STANDARD].num_guides == 20
    assert BENCHMARK_PROFILES[BenchmarkProfile.FULL].num_guides == 108
    assert BENCHMARK_PROFILES[BenchmarkProfile.FULL].requires_explicit_opt_in is True

    fasta_path = _make_tiny_fasta(tmp_path)
    runner = CPUBenchmarkRunner()

    with pytest.raises(ValueError, match="explicit opt-in"):
        runner.run_benchmark_matrix(
            fasta_path=fasta_path,
            chunk_sizes=(4000,),
            profile=BenchmarkProfile.FULL,
            allow_full=False,
            use_lock=False,
        )

    assert bench_cli_main(["--profile", "full"]) == 1


def test_benchmark_cancellation_and_timeout_never_report_success(tmp_path: Path) -> None:
    fasta_path = _make_tiny_fasta(tmp_path, length_bp=12_000)
    lock_file = tmp_path / "bench.lock"
    out_dir = tmp_path / "out"
    runner = CPUBenchmarkRunner()

    # 1. Cooperative cancellation
    calls = {"n": 0}

    def _cancel_after_two() -> bool:
        calls["n"] += 1
        return calls["n"] >= 2

    cancelled_report = runner.run_benchmark_matrix(
        fasta_path=fasta_path,
        chunk_sizes=(3000, 6000),
        mismatch_thresholds=(3,),
        iterations=1,
        warmup_runs=0,
        profile=BenchmarkProfile.QUICK,
        cancel_check=_cancel_after_two,
        output_dir=out_dir,
        lock_path=lock_file,
    )
    assert cancelled_report.status == BenchmarkStatus.CANCELLED
    assert not cancelled_report.is_success
    assert cancelled_report.error_message is not None
    assert not lock_file.exists()  # Lock released cleanly on cancel

    # 2. Timeout enforcement via micro-timeout
    timed_out_report = runner.run_benchmark_matrix(
        fasta_path=fasta_path,
        chunk_sizes=(3000, 6000),
        mismatch_thresholds=(3,),
        iterations=1,
        warmup_runs=0,
        profile=BenchmarkProfile.QUICK,
        timeout_seconds=1e-6,
        output_dir=out_dir,
        lock_path=lock_file,
    )
    assert timed_out_report.status == BenchmarkStatus.TIMEOUT
    assert not timed_out_report.is_success
    assert timed_out_report.error_message is not None
    assert not lock_file.exists()
    assert timed_out_report.report_json_path != cancelled_report.report_json_path

    # CLI returns non-zero exit code 2 on timeout
    exit_code = bench_cli_main(
        [
            "--profile", "quick",
            "--dataset", "custom",
            "--fasta", str(fasta_path),
            "--chunk-sizes", "3000",
            "--timeout", "0.000001",
            "--output-dir", str(out_dir),
            "--no-lock",
        ]
    )
    assert exit_code == 2


def test_benchmark_process_lock_prevents_duplicate_and_reclaims_stale(tmp_path: Path) -> None:
    lock_file = tmp_path / "dup.lock"

    # Active PID lock prevents concurrent run
    lock1 = BenchmarkProcessLock(lock_path=lock_file)
    lock1.acquire()
    try:
        lock2 = BenchmarkProcessLock(lock_path=lock_file)
        with pytest.raises(BenchmarkAlreadyRunningError, match=str(os.getpid())):
            lock2.acquire()
    finally:
        lock1.release()
    assert not lock_file.exists()

    # Stale lock (dead PID) is cleanly reclaimed
    lock_file.write_text("99999999", encoding="utf-8")
    lock3 = BenchmarkProcessLock(lock_path=lock_file)
    with lock3:
        assert int(lock_file.read_text(encoding="utf-8")) == os.getpid()
    assert not lock_file.exists()


def test_multiguide_benchmark_quick_profile_progress_and_checkpoint_resume(tmp_path: Path) -> None:
    fasta_path = _make_tiny_fasta(tmp_path, length_bp=6_000)
    guides = [(f"g{i}", "GCTTATCCAGTCTGCTACGC") for i in range(1, 6)]
    ckpt = tmp_path / "mg_ckpt.jsonl"
    out_dir = tmp_path / "mg_out"
    snapshots: list[BenchmarkProgressSnapshot] = []

    runner = MultiGuideBenchmarkRunner()
    res1 = runner.run(
        fasta_path=fasta_path,
        guide_sequences=guides,
        profile=BenchmarkProfile.QUICK,
        chunk_size=3000,
        checkpoint_path=ckpt,
        resume=True,
        output_dir=out_dir,
        use_lock=False,
        snapshot_callback=snapshots.append,
    )
    assert res1["status"] == BenchmarkStatus.SUCCESS.value
    assert res1["guides_completed"] == 5
    assert len(snapshots) == 5
    assert snapshots[-1].guide_index == 5
    assert ckpt.is_file()
    assert len(ckpt.read_text(encoding="utf-8").strip().splitlines()) == 5

    # Resume with existing checkpoint completes with 0 pending guides and unique report path
    res2 = runner.run(
        fasta_path=fasta_path,
        guide_sequences=guides,
        profile=BenchmarkProfile.QUICK,
        chunk_size=3000,
        checkpoint_path=ckpt,
        resume=True,
        output_dir=out_dir,
        use_lock=False,
    )
    assert res2["status"] == BenchmarkStatus.SUCCESS.value
    assert res2["guides_completed"] == 5
    assert res2["report_json_path"] != res1["report_json_path"]
