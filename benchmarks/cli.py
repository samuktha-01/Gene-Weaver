"""Command-line interface (CLI) for the GeneWeaver CPU performance benchmarking suite.

Provides terminal entry points for running automated benchmarks across synthetic datasets
and real GRCh38 genomic regions, measuring stage timings, memory, and throughput,
verifying candidate correctness across chunk sizes, and exporting CSV/JSON reports.
"""

import argparse
import logging
from pathlib import Path
import sys
import tempfile
from typing import List, Optional

from benchmarks.cpu_benchmark import (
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
from benchmarks.system_profiler import SystemProfiler


def parse_arguments(args: Optional[List[str]] = None) -> argparse.Namespace:
    """Parses command-line options for CPU benchmarking."""
    parser = argparse.ArgumentParser(
        prog="geneweaver-benchmark",
        description="GeneWeaver CPU Benchmarking Suite: Measure throughput, memory, and scalability.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Quick benchmark on small synthetic sequence (100k bp)
  python -m benchmarks.cli --dataset synthetic_small --iterations 3

  # Benchmark on medium synthetic sequence (1M bp) across multiple chunk sizes
  python -m benchmarks.cli --dataset synthetic_medium --chunk-sizes 100000 250000 500000 1000000

  # Benchmark on real GRCh38 chromosome 1 region
  python -m benchmarks.cli --dataset real_chr1 --chunk-sizes 1000000 5000000 10000000 --iterations 2
        """,
    )

    parser.add_argument(
        "--profile",
        type=str,
        default=BenchmarkProfile.QUICK.value,
        choices=[p.value for p in BenchmarkProfile],
        help="Benchmark profile preset: quick (5 guides/small), standard (20 guides/medium), full (explicit --allow-full required).",
    )
    parser.add_argument(
        "--allow-full",
        action="store_true",
        help="Explicit opt-in required to execute the FULL benchmark profile.",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=None,
        help="Optional timeout in seconds (defaults to the active profile timeout).",
    )
    parser.add_argument(
        "--progress-interval",
        type=float,
        default=2.0,
        help="Minimum interval in seconds between periodic progress reports (default: 2.0).",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Optional JSONL checkpoint file for safe benchmark resumption.",
    )
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Archive existing checkpoint and start a fresh benchmark run.",
    )
    parser.add_argument(
        "--no-lock",
        action="store_true",
        help="Disable the duplicate-process PID lock guard.",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default=None,
        choices=["synthetic_small", "synthetic_medium", "real_chr1", "custom"],
        help="Dataset profile to benchmark (defaults to the selected --profile preset).",
    )
    parser.add_argument(
        "--fasta",
        type=str,
        default=None,
        help="Path to custom FASTA file (required if --dataset custom).",
    )
    parser.add_argument(
        "--guide",
        "-g",
        type=str,
        default="GCTTATCCAGTCTGCTACGC",
        help="CRISPR guide RNA sequence (default: 'GCTTATCCAGTCTGCTACGC').",
    )
    parser.add_argument(
        "--chunk-sizes",
        type=int,
        nargs="+",
        default=None,
        help="Sequence of chunk core sizes in base pairs to evaluate.",
    )
    parser.add_argument(
        "--mismatch-thresholds",
        type=int,
        nargs="+",
        default=None,
        help="Sequence of maximum mismatch thresholds to evaluate (e.g. 2 3 4).",
    )
    parser.add_argument(
        "--iterations",
        type=int,
        default=None,
        help="Number of timed benchmark repetitions per configuration.",
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=None,
        help="Number of untimed warm-up iterations.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=100_000,
        help="Sliding-window matrix evaluation batch size (default: 100,000).",
    )
    parser.add_argument(
        "--single-strand",
        action="store_true",
        help="Search forward strand only (default searches both strands).",
    )
    parser.add_argument(
        "--synthetic-size",
        type=int,
        default=None,
        help="Custom base-pair length for synthetic dataset generation.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs",
        help="Directory to save exported benchmark CSV and JSON reports (default: 'outputs').",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducible synthetic sequence generation (default: 42).",
    )
    parser.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        help="Enable detailed diagnostic logging output.",
    )

    return parser.parse_args(args)


def main(args: Optional[List[str]] = None) -> int:
    """Main execution routine for the benchmarking CLI."""
    parsed = parse_arguments(args)
    profile_enum = BenchmarkProfile(parsed.profile)
    profile_spec = BENCHMARK_PROFILES[profile_enum]

    if profile_enum == BenchmarkProfile.FULL and not parsed.allow_full:
        print(
            "[ERROR] FULL benchmark profile requires explicit opt-in (--allow-full).",
            file=sys.stderr,
        )
        return 1

    dataset_name_arg = parsed.dataset or profile_spec.dataset
    chunk_sizes_arg = parsed.chunk_sizes or list(profile_spec.chunk_sizes)
    mismatch_arg = parsed.mismatch_thresholds or list(profile_spec.mismatch_thresholds)
    iterations_arg = parsed.iterations if parsed.iterations is not None else profile_spec.iterations
    warmup_arg = parsed.warmup if parsed.warmup is not None else profile_spec.warmup_runs
    timeout_arg = parsed.timeout if parsed.timeout is not None else profile_spec.default_timeout_seconds

    log_level = logging.DEBUG if parsed.verbose else logging.INFO
    logging.basicConfig(
        level=log_level,
        format="[%(asctime)s] %(levelname)s: %(message)s",
        datefmt="%H:%M:%S",
    )

    env = SystemProfiler.get_environment_info()

    print("=" * 80)
    print("  GeneWeaver CPU Pipeline Performance & Scalability Benchmarking Suite")
    print("=" * 80)
    print(f" Profile:        {profile_enum.value.upper()} (timeout={timeout_arg:.1f}s)")
    print(f" Platform:       {env.os_system} {env.os_release} ({env.os_machine})")
    print(f" Python:         {env.python_version} ({env.python_compiler})")
    print(f" Processor:      {env.processor}")
    print(f" CPU Cores:      {env.cpu_count_logical} logical" + (f", {env.cpu_count_physical} physical" if env.cpu_count_physical else ""))
    print(f" Total RAM:      {env.total_ram_gb:.1f} GB" if env.total_ram_gb > 0 else " Total RAM:      Unknown")
    print(f" NumPy Version:  {env.numpy_version}")
    print("-" * 80)
    print(f" Dataset Target: {dataset_name_arg}")
    print(f" Guide Sequence: {parsed.guide}")
    print(f" Chunk Sizes:    {', '.join(f'{sz:,} bp' for sz in chunk_sizes_arg)}")
    print(f" Mismatch Thresh:{', '.join(str(m) for m in mismatch_arg)}")
    print(f" Iterations:     {iterations_arg} measured (+ {warmup_arg} warm-up)")
    print(f" Strand Search:  {'Forward strand only' if parsed.single_strand else 'Dual-strand (+ and -)'}")
    print("=" * 80)
    print()

    # Resolve dataset path
    temp_dir_obj = None
    target_fasta: Path
    dataset_tag = dataset_name_arg

    if dataset_name_arg == "synthetic_small":
        size = parsed.synthetic_size or 100_000
        temp_dir_obj = tempfile.TemporaryDirectory(prefix="gw_bench_")
        target_fasta = Path(temp_dir_obj.name) / "synthetic_small.fa"
        print(f"Generating deterministic synthetic dataset ({size:,} bp, seed={parsed.seed})...")
        SyntheticGenomicGenerator.create_benchmark_fasta(
            output_path=target_fasta,
            length_bp=size,
            guide_spacer=parsed.guide[:20],
            seed=parsed.seed,
            header_identifier="synthetic_small_chr",
        )
        dataset_tag = f"synthetic_{size//1000}k"

    elif dataset_name_arg == "synthetic_medium":
        size = parsed.synthetic_size or 1_000_000
        temp_dir_obj = tempfile.TemporaryDirectory(prefix="gw_bench_")
        target_fasta = Path(temp_dir_obj.name) / "synthetic_medium.fa"
        print(f"Generating deterministic synthetic dataset ({size:,} bp, seed={parsed.seed})...")
        SyntheticGenomicGenerator.create_benchmark_fasta(
            output_path=target_fasta,
            length_bp=size,
            guide_spacer=parsed.guide[:20],
            seed=parsed.seed,
            header_identifier="synthetic_medium_chr",
        )
        dataset_tag = f"synthetic_{size//1000}k"

    elif dataset_name_arg == "real_chr1":
        candidate_paths = [
            Path("data/raw/GRCh38/chr1_region.fasta.fa"),
            Path("Gene-Weaver/data/raw/GRCh38/chr1_region.fasta.fa"),
        ]
        target_fasta = None
        for p in candidate_paths:
            if p.exists():
                target_fasta = p.resolve()
                break
        if target_fasta is None:
            print("[ERROR] Real reference dataset 'data/raw/GRCh38/chr1_region.fasta.fa' not found.", file=sys.stderr)
            return 1
        dataset_tag = "chr1_region"

    elif dataset_name_arg == "custom":
        if not parsed.fasta:
            print("[ERROR] --fasta path must be specified when using --dataset custom", file=sys.stderr)
            return 1
        target_fasta = Path(parsed.fasta).resolve()
        if not target_fasta.exists():
            print(f"[ERROR] Custom FASTA file '{target_fasta}' does not exist.", file=sys.stderr)
            return 1
        dataset_tag = target_fasta.stem

    runner = CPUBenchmarkRunner()

    def progress_callback(msg: str) -> None:
        print(f"  {msg}", flush=True)

    def snapshot_callback(snap: BenchmarkProgressSnapshot) -> None:
        print(
            f"  [PROGRESS] guide={snap.guide_id} ({snap.guide_index}/{snap.total_guides}) "
            f"chrom={snap.chromosome} candidates={snap.processed_candidates:,} "
            f"elapsed={snap.elapsed_seconds:.2f}s rss={snap.rss_mb:.1f}MB py_mem={snap.python_memory_mb:.1f}MB",
            flush=True,
        )

    print("Executing benchmark matrix...\n")
    try:
        report = runner.run_benchmark_matrix(
            fasta_path=target_fasta,
            guide_sequence=parsed.guide,
            chunk_sizes=chunk_sizes_arg,
            mismatch_thresholds=mismatch_arg,
            iterations=iterations_arg,
            warmup_runs=warmup_arg,
            batch_size=parsed.batch_size,
            search_reverse_strand=not parsed.single_strand,
            dataset_name=dataset_tag,
            output_dir=parsed.output_dir,
            progress_callback=progress_callback,
            profile=profile_enum,
            allow_full=parsed.allow_full,
            timeout_seconds=timeout_arg,
            snapshot_callback=snapshot_callback,
            progress_interval_seconds=parsed.progress_interval,
            use_lock=not parsed.no_lock,
            checkpoint_path=parsed.checkpoint,
            resume=not parsed.no_resume,
        )
    except BenchmarkAlreadyRunningError as exc:
        print(f"\n[LOCKED] {exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"\n[ERROR] Benchmark execution failed: {exc}", file=sys.stderr)
        if parsed.verbose:
            import traceback
            traceback.print_exc()
        return 1
    finally:
        if temp_dir_obj:
            try:
                temp_dir_obj.cleanup()
            except Exception:
                pass

    if report.status == BenchmarkStatus.TIMEOUT:
        print(f"\n[TIMEOUT] {report.error_message}", file=sys.stderr)
        return 2
    if report.status == BenchmarkStatus.CANCELLED:
        print(f"\n[CANCELLED] {report.error_message}", file=sys.stderr)
        return 130
    if report.status != BenchmarkStatus.SUCCESS:
        print(f"\n[FAILED] {report.error_message}", file=sys.stderr)
        return 1

    print()
    print("=" * 80)
    print(f"  Benchmark Summary Results: {report.benchmark_title}")
    print("=" * 80)
    print(CPUBenchmarkRunner.format_summary_table(report))
    print("=" * 80)
    print()

    # Detailed stage breakdown for each aggregated configuration
    print("Granular Stage Timing Breakdown (Median Values):")
    print("-" * 80)
    for agg in report.aggregated_results:
        print(
            f" Chunk Size: {agg.chunk_size:,} bp (MM: {agg.max_mismatches}) | "
            f"Total: {agg.total_execution_stats.median:.3f} s ({agg.throughput_mbp_stats.median:.2f} Mbp/s)\n"
            f"   - Forward Alignment: {agg.forward_alignment_stats.median:.4f} s\n"
            f"   - Reverse Alignment: {agg.reverse_alignment_stats.median:.4f} s\n"
            f"   - PAM Validation:    {agg.pam_validation_stats.median:.4f} s\n"
            f"   - Mismatch Scoring:  {agg.scoring_stats.median:.4f} s\n"
            f"   - Peak Python RAM:   {agg.python_peak_memory_mb:.2f} MB\n"
            f"   - Process RSS RAM:   {agg.process_memory_rss_mb:.2f} MB\n"
            f"   - Correctness Check: {'PASSED (' + agg.correctness_notes + ')' if agg.correctness_verified else 'FAILED: ' + agg.correctness_notes}"
        )
        print()

    if parsed.output_dir:
        print(f"[OK] Benchmark CSV & JSON reports saved in: {Path(parsed.output_dir).resolve()}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
