"""Reproducible bounded-memory scaling benchmark for GeneWeaver FASTA streaming.

Measures OS process Peak RSS (via psutil), Python peak traced heap (via tracemalloc),
max active sequence buffer size, throughput, and total runtime across increasing
chromosome sizes (e.g., 1 Mbp, 10 Mbp, 25 Mbp, 50 Mbp) using isolated worker processes
so OS RSS high-water marks are uncontaminated by FASTA generation or prior runs.
"""

import argparse
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from typing import Dict, List, Optional, Sequence

import numpy as np

from benchmarks.pipeline_profiler import PipelineProfiler
from benchmarks.synthetic_generator import SyntheticGenomicGenerator
from benchmarks.system_profiler import SystemProfiler
from geneweaver.pipeline.cpu_pipeline import PipelineConfig


DEFAULT_SIZES_MBP = (1, 10, 25, 50)


@dataclass(frozen=True)
class MemoryScalingMeasurement:
    """Single isolated measurement point for sequence-length memory scaling."""

    sequence_size_bp: int
    sequence_size_mbp: float
    chunk_size_bp: int
    halo_size_bp: int
    max_mismatches: int
    total_chunks: int
    retained_candidates: int
    total_execution_s: float
    throughput_mbp_per_s: float
    python_peak_memory_mb: float
    process_memory_rss_mb: float
    process_memory_vms_mb: float
    max_sequence_buffer_bp: int
    measurement_method: str

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


def generate_streaming_synthetic_fasta(
    output_path: Path,
    length_bp: int,
    guide_spacer: str = "GCTTATCCAGTCTGCTACGC",
    seed: int = 42,
    block_size: int = 1_000_000,
    line_width: int = 80,
) -> Path:
    """Writes a synthetic FASTA chromosome in bounded blocks without full-sequence RAM."""
    if length_bp <= 0:
        raise ValueError(f"length_bp must be positive, got {length_bp}")
    if len(guide_spacer) != 20:
        raise ValueError(f"guide_spacer must be 20 nt, got {len(guide_spacer)}")

    rng = np.random.default_rng(seed)
    bases = SyntheticGenomicGenerator.BASES
    probs = SyntheticGenomicGenerator.BASE_PROBS

    output_path = Path(output_path).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    embed_site = guide_spacer.upper() + "TGG"
    remaining = length_bp
    written = 0
    embedded = False

    with open(output_path, mode="wt", encoding="utf-8") as handle:
        handle.write(f">synthetic_streaming_chr1 length={length_bp}\n")
        while remaining > 0:
            cur_len = min(remaining, block_size)
            indices = rng.choice(4, size=cur_len, p=probs)
            block_arr = bases[indices]

            # Embed one canonical forward on-target site in the first block
            if not embedded and cur_len >= len(embed_site) + 100:
                for offset, ch in enumerate(embed_site):
                    block_arr[100 + offset] = ch
                embedded = True

            block_str = "".join(block_arr)
            for pos in range(0, len(block_str), line_width):
                handle.write(block_str[pos : pos + line_width] + "\n")

            written += cur_len
            remaining -= cur_len

    return output_path


def measure_single_fasta(
    fasta_path: Path,
    sequence_size_bp: int,
    chunk_size_bp: int = 1_000_000,
    halo_size_bp: int = 64,
    max_mismatches: int = 3,
    guide_sequence: str = "GCTTATCCAGTCTGCTACGC",
) -> MemoryScalingMeasurement:
    """Profiles a single FASTA file cleanly using the streaming PipelineProfiler."""
    config = PipelineConfig(
        fasta_path=fasta_path,
        guide_sequence=guide_sequence,
        max_mismatches=max_mismatches,
        chunk_size=chunk_size_bp,
        halo_size=halo_size_bp,
        search_reverse_strand=True,
    )
    profiler = PipelineProfiler()
    run = profiler.profile_run(
        config=config,
        run_id=1,
        is_warmup=False,
        dataset_name=f"mem_scale_{sequence_size_bp // 1_000_000}mbp",
    )
    return MemoryScalingMeasurement(
        sequence_size_bp=sequence_size_bp,
        sequence_size_mbp=round(sequence_size_bp / 1_000_000.0, 2),
        chunk_size_bp=chunk_size_bp,
        halo_size_bp=halo_size_bp,
        max_mismatches=max_mismatches,
        total_chunks=run.counts.total_chunks,
        retained_candidates=run.counts.retained_candidates,
        total_execution_s=round(run.timings.total_execution_s, 4),
        throughput_mbp_per_s=round(run.throughput.mbp_per_second, 2),
        python_peak_memory_mb=round(run.memory.python_peak_memory_mb, 2),
        process_memory_rss_mb=round(run.memory.process_memory_rss_mb, 2),
        process_memory_vms_mb=round(run.memory.process_memory_vms_mb, 2),
        max_sequence_buffer_bp=run.memory.max_sequence_buffer_bp,
        measurement_method=run.memory.measurement_method,
    )


def run_memory_scaling_benchmark(
    sizes_mbp: Sequence[int] = (1, 10, 25, 50),
    chunk_size_bp: int = 1_000_000,
    halo_size_bp: int = 64,
    max_mismatches: int = 3,
    output_json: Optional[Path] = None,
    isolate_subprocesses: bool = True,
) -> List[MemoryScalingMeasurement]:
    """Runs memory-scaling benchmark across chromosome sizes."""
    measurements: List[MemoryScalingMeasurement] = []
    project_root = Path(__file__).resolve().parent.parent

    with tempfile.TemporaryDirectory(prefix="gw_mem_bench_") as tmpdir:
        tmp_path = Path(tmpdir)
        for size_mbp in sizes_mbp:
            size_bp = int(size_mbp * 1_000_000)
            fasta_path = tmp_path / f"synth_{size_mbp}mbp.fasta"
            generate_streaming_synthetic_fasta(fasta_path, length_bp=size_bp)

            if isolate_subprocesses:
                cmd = [
                    sys.executable,
                    "-m",
                    "benchmarks.memory_benchmark",
                    "--worker",
                    "--worker-fasta",
                    str(fasta_path),
                    "--worker-size-bp",
                    str(size_bp),
                    "--chunk-size",
                    str(chunk_size_bp),
                    "--halo-size",
                    str(halo_size_bp),
                    "--max-mismatches",
                    str(max_mismatches),
                ]
                worker_env = os.environ.copy()
                src_path = str(project_root / "src")
                existing_pp = worker_env.get("PYTHONPATH", "")
                pp_parts = [p for p in [src_path, str(project_root), existing_pp] if p]
                worker_env["PYTHONPATH"] = os.pathsep.join(pp_parts)
                proc = subprocess.run(
                    cmd,
                    cwd=str(project_root),
                    env=worker_env,
                    capture_output=True,
                    text=True,
                    check=True,
                )
                payload = json.loads(proc.stdout.strip().splitlines()[-1])
                measurements.append(MemoryScalingMeasurement(**payload))
            else:
                measurements.append(
                    measure_single_fasta(
                        fasta_path=fasta_path,
                        sequence_size_bp=size_bp,
                        chunk_size_bp=chunk_size_bp,
                        halo_size_bp=halo_size_bp,
                        max_mismatches=max_mismatches,
                    )
                )

    if output_json is not None:
        out_p = Path(output_json).resolve()
        out_p.parent.mkdir(parents=True, exist_ok=True)
        report = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "environment": SystemProfiler.get_environment_info().to_dict(),
            "chunk_size_bp": chunk_size_bp,
            "halo_size_bp": halo_size_bp,
            "max_mismatches": max_mismatches,
            "isolate_subprocesses": isolate_subprocesses,
            "measurements": [m.to_dict() for m in measurements],
        }
        out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")

    return measurements


def format_memory_table(measurements: Sequence[MemoryScalingMeasurement]) -> str:
    """Formats memory scaling measurements as an ASCII summary table."""
    headers = [
        "Seq Size",
        "Chunk Size",
        "Chunks",
        "Runtime",
        "Throughput",
        "Py Peak Heap",
        "Peak RSS",
        "Max Seq Buf",
        "Hits",
    ]
    rows = [
        [
            f"{m.sequence_size_mbp:.0f} Mbp",
            f"{m.chunk_size_bp:,} bp",
            str(m.total_chunks),
            f"{m.total_execution_s:.3f} s",
            f"{m.throughput_mbp_per_s:.2f} Mbp/s",
            f"{m.python_peak_memory_mb:.2f} MB",
            f"{m.process_memory_rss_mb:.2f} MB",
            f"{m.max_sequence_buffer_bp:,} bp",
            str(m.retained_candidates),
        ]
        for m in measurements
    ]
    widths = [len(h) for h in headers]
    for row in rows:
        for idx, cell in enumerate(row):
            widths[idx] = max(widths[idx], len(cell))
    header_line = " | ".join(h.ljust(widths[i]) for i, h in enumerate(headers))
    sep_line = "-+-".join("-" * w for w in widths)
    body = [
        " | ".join(c.ljust(widths[i]) for i, c in enumerate(row))
        for row in rows
    ]
    return "\n".join([header_line, sep_line] + body)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="GeneWeaver bounded-memory FASTA streaming scaling benchmark"
    )
    parser.add_argument(
        "--sizes-mbp",
        type=int,
        nargs="+",
        default=[1, 10, 25, 50],
        help="Chromosome sizes in Mbp to benchmark (default: 1 10 25 50).",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=1_000_000,
        help="Core chunk size in base pairs (default: 1,000,000).",
    )
    parser.add_argument(
        "--halo-size",
        type=int,
        default=64,
        help="Chunk halo overlap size in base pairs (default: 64).",
    )
    parser.add_argument(
        "--max-mismatches",
        type=int,
        default=3,
        help="Max mismatches for pipeline scan (default: 3).",
    )
    parser.add_argument(
        "--output-json",
        type=str,
        default=None,
        help="Optional output path for JSON benchmark report.",
    )
    parser.add_argument(
        "--no-isolate",
        action="store_true",
        help="Run all sizes inside the current process instead of fresh worker subprocesses.",
    )
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--worker-fasta", type=str, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--worker-size-bp", type=int, default=0, help=argparse.SUPPRESS)

    args = parser.parse_args(argv)

    if args.worker:
        measurement = measure_single_fasta(
            fasta_path=Path(args.worker_fasta),
            sequence_size_bp=args.worker_size_bp,
            chunk_size_bp=args.chunk_size,
            halo_size_bp=args.halo_size,
            max_mismatches=args.max_mismatches,
        )
        print(json.dumps(measurement.to_dict()))
        return 0

    results = run_memory_scaling_benchmark(
        sizes_mbp=args.sizes_mbp,
        chunk_size_bp=args.chunk_size,
        halo_size_bp=args.halo_size,
        max_mismatches=args.max_mismatches,
        output_json=Path(args.output_json) if args.output_json else None,
        isolate_subprocesses=not args.no_isolate,
    )
    print(format_memory_table(results))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
