"""Reproducible run manifest generator for GeneWeaver pipeline executions.

Provides utilities for computing cryptographic file digests (SHA-256) and
generating deterministic, structured JSON run manifests containing all parameters,
checksums, timing, and output coordinates required to independently audit and
reproduce pipeline runs.
"""

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, Optional, Union

import geneweaver
from geneweaver.scoring.pam_evaluator import NucleaseConfig, PAMLocation, PAMPattern


def compute_file_sha256(file_path: Union[Path, str], buffer_size: int = 65536) -> str:
    """Computes the SHA-256 hexadecimal digest of a file in streaming binary chunks.

    Args:
        file_path: Path to the target file.
        buffer_size: Chunk size in bytes for streaming reads (default: 64 KB).

    Returns:
        64-character lowercase hexadecimal SHA-256 checksum string.

    Raises:
        FileNotFoundError: If the file does not exist.
        IsADirectoryError: If the path is a directory.
    """
    path = Path(file_path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Cannot compute SHA-256: file not found at '{path}'")

    hasher = hashlib.sha256()
    with open(path, "rb") as handle:
        while chunk := handle.read(buffer_size):
            hasher.update(chunk)
    return hasher.hexdigest()


@dataclass(frozen=True)
class RunManifest:
    """Structured reproducible run manifest for a GeneWeaver pipeline execution.

    Attributes:
        project_name: Official project identifier.
        software_version: Software release version string.
        schema_version: Manifest schema specification version.
        execution_backend: Processing engine identifier (e.g. 'CPU').
        pipeline_status: Overall pipeline execution status (e.g. 'SUCCESS').
        start_time_utc: Execution start timestamp in ISO 8601 UTC format.
        end_time_utc: Execution completion timestamp in ISO 8601 UTC format.
        duration_seconds: Measured wall-clock duration in seconds.
        fasta_filename: Base filename of the input reference FASTA.
        fasta_path: Resolved absolute filesystem path to the input FASTA.
        fasta_sha256: Cryptographic SHA-256 hash of the input FASTA file.
        guide_sequence: Guide RNA sequence supplied by the user.
        spacer_sequence: Normalized 20-nt spacer sequence.
        spacer_length: Length of target spacer in nucleotides.
        pam_configuration: Detailed dictionary of nuclease and PAM rules.
        max_mismatches: Maximum total mismatch threshold.
        max_seed_mismatches: Maximum seed mismatch threshold (or None).
        scoring_configuration: Dictionary describing scoring model and cutoffs.
        processing_parameters: Dictionary of chunking and alignment parameters.
        candidates_summary: Dictionary of candidate detection and ranking metrics.
        reference_genome_build: Optional genome assembly build identifier (e.g. 'GRCh38').
        csv_output_path: Optional path to exported CSV results file.
        json_output_path: Optional path to exported JSON results file.
        manifest_output_path: Optional path to exported run manifest JSON file.
    """

    project_name: str
    software_version: str
    schema_version: str
    execution_backend: str
    pipeline_status: str
    start_time_utc: str
    end_time_utc: str
    duration_seconds: float
    fasta_filename: str
    fasta_path: str
    fasta_sha256: str
    guide_sequence: str
    spacer_sequence: str
    spacer_length: int
    pam_configuration: Dict[str, Any]
    max_mismatches: int
    max_seed_mismatches: Optional[int]
    scoring_configuration: Dict[str, Any]
    processing_parameters: Dict[str, Any]
    candidates_summary: Dict[str, Any]
    reference_genome_build: Optional[str] = None
    csv_output_path: Optional[str] = None
    json_output_path: Optional[str] = None
    manifest_output_path: Optional[str] = None

    @classmethod
    def create(
        cls,
        config: Any,
        guide_target: Any,
        nuclease_config: Union[str, NucleaseConfig],
        statistics: Any,
        ranking_result: Any,
        start_time_utc: str,
        end_time_utc: Optional[str] = None,
        duration_seconds: Optional[float] = None,
        status: str = "SUCCESS",
        csv_path: Optional[Union[Path, str]] = None,
        json_path: Optional[Union[Path, str]] = None,
        manifest_path: Optional[Union[Path, str]] = None,
        fasta_sha256: Optional[str] = None,
    ) -> "RunManifest":
        """Constructs a RunManifest dynamically from pipeline execution components.

        Args:
            config: PipelineConfig instance used for execution.
            guide_target: Validated GuideTarget instance.
            nuclease_config: Resolved NucleaseConfig instance.
            statistics: PipelineStatistics telemetry metrics.
            ranking_result: CandidateRankingResult instance.
            start_time_utc: ISO 8601 string of run start time.
            end_time_utc: Optional ISO 8601 string of run end time (defaults to now).
            duration_seconds: Optional wall-clock duration in seconds.
            status: Pipeline completion status (default: 'SUCCESS').
            csv_path: Optional resolved path to exported CSV.
            json_path: Optional resolved path to exported JSON.
            manifest_path: Optional destination path for the manifest file itself.
            fasta_sha256: Optional precomputed SHA-256 hash (computed if omitted).

        Returns:
            Populated RunManifest instance.
        """
        fasta_resolved = Path(config.fasta_path).resolve()
        sha256_digest = fasta_sha256 or compute_file_sha256(fasta_resolved)

        now_iso = end_time_utc or datetime.now(timezone.utc).isoformat()
        elapsed = duration_seconds if duration_seconds is not None else getattr(statistics, "elapsed_seconds", 0.0)

        # Extract nuclease and PAM metadata safely
        if isinstance(nuclease_config, NucleaseConfig):
            pam_loc = (
                nuclease_config.pam_location.value
                if hasattr(nuclease_config.pam_location, "value")
                else str(nuclease_config.pam_location)
            )
            alternate_list = []
            for alt in nuclease_config.alternate_motifs:
                if isinstance(alt, PAMPattern):
                    alternate_list.append({
                        "motif": alt.motif,
                        "cleavage_multiplier": alt.cleavage_multiplier,
                        "name": alt.name,
                    })
                else:
                    alternate_list.append({"motif": str(alt)})

            pam_cfg: Dict[str, Any] = {
                "nuclease_name": nuclease_config.name,
                "canonical_motif": nuclease_config.canonical_motif,
                "pam_location": pam_loc,
                "canonical_pam_length": nuclease_config.pam_length,
                "canonical_pam_only": config.canonical_pam_only,
                "filter_incompatible_pam": config.filter_incompatible_pam,
                "alternate_motifs": alternate_list,
            }
        else:
            pam_cfg = {
                "nuclease_name": str(nuclease_config),
                "canonical_pam_only": config.canonical_pam_only,
                "filter_incompatible_pam": config.filter_incompatible_pam,
            }

        # Scoring configuration
        scoring_cfg: Dict[str, Any] = {
            "model_name": config.scoring_model,
            "min_score": config.min_score,
            "score_threshold_applied": config.min_score is not None,
        }

        # Chunking and processing parameters
        proc_params: Dict[str, Any] = {
            "chunk_size": config.chunk_size,
            "halo_size": config.halo_size,
            "batch_size": config.batch_size,
            "search_reverse_strand": config.search_reverse_strand,
            "top_k": config.top_k,
            "target_chromosome": config.target_chromosome,
            "target_start": config.target_start,
            "target_strand": str(config.target_strand) if config.target_strand else None,
        }

        # Candidate summary counts
        if ranking_result is not None:
            if hasattr(ranking_result, "retained_count"):
                retained = ranking_result.retained_count
            else:
                retained = len(ranking_result)
        else:
            retained = getattr(statistics, "retained_candidates", 0)
        total_eval = getattr(statistics, "total_windows_evaluated", 0)
        total_bp = getattr(statistics, "total_base_pairs", 0)
        on_target = getattr(statistics, "on_target_candidates", 0)
        off_target = getattr(statistics, "off_target_candidates", 0)
        raw_detected = getattr(statistics, "raw_candidates_detected", 0)

        summary: Dict[str, Any] = {
            "total_records_processed": getattr(statistics, "total_records", 0),
            "total_chunks_evaluated": getattr(statistics, "total_chunks", 0),
            "total_base_pairs_scanned": total_bp,
            "sliding_windows_evaluated": total_eval,
            "raw_candidates_detected": raw_detected,
            "retained_candidates": retained,
            "on_target_candidates": on_target,
            "off_target_candidates": off_target,
        }

        ref_build = getattr(config, "reference_genome_build", None)

        return cls(
            project_name="GeneWeaver",
            software_version=getattr(geneweaver, "__version__", "0.1.0"),
            schema_version="1.0.0",
            execution_backend="CPU",
            pipeline_status=status,
            start_time_utc=start_time_utc,
            end_time_utc=now_iso,
            duration_seconds=elapsed,
            fasta_filename=fasta_resolved.name,
            fasta_path=str(fasta_resolved),
            fasta_sha256=sha256_digest,
            guide_sequence=config.guide_sequence,
            spacer_sequence=getattr(guide_target, "spacer", config.guide_sequence[:20]),
            spacer_length=len(getattr(guide_target, "spacer", config.guide_sequence[:20])),
            pam_configuration=pam_cfg,
            max_mismatches=config.max_mismatches,
            max_seed_mismatches=config.max_seed_mismatches,
            scoring_configuration=scoring_cfg,
            processing_parameters=proc_params,
            candidates_summary=summary,
            reference_genome_build=ref_build,
            csv_output_path=str(Path(csv_path).resolve()) if csv_path else None,
            json_output_path=str(Path(json_path).resolve()) if json_path else None,
            manifest_output_path=str(Path(manifest_path).resolve()) if manifest_path else None,
        )

    def to_dict(self) -> Dict[str, Any]:
        """Converts the manifest into a structured, JSON-serializable dictionary."""
        return {
            "schema_version": self.schema_version,
            "project": {
                "name": self.project_name,
                "version": self.software_version,
            },
            "pipeline": {
                "name": "GeneWeaver CPU Pipeline",
                "backend": self.execution_backend,
                "status": self.pipeline_status,
            },
            "execution": {
                "start_time_utc": self.start_time_utc,
                "end_time_utc": self.end_time_utc,
                "duration_seconds": round(self.duration_seconds, 4),
            },
            "input": {
                "fasta_filename": self.fasta_filename,
                "fasta_path": self.fasta_path,
                "fasta_sha256": self.fasta_sha256,
                "guide_sequence": self.guide_sequence,
                "spacer_sequence": self.spacer_sequence,
                "spacer_length": self.spacer_length,
                "reference_genome_build": self.reference_genome_build,
            },
            "pam_configuration": self.pam_configuration,
            "scoring": self.scoring_configuration,
            "alignment_parameters": {
                "max_mismatches": self.max_mismatches,
                "max_seed_mismatches": self.max_seed_mismatches,
                **self.processing_parameters,
            },
            "results_summary": self.candidates_summary,
            "outputs": {
                "csv_path": self.csv_output_path,
                "json_path": self.json_output_path,
                "manifest_path": self.manifest_output_path,
            },
        }

    def export_json(self, output_path: Union[Path, str], indent: int = 2) -> Path:
        """Exports the manifest to a formatted JSON file deterministically.

        Uses deterministic key sorting to guarantee identical output serialization
        across platforms and executions for identical input dictionaries.

        Args:
            output_path: Destination file path.
            indent: Indentation spaces for formatting (default: 2).

        Returns:
            Resolved Path object of the generated manifest JSON file.
        """
        out_p = Path(output_path).resolve()
        out_p.parent.mkdir(parents=True, exist_ok=True)

        payload = self.to_dict()
        if payload["outputs"]["manifest_path"] is None:
            payload["outputs"]["manifest_path"] = str(out_p)

        with open(out_p, mode="wt", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=indent, sort_keys=True)

        return out_p
