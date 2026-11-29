"""Unit tests for the GeneWeaver reproducible run manifest feature.

Validates SHA-256 file checksum calculation, manifest data structure,
deterministic JSON serialization, safe handling of optional metadata,
CPU pipeline integration, failed pipeline protection, and CLI integration.
"""

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import pytest

import geneweaver
from geneweaver.alignment.models import GuideTarget, Strand
from geneweaver.genomic_parser.exceptions import InvalidSequenceError
from geneweaver.pipeline.cli import main, parse_arguments
from geneweaver.pipeline.cpu_pipeline import CPUPipeline, PipelineConfig, PipelineResult, PipelineStatistics
from geneweaver.result_manager.manifest import RunManifest, compute_file_sha256
from geneweaver.scoring.candidate_ranker import CandidateRankingResult
from geneweaver.scoring.pam_evaluator import SPCAS9


@pytest.fixture
def sample_fasta(tmp_path: Path) -> Path:
    """Creates a sample FASTA file for manifest testing."""
    fasta_file = tmp_path / "test_manifest_reference.fa"
    content = (
        ">ref|NC_000001.11| Homo sapiens chromosome 1, GRCh38\n"
        "AAAAAAAAAAAAAAAAAAAA"  # 20 A's
        "GAGTCCGAGCAGAAGAAGAACGG"  # target site + PAM
        "TTTTTTTTTTTTTTTTTTTT\n"  # 20 T's
    )
    fasta_file.write_text(content, encoding="utf-8")
    return fasta_file


class TestFileSHA256:
    """Tests for cryptographic SHA-256 calculation."""

    def test_compute_file_sha256_known_vector(self, tmp_path: Path):
        """Verifies SHA-256 against known cryptographic hash."""
        test_file = tmp_path / "known.txt"
        content = b"ACGT-GENEWEAVER-CRISPR-TEST"
        test_file.write_bytes(content)

        expected_hash = hashlib.sha256(content).hexdigest()
        computed_hash = compute_file_sha256(test_file)

        assert computed_hash == expected_hash
        assert len(computed_hash) == 64
        assert computed_hash == computed_hash.lower()

    def test_compute_file_sha256_streaming_large_chunks(self, tmp_path: Path):
        """Verifies streaming chunks produce identical hash regardless of buffer size."""
        test_file = tmp_path / "streaming.bin"
        data = b"GATTACA" * 10000  # 70,000 bytes
        test_file.write_bytes(data)

        hash_small_buf = compute_file_sha256(test_file, buffer_size=128)
        hash_large_buf = compute_file_sha256(test_file, buffer_size=32768)
        expected_hash = hashlib.sha256(data).hexdigest()

        assert hash_small_buf == expected_hash
        assert hash_large_buf == expected_hash

    def test_compute_file_sha256_single_byte_mutation_changes_hash(self, tmp_path: Path):
        """Demonstrates strict cryptographic avalanche effect on single nucleotide mutation."""
        file_a = tmp_path / "genome_a.fa"
        file_b = tmp_path / "genome_b.fa"

        file_a.write_text(">seq\nACGTACGT\n", encoding="utf-8")
        file_b.write_text(">seq\nACGTACGA\n", encoding="utf-8")  # T -> A mutation

        hash_a = compute_file_sha256(file_a)
        hash_b = compute_file_sha256(file_b)

        assert hash_a != hash_b

    def test_compute_file_sha256_nonexistent_file_raises_error(self, tmp_path: Path):
        """Nonexistent file raises FileNotFoundError."""
        with pytest.raises(FileNotFoundError, match="not found"):
            compute_file_sha256(tmp_path / "nonexistent.fa")


class TestRunManifestDataModel:
    """Tests RunManifest construction, fields, and deterministic JSON export."""

    def test_run_manifest_contains_all_required_fields(self, sample_fasta: Path, tmp_path: Path):
        """Validates all required fields per specification."""
        guide = GuideTarget.from_string("GAGTCCGAGCAGAAGAAGAAAGG")
        config = PipelineConfig(
            fasta_path=sample_fasta,
            guide_sequence="GAGTCCGAGCAGAAGAAGAA",
            max_mismatches=4,
            max_seed_mismatches=2,
            chunk_size=1_000_000,
            halo_size=22,
            batch_size=50_000,
            search_reverse_strand=True,
            scoring_model="hsu_zhang",
            reference_genome_build="GRCh38",
            output_csv=tmp_path / "hits.csv",
            output_json=tmp_path / "report.json",
            output_manifest=tmp_path / "run_manifest.json",
        )
        stats = PipelineStatistics(
            total_records=1,
            total_chunks=1,
            total_base_pairs=63,
            total_windows_evaluated=40,
            raw_candidates_detected=1,
            retained_candidates=1,
            on_target_candidates=1,
            off_target_candidates=0,
            elapsed_seconds=0.4521,
            peak_memory_mb=12.5,
        )
        ranking_result = CandidateRankingResult(
            hits=(),
            total_candidates=1,
            retained_count=1,
            scoring_model="hsu_zhang",
        )

        manifest = RunManifest.create(
            config=config,
            guide_target=guide,
            nuclease_config=SPCAS9,
            statistics=stats,
            ranking_result=ranking_result,
            start_time_utc="2026-11-29T20:00:00.000000Z",
            end_time_utc="2026-11-29T20:00:00.452100Z",
            duration_seconds=0.4521,
            status="SUCCESS",
            csv_path=config.output_csv,
            json_path=config.output_json,
            manifest_path=config.output_manifest,
        )

        m_dict = manifest.to_dict()

        # Project and version
        assert m_dict["project"]["name"] == "GeneWeaver"
        assert m_dict["project"]["version"] == geneweaver.__version__

        # Pipeline backend and status
        assert m_dict["pipeline"]["backend"] == "CPU"
        assert m_dict["pipeline"]["status"] == "SUCCESS"

        # Timing
        assert m_dict["execution"]["start_time_utc"] == "2026-11-29T20:00:00.000000Z"
        assert m_dict["execution"]["end_time_utc"] == "2026-11-29T20:00:00.452100Z"
        assert m_dict["execution"]["duration_seconds"] == 0.4521

        # Input FASTA metadata and checksum
        assert m_dict["input"]["fasta_filename"] == "test_manifest_reference.fa"
        assert m_dict["input"]["fasta_sha256"] == compute_file_sha256(sample_fasta)
        assert m_dict["input"]["guide_sequence"] == "GAGTCCGAGCAGAAGAAGAA"
        assert m_dict["input"]["spacer_sequence"] == "GAGTCCGAGCAGAAGAAGAA"
        assert m_dict["input"]["spacer_length"] == 20
        assert m_dict["input"]["reference_genome_build"] == "GRCh38"

        # PAM configuration
        assert m_dict["pam_configuration"]["nuclease_name"] == "SpCas9"
        assert m_dict["pam_configuration"]["canonical_motif"] == "NGG"
        assert m_dict["pam_configuration"]["pam_location"] == "3prime"

        # Parameters
        assert m_dict["alignment_parameters"]["max_mismatches"] == 4
        assert m_dict["alignment_parameters"]["max_seed_mismatches"] == 2
        assert m_dict["alignment_parameters"]["chunk_size"] == 1_000_000
        assert m_dict["alignment_parameters"]["halo_size"] == 22
        assert m_dict["alignment_parameters"]["search_reverse_strand"] is True

        # Scoring
        assert m_dict["scoring"]["model_name"] == "hsu_zhang"

        # Results summary
        assert m_dict["results_summary"]["retained_candidates"] == 1

        # Outputs
        assert m_dict["outputs"]["csv_path"] == str(Path(config.output_csv).resolve())
        assert m_dict["outputs"]["json_path"] == str(Path(config.output_json).resolve())
        assert m_dict["outputs"]["manifest_path"] == str(Path(config.output_manifest).resolve())

    def test_manifest_does_not_store_fasta_sequence(self, sample_fasta: Path):
        """Verifies manifest does not leak or embed complete nucleotide sequence data."""
        guide = GuideTarget.from_string("GAGTCCGAGCAGAAGAAGAAAGG")
        config = PipelineConfig(fasta_path=sample_fasta, guide_sequence="GAGTCCGAGCAGAAGAAGAA")
        stats = PipelineStatistics()
        ranking_result = CandidateRankingResult(hits=(), total_candidates=0, retained_count=0, scoring_model="hsu_zhang")

        manifest = RunManifest.create(
            config=config,
            guide_target=guide,
            nuclease_config=SPCAS9,
            statistics=stats,
            ranking_result=ranking_result,
            start_time_utc="2026-11-29T20:00:00Z",
        )
        manifest_json_str = json.dumps(manifest.to_dict())

        # Sequence content from FASTA should not be in the serialized JSON
        assert "AAAAAAAAAAAAAAAAAAAA" not in manifest_json_str
        assert "TTTTTTTTTTTTTTTTTTTT" not in manifest_json_str

    def test_deterministic_json_serialization(self, sample_fasta: Path, tmp_path: Path):
        """Verifies deterministic serialization produces identical bytes across runs."""
        guide = GuideTarget.from_string("GAGTCCGAGCAGAAGAAGAAAGG")
        config = PipelineConfig(
            fasta_path=sample_fasta,
            guide_sequence="GAGTCCGAGCAGAAGAAGAA",
            output_manifest=tmp_path / "run_manifest.json",
        )
        stats = PipelineStatistics()
        ranking_result = CandidateRankingResult(hits=(), total_candidates=0, retained_count=0, scoring_model="hsu_zhang")

        manifest = RunManifest.create(
            config=config,
            guide_target=guide,
            nuclease_config=SPCAS9,
            statistics=stats,
            ranking_result=ranking_result,
            start_time_utc="2026-11-29T20:00:00Z",
            end_time_utc="2026-11-29T20:00:01Z",
            manifest_path=config.output_manifest,
        )

        out1 = tmp_path / "manifest_1.json"
        out2 = tmp_path / "manifest_2.json"

        manifest.export_json(out1)
        manifest.export_json(out2)

        assert out1.read_bytes() == out2.read_bytes()

        # Confirm parseable valid JSON
        with open(out1, mode="rt", encoding="utf-8") as handle:
            loaded = json.load(handle)
        assert loaded["pipeline"]["status"] == "SUCCESS"

    def test_ranking_result_without_len_supports_retained_count(self, sample_fasta: Path):
        """Verifies ranking result with retained_count but no __len__ does not trigger eager evaluation TypeError."""
        class RankingResultWithoutLen:
            def __init__(self, count: int):
                self.retained_count = count

        guide = GuideTarget.from_string("GAGTCCGAGCAGAAGAAGAAAGG")
        config = PipelineConfig(fasta_path=sample_fasta, guide_sequence="GAGTCCGAGCAGAAGAAGAA")
        stats = PipelineStatistics()
        ranking_result = RankingResultWithoutLen(count=42)

        # Confirm the object does NOT implement __len__
        assert not hasattr(ranking_result, "__len__")

        manifest = RunManifest.create(
            config=config,
            guide_target=guide,
            nuclease_config=SPCAS9,
            statistics=stats,
            ranking_result=ranking_result,
            start_time_utc="2026-11-29T20:00:00Z",
        )
        m_dict = manifest.to_dict()
        assert m_dict["results_summary"]["retained_candidates"] == 42


class TestOptionalMetadataHandling:
    """Tests safe handling of omitted or missing optional parameters."""

    def test_omitted_outputs_and_reference_genome_are_safely_null(self, sample_fasta: Path):
        """Omitted outputs and reference genome build safely default to None/null without errors."""
        guide = GuideTarget.from_string("GAGTCCGAGCAGAAGAAGAAAGG")
        config = PipelineConfig(
            fasta_path=sample_fasta,
            guide_sequence="GAGTCCGAGCAGAAGAAGAA",
            output_csv=None,
            output_json=None,
            output_manifest=None,
            reference_genome_build=None,
            top_k=None,
            min_score=None,
        )
        stats = PipelineStatistics()
        ranking_result = CandidateRankingResult(hits=(), total_candidates=0, retained_count=0, scoring_model="hsu_zhang")

        manifest = RunManifest.create(
            config=config,
            guide_target=guide,
            nuclease_config=SPCAS9,
            statistics=stats,
            ranking_result=ranking_result,
            start_time_utc="2026-11-29T20:00:00Z",
        )
        m_dict = manifest.to_dict()

        assert m_dict["input"]["reference_genome_build"] is None
        assert m_dict["outputs"]["csv_path"] is None
        assert m_dict["outputs"]["json_path"] is None
        assert m_dict["outputs"]["manifest_path"] is None
        assert m_dict["scoring"]["min_score"] is None
        assert m_dict["scoring"]["score_threshold_applied"] is False
        assert m_dict["alignment_parameters"]["top_k"] is None


class TestPipelineManifestIntegration:
    """Integration tests verifying CPUPipeline generates and exports manifests."""

    def test_successful_pipeline_generates_manifest_in_memory_and_on_disk(
        self, sample_fasta: Path, tmp_path: Path
    ):
        """Full pipeline execution generates result.manifest in memory and on disk."""
        manifest_file = tmp_path / "output_run_manifest.json"
        csv_file = tmp_path / "candidates.csv"
        json_file = tmp_path / "candidates.json"

        config = PipelineConfig(
            fasta_path=sample_fasta,
            guide_sequence="GAGTCCGAGCAGAAGAAGAA",
            reference_genome_build="GRCh38",
            output_csv=csv_file,
            output_json=json_file,
            output_manifest=manifest_file,
        )

        pipeline = CPUPipeline()
        result: PipelineResult = pipeline.run(config)

        # In-memory manifest verification
        assert result.manifest is not None
        assert isinstance(result.manifest, dict)
        assert result.manifest["pipeline"]["status"] == "SUCCESS"
        assert result.manifest["project"]["version"] == geneweaver.__version__
        assert result.manifest["input"]["reference_genome_build"] == "GRCh38"
        assert result.manifest["input"]["fasta_sha256"] == compute_file_sha256(sample_fasta)
        assert result.manifest["results_summary"]["retained_candidates"] >= 1

        # On-disk manifest verification
        assert manifest_file.exists()
        assert result.manifest_path == manifest_file.resolve()

        with open(manifest_file, mode="rt", encoding="utf-8") as handle:
            saved_manifest = json.load(handle)

        assert saved_manifest["pipeline"]["status"] == "SUCCESS"
        assert saved_manifest["outputs"]["csv_path"] == str(csv_file.resolve())
        assert saved_manifest["outputs"]["json_path"] == str(json_file.resolve())
        assert saved_manifest["outputs"]["manifest_path"] == str(manifest_file.resolve())

    def test_pipeline_export_manifest_method(self, sample_fasta: Path, tmp_path: Path):
        """PipelineResult.export_manifest exports manifest after execution."""
        config = PipelineConfig(
            fasta_path=sample_fasta,
            guide_sequence="GAGTCCGAGCAGAAGAAGAA",
        )
        pipeline = CPUPipeline()
        result = pipeline.run(config)

        assert result.manifest is not None
        custom_manifest_path = tmp_path / "custom_exported_manifest.json"
        exported = result.export_manifest(custom_manifest_path)

        assert exported.exists()
        with open(exported, mode="rt", encoding="utf-8") as handle:
            data = json.load(handle)
        assert data["pipeline"]["status"] == "SUCCESS"

    def test_failed_pipeline_does_not_generate_manifest(self, tmp_path: Path):
        """Failed pipeline execution raises exception and does not create manifest on disk."""
        manifest_file = tmp_path / "should_not_exist_manifest.json"
        nonexistent_fasta = tmp_path / "does_not_exist.fa"

        config = PipelineConfig(
            fasta_path=nonexistent_fasta,
            guide_sequence="GAGTCCGAGCAGAAGAAGAA",
            output_manifest=manifest_file,
        )

        pipeline = CPUPipeline()
        with pytest.raises(FileNotFoundError):
            pipeline.run(config)

        # Manifest must NOT be created on disk when execution fails
        assert not manifest_file.exists()

    def test_failed_pipeline_invalid_guide_does_not_generate_manifest(
        self, sample_fasta: Path, tmp_path: Path
    ):
        """Pipeline fails on invalid guide and prevents manifest creation."""
        manifest_file = tmp_path / "invalid_guide_manifest.json"
        config = PipelineConfig(
            fasta_path=sample_fasta,
            guide_sequence="GAGTCCGAGCAGAAGAAGAX",  # 20 nt with invalid character 'X'
            output_manifest=manifest_file,
        )

        pipeline = CPUPipeline()
        with pytest.raises(InvalidSequenceError):
            pipeline.run(config)

        assert not manifest_file.exists()

    def test_existing_pipeline_outputs_remain_unchanged(
        self, sample_fasta: Path, tmp_path: Path
    ):
        """Confirms CSV and JSON output schema and contents are completely unchanged."""
        csv_file = tmp_path / "output.csv"
        json_file = tmp_path / "output.json"
        manifest_file = tmp_path / "output.manifest.json"

        config = PipelineConfig(
            fasta_path=sample_fasta,
            guide_sequence="GAGTCCGAGCAGAAGAAGAA",
            output_csv=csv_file,
            output_json=json_file,
            output_manifest=manifest_file,
        )

        pipeline = CPUPipeline()
        result = pipeline.run(config)

        # Verify CSV format and headers are intact
        assert csv_file.exists()
        with open(csv_file, mode="rt", encoding="utf-8") as handle:
            csv_content = handle.read()
        assert "rank,site_type,is_on_target" in csv_content
        assert "genomic_start,genomic_end" in csv_content
        assert "100.0" in csv_content

        # Verify JSON format and keys are intact
        assert json_file.exists()
        with open(json_file, mode="rt", encoding="utf-8") as handle:
            json_data = json.load(handle)
        assert "metadata" in json_data
        assert "statistics" in json_data
        assert "results" in json_data
        assert len(json_data["results"]) == len(result)


class TestCLIManifestIntegration:
    """Tests CLI argument parsing and manifest generation integration."""

    def test_cli_argument_parsing_with_manifest_and_build(self):
        """Parses --output-manifest and --reference-genome arguments successfully."""
        args = [
            "--fasta", "ref.fa",
            "--guide", "GAGTCCGAGCAGAAGAAGAA",
            "--output-manifest", "my_run_manifest.json",
            "--reference-genome", "GRCh38",
        ]
        parsed = parse_arguments(args)

        assert parsed.fasta == "ref.fa"
        assert parsed.guide == "GAGTCCGAGCAGAAGAAGAA"
        assert parsed.output_manifest == "my_run_manifest.json"
        assert parsed.reference_genome == "GRCh38"

    def test_cli_execution_generates_manifest_file(self, sample_fasta: Path, tmp_path: Path):
        """CLI main() executes pipeline and exports run manifest."""
        manifest_file = tmp_path / "cli_run_manifest.json"
        csv_file = tmp_path / "cli_hits.csv"

        args = [
            "--fasta", str(sample_fasta),
            "--guide", "GAGTCCGAGCAGAAGAAGAA",
            "--output-csv", str(csv_file),
            "--output-manifest", str(manifest_file),
            "--reference-genome", "GRCh38",
        ]

        exit_code = main(args)
        assert exit_code == 0

        assert manifest_file.exists()
        with open(manifest_file, mode="rt", encoding="utf-8") as handle:
            manifest_data = json.load(handle)

        assert manifest_data["pipeline"]["status"] == "SUCCESS"
        assert manifest_data["input"]["reference_genome_build"] == "GRCh38"
        assert manifest_data["input"]["fasta_sha256"] == compute_file_sha256(sample_fasta)
        assert manifest_data["outputs"]["manifest_path"] == str(manifest_file.resolve())
        assert manifest_data["outputs"]["csv_path"] == str(csv_file.resolve())
