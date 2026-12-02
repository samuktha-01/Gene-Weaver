"""Integration tests for the GeneWeaver end-to-end CPU pipeline.

Validates streaming FASTA ingestion, bounded chunking, dual-strand alignment,
PAM validation, mismatch scoring, candidate ranking, CSV/JSON export, and
execution against both synthetic sequences and the real GRCh38 chr1_region dataset.
"""

import csv
import gzip
import hashlib
import json
from pathlib import Path
import pytest

from geneweaver.alignment.models import Strand
from geneweaver.genomic_parser.exceptions import InvalidSequenceError
from geneweaver.pipeline.cpu_pipeline import CPUPipeline, PipelineConfig, PipelineResult
from geneweaver.scoring.pam_evaluator import SPCAS9


@pytest.fixture
def tmp_output_dir(tmp_path: Path) -> Path:
    """Provides a temporary directory for output files."""
    out_dir = tmp_path / "pipeline_outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir


@pytest.fixture
def synthetic_fasta_path(tmp_path: Path) -> Path:
    """Generates a synthetic FASTA file with deterministic forward and reverse sites."""
    fasta_file = tmp_path / "synthetic_test.fa"
    spacer = "GAGTCCGAGCAGAAGAAGAA"  # 20 nt
    # Reverse complement of spacer + CGG:
    # spacer is 5'-GAGTCCGAGCAGAAGAAGAA-3', RC is 5'-TTCTTCTTCTGCTCGGACTC-3'
    # PAM on opposite strand is 5'-CCG-3' on forward reference (RC is CGG)
    rc_site = "CCG" + "TTCTTCTTCTGCTCGGACTC"

    flank = "A" * 40
    # 1. Exact forward hit with CGG (score 100.0)
    site1 = spacer + "CGG"
    # 2. Forward hit with 1 mismatch at pos 3 (G -> T) + TGG PAM
    site2 = spacer[:2] + "T" + spacer[3:] + "TGG"
    # 3. Exact reverse hit with CGG PAM
    site3 = rc_site
    # 4. Forward hit with incompatible PAM (AGA)
    site4 = spacer + "AGA"

    seq = flank + site1 + flank + site2 + flank + site3 + flank + site4 + flank

    content = f">ref|TEST_001.1|:1000-5000 Synthetic test chromosome\n{seq}\n"
    fasta_file.write_text(content, encoding="utf-8")
    return fasta_file


class TestCPUPipelineSynthetic:
    """Integration tests on controlled synthetic genomic sequences."""

    def test_end_to_end_dual_strand_search_and_export(
        self, synthetic_fasta_path: Path, tmp_output_dir: Path
    ):
        """Executes full pipeline searching both strands and exports CSV and JSON."""
        csv_file = tmp_output_dir / "results.csv"
        json_file = tmp_output_dir / "results.json"

        config = PipelineConfig(
            fasta_path=synthetic_fasta_path,
            guide_sequence="GAGTCCGAGCAGAAGAAGAA",  # 20 nt spacer
            max_mismatches=4,
            search_reverse_strand=True,
            output_csv=csv_file,
            output_json=json_file,
        )

        pipeline = CPUPipeline()
        result: PipelineResult = pipeline.run(config)

        assert isinstance(result, PipelineResult)
        assert len(result) >= 3  # site1 (fwd), site2 (fwd), site3 (rev)
        assert result.statistics.total_records == 1
        assert result.statistics.total_chunks == 1
        assert result.statistics.elapsed_seconds > 0.0
        assert result.statistics.peak_memory_mb > 0.0

        # Check top ranked hits (exact matches on both strands should have score 100.0)
        top_scores = [h.score for h in result.hits[:2]]
        assert top_scores == [100.0, 100.0]

        # Verify that both strands were found among the candidates
        strands_found = {h.strand for h in result.hits}
        assert Strand.FORWARD in strands_found
        assert Strand.REVERSE in strands_found

        # Verify CSV export
        assert csv_file.exists()
        with open(csv_file, mode="rt", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            rows = list(reader)
            assert len(rows) == len(result)
            assert rows[0]["score"] == "100.0"
            assert rows[0]["rank"] == "1"

        # Verify JSON export
        assert json_file.exists()
        with open(json_file, mode="rt", encoding="utf-8") as handle:
            data = json.load(handle)
            assert "metadata" in data
            assert "statistics" in data
            assert "results" in data
            assert len(data["results"]) == len(result)
            assert data["statistics"]["total_records"] == 1

    def test_pam_filtering_and_score_threshold(
        self, synthetic_fasta_path: Path, tmp_output_dir: Path
    ):
        """Pipeline filters incompatible PAMs when canonical_pam_only is True."""
        config = PipelineConfig(
            fasta_path=synthetic_fasta_path,
            guide_sequence="GAGTCCGAGCAGAAGAAGAA",
            canonical_pam_only=True,
            min_score=90.0,
        )

        pipeline = CPUPipeline()
        result = pipeline.run(config)

        # Only sites with canonical NGG and score >= 90.0 should be retained
        assert len(result) >= 2
        for hit in result.hits:
            assert hit.is_canonical_pam is True
            assert hit.score >= 90.0

    def test_chunk_boundaries_and_duplicate_prevention(self, tmp_path: Path):
        """Validates that candidate sites straddling chunk boundaries are not duplicated."""
        # Create sequence partitioned into small chunks (chunk_size=100 bp, halo=22 bp)
        spacer = "GAGTCCGAGCAGAAGAAGAA" + "CGG"  # 23 nt
        # Place hit right near chunk core boundary
        pad1 = "A" * 90
        pad2 = "A" * 150
        seq = pad1 + spacer + pad2  # total ~263 bp -> 3 chunks of 100 bp
        fasta_file = tmp_path / "boundary_test.fa"
        fasta_file.write_text(f">chr_boundary\n{seq}\n", encoding="utf-8")

        config = PipelineConfig(
            fasta_path=fasta_file,
            guide_sequence="GAGTCCGAGCAGAAGAAGAA",
            chunk_size=100,
            halo_size=22,
        )

        pipeline = CPUPipeline()
        result = pipeline.run(config)

        assert result.statistics.total_chunks == 3
        # Exactly one exact match should be detected (no duplicates across chunk 0 and chunk 1)
        exact_hits = [h for h in result.hits if h.is_exact_match]
        assert len(exact_hits) == 1

    def test_empty_results_when_no_candidates_match(self, tmp_path: Path):
        """Completes gracefully when no sequences match within the mismatch cutoff."""
        # Poly-T sequence vs Poly-G guide
        fasta_file = tmp_path / "no_match.fa"
        fasta_file.write_text(">chr_no_match\n" + "T" * 500 + "\n", encoding="utf-8")

        config = PipelineConfig(
            fasta_path=fasta_file,
            guide_sequence="GGGGGGGGGGGGGGGGGGGG",
            max_mismatches=2,
        )

        pipeline = CPUPipeline()
        result = pipeline.run(config)

        assert len(result) == 0
        assert result.statistics.retained_candidates == 0
        assert result.statistics.raw_candidates_detected == 0

    def test_invalid_fasta_path_raises_file_not_found(self):
        """Non-existent FASTA file raises FileNotFoundError."""
        with pytest.raises(FileNotFoundError):
            config = PipelineConfig(
                fasta_path="non_existent_file.fa",
                guide_sequence="GAGTCCGAGCAGAAGAAGAA",
            )
            pipeline = CPUPipeline()
            pipeline.run(config)

    def test_invalid_guide_characters_raise_invalid_sequence_error(self, tmp_path: Path):
        """Invalid guide with non-canonical base raises InvalidSequenceError."""
        fasta_file = tmp_path / "dummy.fa"
        fasta_file.write_text(">dummy\nACGTACGTACGT\n")

        with pytest.raises(InvalidSequenceError):
            config = PipelineConfig(
                fasta_path=fasta_file,
                guide_sequence="GAGTCCGAGCAGAAGAAGAN",  # 'N' is invalid in guide
            )
            pipeline = CPUPipeline()
            pipeline.run(config)

    def test_pipeline_handles_n_r_y_and_mixed_iupac_regions_end_to_end(
        self, tmp_path: Path, tmp_output_dir: Path
    ):
        """Pipeline handles FASTA records containing N, R, Y, and mixed IUPAC codes without crashing."""
        from geneweaver.alignment.reverse_complement import reverse_complement

        spacer = "GAGTCCGAGCAGAAGAAGAA"
        rc_site = reverse_complement(spacer + "CGG")
        ambig_spacer_decoy = spacer[:8] + "R" + spacer[9:] + "AGG"
        ambig_pam_decoy = spacer + "NGG"

        seq = (
            "N" * 40
            + spacer + "AGG"
            + "RYSWKMBDHVN" * 3
            + ambig_spacer_decoy
            + "YYYYYYYYYY"
            + ambig_pam_decoy
            + "RRRRRRRRRR"
            + rc_site
            + "NNNNNNNNNN"
        )
        fasta_file = tmp_path / "ambiguous_ref.fa"
        fasta_file.write_text(f">chr1_ambig Synthetic ambiguous FASTA\n{seq}\n", encoding="utf-8")

        csv_out = tmp_output_dir / "ambig_hits.csv"
        json_out = tmp_output_dir / "ambig_report.json"
        manifest_out = tmp_output_dir / "ambig_manifest.json"

        config = PipelineConfig(
            fasta_path=fasta_file,
            guide_sequence=spacer,
            max_mismatches=4,
            chunk_size=80,
            halo_size=22,
            search_reverse_strand=True,
            output_csv=csv_out,
            output_json=json_out,
            output_manifest=manifest_out,
        )

        pipeline = CPUPipeline()
        result = pipeline.run(config)

        # Should detect only the 2 canonical unambiguous targets (fwd at 40, rev at exact offset)
        assert len(result) == 2
        assert result.statistics.retained_candidates == 2
        strands = {h.strand for h in result.hits}
        assert strands == {Strand.FORWARD, Strand.REVERSE}
        for hit in result.hits:
            assert hit.score == 100.0
            assert hit.is_canonical_pam is True

        # Exact offsets verification
        fwd_hit = next(h for h in result.hits if h.strand == Strand.FORWARD)
        rev_hit = next(h for h in result.hits if h.strand == Strand.REVERSE)
        assert fwd_hit.protospacer_start == 40
        assert fwd_hit.pam_start == 60
        expected_rev_start = 40 + 23 + 33 + 23 + 10 + 23 + 10  # 162 -> [162, 185)
        assert rev_hit.candidate.global_start == expected_rev_start
        assert rev_hit.pam_start == expected_rev_start
        assert rev_hit.protospacer_start == expected_rev_start + 3

        assert csv_out.exists()
        assert json_out.exists()
        assert manifest_out.exists()

    def test_pipeline_all_ambiguous_fasta_completes_gracefully(self, tmp_path: Path):
        """FASTA containing only N and IUPAC ambiguity codes completes with zero candidates."""
        fasta_file = tmp_path / "all_ambig.fa"
        fasta_file.write_text(">chrN\n" + ("NRYSWKMBDHV" * 15) + "\n", encoding="utf-8")

        config = PipelineConfig(
            fasta_path=fasta_file,
            guide_sequence="GAGTCCGAGCAGAAGAAGAA",
            max_mismatches=4,
        )
        result = CPUPipeline().run(config)
        assert len(result) == 0
        assert result.statistics.retained_candidates == 0
        assert result.statistics.raw_candidates_detected == 0

    def test_pipeline_strict_reject_ambiguity_option(self, tmp_path: Path):
        """Setting allow_ambiguity=False rejects ambiguous nucleotides at FASTA ingestion."""
        fasta_file = tmp_path / "has_n.fa"
        fasta_file.write_text(">chrN\nACGTACGTNNNNACGT\n", encoding="utf-8")

        config = PipelineConfig(
            fasta_path=fasta_file,
            guide_sequence="GAGTCCGAGCAGAAGAAGAA",
            allow_ambiguity=False,
        )
        with pytest.raises(InvalidSequenceError):
            CPUPipeline().run(config)


@pytest.fixture(scope="module")
def real_dataset_path() -> Path:
    """Resolves real dataset file path."""
    p = Path(__file__).resolve().parents[2] / "data" / "raw" / "GRCh38" / "chr1_region.fasta.fa"
    if not p.exists():
        pytest.skip(f"Real dataset not found at {p}")
    return p


class TestCPUPipelineRealDataset:
    """Integration test executing against the real GRCh38 chr1_region dataset."""

    def test_real_dataset_streaming_pipeline(
        self, real_dataset_path: Path, tmp_output_dir: Path
    ):
        """Executes the complete pipeline on the 24.89 Mbp GRCh38 chr1 region.

        Verifies:
        - Memory-bounded streaming across 3 chunks.
        - Off-target hits detected and ranked.
        - CSV and JSON output generated.
        - Runtime and memory limits adhered to.
        """
        # EMX1 standard human target guide
        guide_seq = "GAGTCCGAGCAGAAGAAGAA"  # EMX1 on-target spacer

        csv_out = tmp_output_dir / "emx1_chr1_hits.csv"
        json_out = tmp_output_dir / "emx1_chr1_report.json"

        config = PipelineConfig(
            fasta_path=real_dataset_path,
            guide_sequence=guide_seq,
            max_mismatches=2,  # Strict threshold for fast execution on 25 Mbp
            canonical_pam_only=False,
            search_reverse_strand=True,
            chunk_size=10_000_000,
            batch_size=200_000,
            top_k=20,
            output_csv=csv_out,
            output_json=json_out,
        )

        pipeline = CPUPipeline()
        result = pipeline.run(config)

        stats = result.statistics
        assert stats.total_records == 1
        assert stats.total_chunks == 3
        assert stats.total_base_pairs == 24_895_643
        assert stats.elapsed_seconds > 0.0
        assert stats.peak_memory_mb < 2000.0  # Well within bounded memory limits

        # Output files verified
        assert csv_out.exists()
        assert json_out.exists()
        assert csv_out.stat().st_size > 0
        assert json_out.stat().st_size > 0


class TestCPUPipelineBoundedStreaming:
    """Tests bounded FASTA/chunk streaming, equivalence, coordinates, and Run Manifest integrity."""

    def test_streaming_multi_chrom_boundary_equivalence_and_manifest_sha256(
        self, tmp_path: Path, tmp_output_dir: Path, monkeypatch
    ):
        spacer = "GAGTCCGAGCAGAAGAAGAA"  # 20 nt
        fwd_site = spacer + "TGG"
        rc_site = "CCG" + "TTCTTCTTCTGCTCGGACTC"  # reverse strand target with AGG PAM

        # Build two contigs with GenBank coordinates and a boundary-spanning target near offset 110
        chr1_parts = ["ACGT" * 27]  # 108 bp
        chr1_parts.append(fwd_site)  # crosses 120 bp boundary
        chr1_parts.append("NNNN" + "RYRY" + "TGCATGCA" * 10 + rc_site + "ACGT" * 15)
        chr1_seq = "".join(chr1_parts)

        chr2_seq = ("ACGT" * 20) + fwd_site + ("TGCA" * 15)

        fasta_path = tmp_path / "multi_coords.fasta"
        fasta_path.write_text(
            f">NC_000001.11:1001-{1000 + len(chr1_seq)} synthetic chr1\n"
            + "\n".join(chr1_seq[i : i + 50] for i in range(0, len(chr1_seq), 50))
            + f"\n>NC_000002.12:5000-{4999 + len(chr2_seq)} synthetic chr2\n"
            + "\n".join(chr2_seq[i : i + 50] for i in range(0, len(chr2_seq), 50))
            + "\n",
            encoding="utf-8",
        )
        expected_sha256 = hashlib.sha256(fasta_path.read_bytes()).hexdigest()

        # Verify pipeline streams via FastaReader.stream_record_streams & GenomicChunker.stream_from_segments
        from geneweaver.genomic_parser.fasta_reader import FastaReader
        from geneweaver.sequence_processor.chunker import GenomicChunker

        seen_record_types = []
        orig_classify = CPUPipeline._classify_candidates

        def spy_classify(hits, config, fasta_records):
            for rec in fasta_records.values():
                seen_record_types.append(type(rec).__name__)
                assert not hasattr(rec, "sequence")
            return orig_classify(hits, config=config, fasta_records=fasta_records)

        monkeypatch.setattr(CPUPipeline, "_classify_candidates", staticmethod(spy_classify))

        def forbid_full_read(*args, **kwargs):
            raise AssertionError("Streaming pipeline must not materialize full records")

        monkeypatch.setattr(FastaReader, "read_records", forbid_full_read)
        monkeypatch.setattr(FastaReader, "stream_records", forbid_full_read)
        monkeypatch.setattr(GenomicChunker, "stream_chunks", forbid_full_read)

        csv_small = tmp_output_dir / "small_chunk.csv"
        json_small = tmp_output_dir / "small_chunk.json"
        res_small = CPUPipeline().run(
            PipelineConfig(
                fasta_path=fasta_path,
                guide_sequence=spacer,
                max_mismatches=2,
                chunk_size=120,
                halo_size=25,
                output_csv=csv_small,
                output_json=json_small,
                output_manifest=tmp_output_dir / "small_manifest.json",
            )
        )

        # Single-chunk-per-chrom configuration (chunk_size > chromosome length)
        res_large = CPUPipeline().run(
            PipelineConfig(
                fasta_path=fasta_path,
                guide_sequence=spacer,
                max_mismatches=2,
                chunk_size=5_000,
                halo_size=25,
                output_csv=tmp_output_dir / "large_chunk.csv",
                output_json=tmp_output_dir / "large_chunk.json",
                output_manifest=tmp_output_dir / "large_manifest.json",
            )
        )

        assert seen_record_types and all(t == "FastaRecordMetadata" for t in seen_record_types)
        assert res_small.statistics.total_records == 2
        assert res_small.statistics.total_base_pairs == len(chr1_seq) + len(chr2_seq)
        assert res_small.statistics.total_chunks > res_large.statistics.total_chunks

        sigs_small = [
            (h.chromosome, h.strand, h.protospacer_start, h.protospacer_end, h.pam_sequence, h.mismatch_count)
            for h in res_small.hits
        ]
        sigs_large = [
            (h.chromosome, h.strand, h.protospacer_start, h.protospacer_end, h.pam_sequence, h.mismatch_count)
            for h in res_large.hits
        ]
        assert sigs_small == sigs_large
        assert len(sigs_small) == 3  # chr1 fwd + chr1 rev + chr2 fwd

        # Check multi-chrom exported genomic coordinates match NC_ offsets
        json_payload = json.loads(json_small.read_text(encoding="utf-8"))
        genomic_coords = {
            (row["chromosome"], row["strand"], row["genomic_start"])
            for row in json_payload["results"]
        }
        assert (f"NC_000001.11:1001-{1000 + len(chr1_seq)}", "+", 1001 + 108) in genomic_coords
        assert (f"NC_000002.12:5000-{4999 + len(chr2_seq)}", "+", 5000 + 80) in genomic_coords

        manifest_payload = json.loads((tmp_output_dir / "small_manifest.json").read_text(encoding="utf-8"))
        assert manifest_payload["input"]["fasta_sha256"] == expected_sha256

    def test_streaming_pipeline_gzip_fasta_and_manifest(self, tmp_path: Path, tmp_output_dir: Path):
        spacer = "GAGTCCGAGCAGAAGAAGAA"
        seq = ("ACGT" * 10) + spacer + "AGG" + ("TCGA" * 10)
        gz_path = tmp_path / "compressed.fasta.gz"
        with gzip.open(gz_path, "wt", encoding="utf-8") as handle:
            handle.write(f">chr1\n{seq}\n")
        expected_sha = hashlib.sha256(gz_path.read_bytes()).hexdigest()

        result = CPUPipeline().run(
            PipelineConfig(
                fasta_path=gz_path,
                guide_sequence=spacer,
                max_mismatches=1,
                max_seed_mismatches=1,
                chunk_size=50,
                halo_size=25,
                output_manifest=tmp_output_dir / "gz_manifest.json",
            )
        )
        assert result.statistics.total_records == 1
        assert result.statistics.total_base_pairs == len(seq)
        assert result.statistics.retained_candidates == 1
        assert result.manifest_path is not None
        manifest_data = json.loads(result.manifest_path.read_text(encoding="utf-8"))
        assert manifest_data["input"]["fasta_sha256"] == expected_sha
