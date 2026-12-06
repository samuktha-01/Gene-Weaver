"""Regression tests for single-region, whole-chromosome, and multi-chromosome FASTA scope handling."""

from __future__ import annotations

from pathlib import Path

import openpyxl
import pytest

from geneweaver.evaluation.changeseq_loader import (
    DEFAULT_TABLE3_SHEET,
    inspect_fasta_reference_scope,
    load_changeseq_table3,
    normalize_records,
    reference_region_from_fasta,
)
from geneweaver.evaluation.dataset_models import (
    RawChangeSeqRecord,
    RecordClassification,
    ReferenceRegion,
)


def _write_table3_workbook(xlsx_path: Path, rows: list[list[object]]) -> Path:
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = DEFAULT_TABLE3_SHEET
    ws.append(
        [
            "chrom",
            "chromStart",
            "chromEnd",
            "name",
            "CHANGEseq_reads",
            "strand",
            "offtarget_sequence",
            None,
            "chromStart:chromEnd",
            "distance",
            "target",
        ]
    )
    for row in rows:
        ws.append(row)
    wb.save(xlsx_path)
    return xlsx_path


def test_single_sliced_fasta_preserves_reference_region_and_scope(tmp_path: Path) -> None:
    fasta_path = tmp_path / "chr1_sliced.fa"
    fasta_path.write_text(
        ">ref|NC_000001.11|:85401937-85402036 Homo sapiens chr1 region\n" + ("A" * 100) + "\n",
        encoding="utf-8",
    )

    scope = inspect_fasta_reference_scope(fasta_path)
    assert scope.records_count == 1
    assert scope.is_single_sliced_region is True
    assert scope.single_region == ReferenceRegion("chr1", "NC_000001.11", 85401937, 85402036)
    assert scope.supported_chromosomes == ("chr1",)
    assert scope.unsupported_contigs == ()
    assert reference_region_from_fasta(fasta_path) == scope.single_region


def test_whole_chromosome_fasta_without_coordinates_does_not_raise_or_emit_single_region(
    tmp_path: Path,
) -> None:
    fasta_path = tmp_path / "chr1_whole.fa"
    fasta_path.write_text(">chr1 Homo sapiens chromosome 1\n" + ("C" * 250) + "\n", encoding="utf-8")

    scope = inspect_fasta_reference_scope(fasta_path)
    assert scope.records_count == 1
    assert scope.is_single_sliced_region is False
    assert scope.single_region is None
    assert scope.regions_by_chrom == {
        "chr1": (ReferenceRegion("chr1", "NC_000001.11", 1, 250),)
    }
    assert reference_region_from_fasta(fasta_path) is None

    spacer = "GTCACCAATCCTGTCCCTAG"
    xlsx_path = _write_table3_workbook(
        tmp_path / "chr1_whole.xlsx",
        [
            ["chr1", 10, 33, "g1", 100, "+", spacer + "TGG", None, "chr1:11-33:+", 0, spacer + "NGG"],
            ["chr1", 240, 263, "g1", 50, "+", spacer + "TGG", None, "chr1:241-263:+", 0, spacer + "NGG"],
            ["chr2", 10, 33, "g1", 25, "+", spacer + "TGG", None, "chr2:11-33:+", 0, spacer + "NGG"],
        ],
    )
    ds = load_changeseq_table3(xlsx_path, reference_fasta=fasta_path)
    assert ds.reference_region is None
    assert ds.classification_counts[RecordClassification.VALID_GAPLESS] == 1
    assert ds.classification_counts[RecordClassification.PARTIAL_BOUNDARY_OVERLAP] == 1
    assert ds.classification_counts[RecordClassification.OUT_OF_REGION] == 1


def test_multichromosome_mixed_sliced_and_whole_with_unsupported_contigs(tmp_path: Path) -> None:
    fasta_path = tmp_path / "mixed_multichrom.fa"
    fasta_path.write_text(
        ">NC_000001.11:1001-1200 chr1 slice\n"
        + ("A" * 200)
        + "\n>chr2 whole chr2\n"
        + ("C" * 180)
        + "\n>NC_012920.1 whole chrM\n"
        + ("G" * 160)
        + "\n>NT_187361.1 unlocalized scaffold\n"
        + ("T" * 50)
        + "\n>chrUn_GL000220v1 unplaced\n"
        + ("A" * 50)
        + "\n",
        encoding="utf-8",
    )

    scope = inspect_fasta_reference_scope(fasta_path)
    assert scope.records_count == 5
    assert scope.single_region is None
    assert scope.supported_chromosomes == ("chr1", "chr2", "chrM")
    assert scope.regions_by_chrom["chr1"] == (ReferenceRegion("chr1", "NC_000001.11", 1001, 1200),)
    assert scope.regions_by_chrom["chr2"] == (ReferenceRegion("chr2", "NC_000002.12", 1, 180),)
    assert scope.regions_by_chrom["chrM"] == (ReferenceRegion("chrM", "NC_012920.1", 1, 160),)
    assert scope.unsupported_contigs == ("NT_187361.1", "chrUn_GL000220v1")
    assert reference_region_from_fasta(fasta_path) is None

    spacer = "GTCACCAATCCTGTCCCTAG"
    target = spacer + "NGG"
    raw_rows = [
        RawChangeSeqRecord(2, "chr1", 1020, 1043, "g1", 100, "+", spacer + "TGG", "chr1:1021-1043:+", 0, target),
        RawChangeSeqRecord(3, "chr1", 10, 33, "g1", 80, "+", spacer + "TGG", "chr1:11-33:+", 0, target),
        RawChangeSeqRecord(4, "chr2", 20, 43, "g1", 70, "+", spacer + "AGG", "chr2:21-43:+", 0, target),
        RawChangeSeqRecord(5, "chrM", 30, 53, "g1", 60, "-", spacer + "CGG", "chrM:31-53:-", 0, target),
        RawChangeSeqRecord(6, "chrX", 20, 43, "g1", 30, "+", spacer + "TGG", "chrX:21-43:+", 0, target),
        RawChangeSeqRecord(7, "NW_003315950.1", 10, 33, "g1", 10, "+", spacer + "TGG", "NW_003315950.1:11-33:+", 0, target),
    ]
    ds = normalize_records(
        raw_rows,
        reference_region=scope.single_region,
        reference_regions=scope.regions_by_chrom,
        unsupported_reference_contigs=scope.unsupported_contigs,
    )
    assert ds.classification_counts[RecordClassification.VALID_GAPLESS] == 3  # chr1 slice, chr2, chrM
    assert ds.classification_counts[RecordClassification.OUT_OF_REGION] == 2  # chr1 outside slice, chrX absent
    assert ds.classification_counts[RecordClassification.UNSUPPORTED_CONTIG] == 1  # NW_003315950.1


def test_empty_fasta_raises_error(tmp_path: Path) -> None:
    from geneweaver.genomic_parser.exceptions import EmptyFastaFileError

    empty_fasta = tmp_path / "empty.fa"
    empty_fasta.write_text("", encoding="utf-8")

    with pytest.raises(EmptyFastaFileError):
        inspect_fasta_reference_scope(empty_fasta)
    with pytest.raises(EmptyFastaFileError):
        reference_region_from_fasta(empty_fasta)

    blank_fasta = tmp_path / "blank.fa"
    blank_fasta.write_text("   \n\n", encoding="utf-8")

    with pytest.raises(EmptyFastaFileError):
        inspect_fasta_reference_scope(blank_fasta)
    with pytest.raises(EmptyFastaFileError):
        reference_region_from_fasta(blank_fasta)
