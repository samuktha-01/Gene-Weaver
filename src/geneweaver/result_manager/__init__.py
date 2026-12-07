"""Result management package for GeneWeaver.

Aggregates detected off-target hits, deduplicates candidates across chunk halo boundaries,
and serializes results to CSV and JSON formats.
"""

from geneweaver.result_manager.candidate_store import (
    CandidateStorageError,
    DiskBackedCandidateStore,
)
from geneweaver.result_manager.exporter import ResultExporter
from geneweaver.result_manager.manifest import RunManifest, compute_file_sha256

__all__ = [
    "CandidateStorageError",
    "DiskBackedCandidateStore",
    "ResultExporter",
    "RunManifest",
    "compute_file_sha256",
]
