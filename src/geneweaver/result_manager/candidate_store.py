"""Disk-backed candidate storage and out-of-core ranking for large-reference evaluations.

Uses Python's built-in `sqlite3` engine to spill `ScoredCandidateHit` objects from RAM to
disk after each genomic chunk, execute deterministic filtering and 6-tier sorting out-of-core,
and materialize only retained/requested candidates cleanly.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
import shutil
import sqlite3
import tempfile
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple, Union

from geneweaver.alignment.models import MismatchInfo, RawCandidateHit, Strand
from geneweaver.scoring.candidate_ranker import CandidateRankingResult, RankingConfig
from geneweaver.scoring.mismatch_analyzer import MismatchAnalysis
from geneweaver.scoring.mismatch_scorer import ScoredCandidateHit
from geneweaver.scoring.pam_evaluator import PAMValidationResult, ValidatedCandidateHit

logger = logging.getLogger("geneweaver.result_manager.candidate_store")


class CandidateStorageError(RuntimeError):
    """Raised when disk-backed candidate storage encounters an I/O or SQLite failure."""


_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS candidates (
    seq_id INTEGER PRIMARY KEY AUTOINCREMENT,
    guide_id TEXT NOT NULL,
    chunk_id TEXT NOT NULL,
    chromosome TEXT NOT NULL,
    local_offset INTEGER NOT NULL,
    global_start INTEGER NOT NULL,
    global_end INTEGER NOT NULL,
    genomic_position INTEGER NOT NULL,
    strand_int INTEGER NOT NULL,
    strand_sign TEXT NOT NULL,
    target_sequence TEXT NOT NULL,
    pam_sequence TEXT NOT NULL,
    protospacer_start INTEGER NOT NULL,
    protospacer_end INTEGER NOT NULL,
    pam_start INTEGER NOT NULL,
    pam_end INTEGER NOT NULL,
    mismatch_count INTEGER NOT NULL,
    mismatch_bitmask INTEGER NOT NULL,
    seed_mismatches INTEGER NOT NULL,
    non_seed_mismatches INTEGER NOT NULL,
    mismatch_positions_json TEXT NOT NULL,
    seed_positions_json TEXT NOT NULL,
    non_seed_positions_json TEXT NOT NULL,
    mismatch_details_json TEXT NOT NULL,
    seed_start INTEGER NOT NULL,
    seed_end INTEGER NOT NULL,
    spacer_length INTEGER NOT NULL,
    is_valid_pam INTEGER NOT NULL,
    is_canonical_pam INTEGER NOT NULL,
    matched_motif TEXT,
    cleavage_multiplier REAL NOT NULL,
    pam_details TEXT NOT NULL,
    score REAL NOT NULL,
    raw_score REAL NOT NULL,
    scoring_model TEXT NOT NULL,
    pam_multiplier_applied REAL NOT NULL,
    site_type TEXT NOT NULL,
    is_on_target INTEGER NOT NULL,
    classification_basis TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS store_meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
"""

_INDEX_SQL = """
CREATE INDEX IF NOT EXISTS idx_candidates_guide_rank
ON candidates (
    guide_id,
    score DESC,
    mismatch_count ASC,
    seed_mismatches ASC,
    chromosome ASC,
    protospacer_start ASC,
    strand_sign ASC,
    seq_id ASC
);
"""

_INSERT_SQL = """
INSERT INTO candidates (
    guide_id, chunk_id, chromosome, local_offset, global_start, global_end,
    genomic_position, strand_int, strand_sign, target_sequence, pam_sequence,
    protospacer_start, protospacer_end, pam_start, pam_end,
    mismatch_count, mismatch_bitmask, seed_mismatches, non_seed_mismatches,
    mismatch_positions_json, seed_positions_json, non_seed_positions_json,
    mismatch_details_json, seed_start, seed_end, spacer_length,
    is_valid_pam, is_canonical_pam, matched_motif, cleavage_multiplier, pam_details,
    score, raw_score, scoring_model, pam_multiplier_applied,
    site_type, is_on_target, classification_basis
) VALUES (
    ?, ?, ?, ?, ?, ?,
    ?, ?, ?, ?, ?,
    ?, ?, ?, ?,
    ?, ?, ?, ?,
    ?, ?, ?,
    ?, ?, ?, ?,
    ?, ?, ?, ?, ?,
    ?, ?, ?, ?,
    ?, ?, ?
);
"""


def _serialize_hit(guide_id: str, hit: ScoredCandidateHit) -> Tuple[Any, ...]:
    """Flattens a ScoredCandidateHit into a lossless SQLite row tuple."""
    cand = hit.candidate
    if isinstance(cand, ValidatedCandidateHit):
        raw = cand.candidate
        pam_res = cand.pam_result
        proto_start = cand.protospacer_start
        proto_end = cand.protospacer_end
        pam_start = cand.pam_start
        pam_end = cand.pam_end
        is_valid_pam = 1 if pam_res.is_valid else 0
        is_canonical_pam = 1 if pam_res.is_canonical else 0
        matched_motif = pam_res.matched_motif
        cleavage_mult = float(pam_res.cleavage_multiplier)
        pam_details = pam_res.details
    else:
        raw = cand
        proto_start = raw.global_start
        proto_end = raw.global_start + 20
        pam_start = raw.global_start + 20
        pam_end = raw.global_end
        is_valid_pam = 1 if hit.is_valid_pam else 0
        is_canonical_pam = 1 if hit.is_canonical_pam else 0
        matched_motif = hit.matched_motif
        cleavage_mult = float(hit.pam_multiplier_applied)
        pam_details = ""

    ma = hit.mismatch_analysis
    return (
        guide_id,
        raw.chunk_id,
        raw.chromosome,
        int(raw.local_offset),
        int(raw.global_start),
        int(raw.global_end),
        int(raw.genomic_position),
        int(raw.strand),
        raw.strand.sign,
        raw.target_sequence,
        raw.pam_sequence,
        int(proto_start),
        int(proto_end),
        int(pam_start),
        int(pam_end),
        int(raw.mismatch_count),
        int(raw.mismatch_bitmask),
        int(ma.seed_mismatches),
        int(ma.non_seed_mismatches),
        json.dumps(ma.mismatch_positions),
        json.dumps(ma.seed_positions),
        json.dumps(ma.non_seed_positions),
        json.dumps(ma.mismatch_details),
        int(ma.seed_start),
        int(ma.seed_end),
        int(ma.spacer_length),
        is_valid_pam,
        is_canonical_pam,
        matched_motif,
        cleavage_mult,
        pam_details,
        float(hit.score),
        float(hit.raw_score),
        hit.scoring_model,
        float(hit.pam_multiplier_applied),
        hit.site_type,
        1 if hit.is_on_target else 0,
        hit.classification_basis,
    )


def _deserialize_hit(row: Tuple[Any, ...]) -> ScoredCandidateHit:
    """Reconstructs a ScoredCandidateHit bit-for-bit from a SQLite row tuple."""
    (
        chunk_id,
        chromosome,
        local_offset,
        global_start,
        global_end,
        genomic_position,
        strand_int,
        target_sequence,
        pam_sequence,
        proto_start,
        proto_end,
        pam_start,
        pam_end,
        mm_count,
        mm_bitmask,
        seed_mm,
        non_seed_mm,
        mm_pos_json,
        seed_pos_json,
        non_seed_pos_json,
        mm_details_json,
        seed_start,
        seed_end,
        spacer_length,
        is_valid_pam,
        is_canonical_pam,
        matched_motif,
        cleavage_mult,
        pam_details,
        score,
        raw_score,
        scoring_model,
        pam_mult_applied,
        site_type,
        is_on_target,
        classification_basis,
    ) = row

    strand = Strand(int(strand_int))
    mm_positions = tuple(int(x) for x in json.loads(mm_pos_json))
    seed_positions = tuple(int(x) for x in json.loads(seed_pos_json))
    non_seed_positions = tuple(int(x) for x in json.loads(non_seed_pos_json))
    mm_details = tuple((int(p), str(gb), str(tb)) for p, gb, tb in json.loads(mm_details_json))

    mm_info = MismatchInfo(
        count=int(mm_count),
        bitmask=int(mm_bitmask),
        positions=mm_positions,
        seed_count=int(seed_mm),
    )
    raw_hit = RawCandidateHit(
        chunk_id=str(chunk_id),
        chromosome=str(chromosome),
        local_offset=int(local_offset),
        global_start=int(global_start),
        global_end=int(global_end),
        genomic_position=int(genomic_position),
        strand=strand,
        mismatch_info=mm_info,
        pam_sequence=str(pam_sequence),
        target_sequence=str(target_sequence),
    )
    pam_res = PAMValidationResult(
        is_valid=bool(is_valid_pam),
        is_canonical=bool(is_canonical_pam),
        matched_motif=str(matched_motif) if matched_motif is not None else None,
        cleavage_multiplier=float(cleavage_mult),
        pam_sequence=str(pam_sequence),
        details=str(pam_details),
    )
    validated_hit = ValidatedCandidateHit(
        candidate=raw_hit,
        pam_result=pam_res,
        chromosome=str(chromosome),
        strand=strand,
        protospacer_start=int(proto_start),
        protospacer_end=int(proto_end),
        pam_start=int(pam_start),
        pam_end=int(pam_end),
        pam_sequence=str(pam_sequence),
        target_sequence=str(target_sequence),
    )
    analysis = MismatchAnalysis(
        total_mismatches=int(mm_count),
        mismatch_positions=mm_positions,
        seed_mismatches=int(seed_mm),
        seed_positions=seed_positions,
        non_seed_mismatches=int(non_seed_mm),
        non_seed_positions=non_seed_positions,
        bitmask=int(mm_bitmask),
        mismatch_details=mm_details,
        seed_start=int(seed_start),
        seed_end=int(seed_end),
        spacer_length=int(spacer_length),
    )
    return ScoredCandidateHit(
        candidate=validated_hit,
        score=float(score),
        raw_score=float(raw_score),
        mismatch_analysis=analysis,
        scoring_model=str(scoring_model),
        pam_multiplier_applied=float(pam_mult_applied),
        site_type=str(site_type),
        is_on_target=bool(is_on_target),
        classification_basis=str(classification_basis),
    )


_SELECT_COLUMNS = """
    chunk_id, chromosome, local_offset, global_start, global_end,
    genomic_position, strand_int, target_sequence, pam_sequence,
    protospacer_start, protospacer_end, pam_start, pam_end,
    mismatch_count, mismatch_bitmask, seed_mismatches, non_seed_mismatches,
    mismatch_positions_json, seed_positions_json, non_seed_positions_json,
    mismatch_details_json, seed_start, seed_end, spacer_length,
    is_valid_pam, is_canonical_pam, matched_motif, cleavage_multiplier, pam_details,
    score, raw_score, scoring_model, pam_multiplier_applied,
    site_type, is_on_target, classification_basis
"""


class DiskBackedCandidateStore:
    """SQLite-backed out-of-core candidate store with bounded cache and atomic writes.

    Supports incremental chunk-level appends, duplicate preservation, crash-safe WAL
    transactions, out-of-core deterministic ranking, streamed retrieval, and safe cleanup.
    """

    def __init__(
        self,
        db_path: Optional[Union[Path, str]] = None,
        base_dir: Optional[Union[Path, str]] = None,
        cleanup_on_close: Optional[bool] = None,
        cache_kb: int = 8192,
    ) -> None:
        self._owns_temp_dir = False
        self._temp_dir_obj: Optional[tempfile.TemporaryDirectory[str]] = None

        if db_path is None:
            parent_arg = str(Path(base_dir).resolve()) if base_dir is not None else None
            if parent_arg is not None:
                Path(parent_arg).mkdir(parents=True, exist_ok=True)
            self._temp_dir_obj = tempfile.TemporaryDirectory(
                prefix="geneweaver_candidates_",
                dir=parent_arg,
            )
            self._owns_temp_dir = True
            self.db_path = Path(self._temp_dir_obj.name) / "candidates.sqlite"
            self._cleanup_on_close = True if cleanup_on_close is None else bool(cleanup_on_close)
        else:
            self.db_path = Path(db_path).resolve()
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            self._cleanup_on_close = False if cleanup_on_close is None else bool(cleanup_on_close)

        self._closed = False
        self._index_built = False
        try:
            self._conn = sqlite3.connect(str(self.db_path))
            self._conn.execute(f"PRAGMA cache_size = -{abs(int(cache_kb))};")
            self._conn.execute("PRAGMA temp_store = FILE;")
            self._conn.execute("PRAGMA synchronous = NORMAL;")
            self._conn.execute("PRAGMA journal_mode = WAL;")
            with self._conn:
                self._conn.executescript(_SCHEMA_SQL)
        except sqlite3.Error as exc:
            raise CandidateStorageError(
                f"Failed to initialize candidate store at '{self.db_path}': {exc}"
            ) from exc

    def __enter__(self) -> "DiskBackedCandidateStore":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def _ensure_open(self) -> None:
        if self._closed:
            raise CandidateStorageError("DiskBackedCandidateStore is already closed.")

    def _ensure_rank_index(self) -> None:
        if not self._index_built:
            try:
                with self._conn:
                    self._conn.execute(_INDEX_SQL)
                self._index_built = True
            except sqlite3.Error as exc:
                raise CandidateStorageError(f"Failed to create candidate ranking index: {exc}") from exc

    def append_candidates(self, guide_id: str, hits: Sequence[ScoredCandidateHit]) -> int:
        """Transactionally appends a chunk's scored candidates for `guide_id`."""
        self._ensure_open()
        if not hits:
            return 0
        rows = [_serialize_hit(guide_id, h) for h in hits]
        try:
            with self._conn:
                self._conn.executemany(_INSERT_SQL, rows)
            return len(rows)
        except sqlite3.Error as exc:
            raise CandidateStorageError(
                f"Failed to append {len(rows)} candidates for guide '{guide_id}': {exc}"
            ) from exc

    def count_candidates(self, guide_id: Optional[str] = None) -> int:
        """Returns total stored candidate rows (optionally scoped to one `guide_id`)."""
        self._ensure_open()
        try:
            if guide_id is None:
                row = self._conn.execute("SELECT COUNT(*) FROM candidates;").fetchone()
            else:
                row = self._conn.execute(
                    "SELECT COUNT(*) FROM candidates WHERE guide_id = ?;",
                    (guide_id,),
                ).fetchone()
            return int(row[0]) if row else 0
        except sqlite3.Error as exc:
            raise CandidateStorageError(f"Failed to count candidates: {exc}") from exc

    def classify_inferred_on_target(self, guide_id: str) -> int:
        """Applies `CPUPipeline._classify_candidates` inferred exact-match policy on disk.

        Returns the number of exact 0-mismatch valid-PAM hits labeled ON_TARGET.
        """
        self._ensure_open()
        try:
            row = self._conn.execute(
                """
                SELECT COUNT(*) FROM candidates
                WHERE guide_id = ? AND mismatch_count = 0 AND is_valid_pam = 1 AND score >= 99.99;
                """,
                (guide_id,),
            ).fetchone()
            exact_count = int(row[0]) if row else 0
            with self._conn:
                if exact_count == 1:
                    self._conn.execute(
                        """
                        UPDATE candidates
                        SET site_type = 'ON_TARGET',
                            is_on_target = 1,
                            classification_basis = 'inferred_unique_exact_match'
                        WHERE guide_id = ? AND mismatch_count = 0 AND is_valid_pam = 1 AND score >= 99.99;
                        """,
                        (guide_id,),
                    )
                elif exact_count > 1:
                    logger.warning(
                        f"Found {exact_count} exact 0-mismatch candidate matches for '{guide_id}' "
                        "without user-specified target coordinates. Tagging all exact matches as ON_TARGET."
                    )
                    self._conn.execute(
                        """
                        UPDATE candidates
                        SET site_type = 'ON_TARGET',
                            is_on_target = 1,
                            classification_basis = 'inferred_multiple_exact_matches'
                        WHERE guide_id = ? AND mismatch_count = 0 AND is_valid_pam = 1 AND score >= 99.99;
                        """,
                        (guide_id,),
                    )
            return exact_count
        except sqlite3.Error as exc:
            raise CandidateStorageError(
                f"Failed to classify inferred on-target candidates for '{guide_id}': {exc}"
            ) from exc

    def _build_filter_clause(
        self,
        guide_id: str,
        cfg: RankingConfig,
    ) -> Tuple[str, List[Any]]:
        clauses = ["guide_id = ?"]
        params: List[Any] = [guide_id]
        if cfg.min_score is not None:
            clauses.append("score >= ?")
            params.append(float(cfg.min_score))
        if cfg.max_mismatches is not None:
            clauses.append("mismatch_count <= ?")
            params.append(int(cfg.max_mismatches))
        if cfg.max_seed_mismatches is not None:
            clauses.append("seed_mismatches <= ?")
            params.append(int(cfg.max_seed_mismatches))
        if cfg.require_valid_pam:
            clauses.append("is_valid_pam = 1")
        if cfg.canonical_pam_only:
            clauses.append("is_canonical_pam = 1")
        return " AND ".join(clauses), params

    def iter_ranked_hits(
        self,
        guide_id: str,
        config: Optional[RankingConfig] = None,
        fetch_batch_size: int = 2048,
    ) -> Iterator[ScoredCandidateHit]:
        """Streams deterministically sorted & filtered candidates for `guide_id` from disk."""
        self._ensure_open()
        self._ensure_rank_index()
        cfg = config if config is not None else RankingConfig()
        where_sql, params = self._build_filter_clause(guide_id, cfg)
        limit_sql = f" LIMIT {int(cfg.top_k)}" if cfg.top_k is not None else ""
        sql = f"""
            SELECT {_SELECT_COLUMNS}
            FROM candidates
            WHERE {where_sql}
            ORDER BY
                score DESC,
                mismatch_count ASC,
                seed_mismatches ASC,
                chromosome ASC,
                protospacer_start ASC,
                strand_sign ASC,
                seq_id ASC
            {limit_sql};
        """
        try:
            cur = self._conn.execute(sql, params)
            while True:
                rows = cur.fetchmany(fetch_batch_size)
                if not rows:
                    break
                for row in rows:
                    yield _deserialize_hit(row)
        except sqlite3.Error as exc:
            raise CandidateStorageError(
                f"Failed to stream ranked candidates for '{guide_id}': {exc}"
            ) from exc

    def rank_guide(
        self,
        guide_id: str,
        config: Optional[RankingConfig] = None,
    ) -> CandidateRankingResult:
        """Executes out-of-core filtering and deterministic sorting for `guide_id`."""
        self._ensure_open()
        cfg = config if config is not None else RankingConfig()
        try:
            total_row = self._conn.execute(
                "SELECT COUNT(*), MIN(scoring_model) FROM candidates WHERE guide_id = ?;",
                (guide_id,),
            ).fetchone()
            total_count = int(total_row[0]) if total_row else 0
            if total_count == 0:
                return CandidateRankingResult(
                    hits=(),
                    total_candidates=0,
                    retained_count=0,
                    scoring_model="none",
                )
            scoring_model = str(total_row[1]) if total_row and total_row[1] else "none"
            sorted_hits = tuple(self.iter_ranked_hits(guide_id, config=cfg))
            return CandidateRankingResult(
                hits=sorted_hits,
                total_candidates=total_count,
                retained_count=len(sorted_hits),
                scoring_model=scoring_model,
            )
        except sqlite3.Error as exc:
            raise CandidateStorageError(f"Failed to rank guide '{guide_id}': {exc}") from exc

    def set_metadata(self, key: str, value: Any) -> None:
        """Persists a JSON metadata entry cleanly for checkpoint/recovery inspection."""
        self._ensure_open()
        try:
            with self._conn:
                self._conn.execute(
                    "INSERT OR REPLACE INTO store_meta (key, value) VALUES (?, ?);",
                    (key, json.dumps(value)),
                )
        except sqlite3.Error as exc:
            raise CandidateStorageError(f"Failed to persist metadata '{key}': {exc}") from exc

    def get_metadata(self, key: str, default: Any = None) -> Any:
        """Reads a persisted JSON metadata entry from the candidate store."""
        self._ensure_open()
        try:
            row = self._conn.execute(
                "SELECT value FROM store_meta WHERE key = ?;",
                (key,),
            ).fetchone()
            return json.loads(row[0]) if row is not None else default
        except sqlite3.Error as exc:
            raise CandidateStorageError(f"Failed to read metadata '{key}': {exc}") from exc

    def clear_guide(self, guide_id: str) -> int:
        """Deletes all rows for `guide_id` (e.g., before re-running an incomplete guide)."""
        self._ensure_open()
        try:
            with self._conn:
                cur = self._conn.execute("DELETE FROM candidates WHERE guide_id = ?;", (guide_id,))
                return int(cur.rowcount)
        except sqlite3.Error as exc:
            raise CandidateStorageError(f"Failed to clear guide '{guide_id}': {exc}") from exc

    def close(self) -> None:
        """Closes the SQLite connection and removes temporary files if configured."""
        if self._closed:
            return
        self._closed = True
        try:
            self._conn.close()
        except sqlite3.Error:
            pass
        if self._cleanup_on_close:
            if self._temp_dir_obj is not None:
                try:
                    self._temp_dir_obj.cleanup()
                except OSError:
                    shutil.rmtree(self._temp_dir_obj.name, ignore_errors=True)
            else:
                for suffix in ("", "-wal", "-shm"):
                    p = Path(f"{self.db_path}{suffix}")
                    if p.exists():
                        try:
                            p.unlink()
                        except OSError:
                            pass


__all__ = ["CandidateStorageError", "DiskBackedCandidateStore"]
