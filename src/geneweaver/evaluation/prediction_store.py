"""SQLite-backed out-of-core storage for normalized CHANGE-seq predictions.

Avoids retaining ``NormalizedPrediction`` collections across all guides in RAM
during multi-guide batch evaluations and checkpoint resumption, while
preserving exact coordinate-key lookup and deterministic rank ordering.
"""

from __future__ import annotations

import os
from pathlib import Path
import sqlite3
import tempfile
from typing import Iterator, List, Optional, Sequence, Tuple, Union

from geneweaver.evaluation.dataset_models import PAMCategory
from geneweaver.evaluation.prediction_comparator import NormalizedPrediction


class PredictionStorageError(RuntimeError):
    """Raised when disk-backed prediction storage encounters an I/O or SQL error."""


class DiskBackedPredictionStore:
    """SQLite-backed store for normalized predictions indexed by coordinate and rank."""

    def __init__(
        self,
        db_path: Optional[Union[str, Path]] = None,
        temp_dir: Optional[Union[str, Path]] = None,
        cleanup_on_close: Optional[bool] = None,
    ) -> None:
        if db_path is None:
            base_dir = Path(temp_dir) if temp_dir is not None else None
            if base_dir is not None:
                base_dir.mkdir(parents=True, exist_ok=True)
            fd, generated_path = tempfile.mkstemp(
                prefix="geneweaver_preds_",
                suffix=".sqlite",
                dir=str(base_dir) if base_dir is not None else None,
            )
            os.close(fd)
            self._db_path = Path(generated_path)
            self._cleanup_on_close = True if cleanup_on_close is None else cleanup_on_close
        else:
            self._db_path = Path(db_path)
            self._db_path.parent.mkdir(parents=True, exist_ok=True)
            self._cleanup_on_close = False if cleanup_on_close is None else cleanup_on_close

        self._conn: Optional[sqlite3.Connection] = None
        self._closed = False
        try:
            self._conn = sqlite3.connect(str(self._db_path), timeout=30.0)
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA synchronous=NORMAL")
            self._conn.execute("PRAGMA cache_size=-8192")
            self._conn.execute("PRAGMA temp_store=FILE")
            self._create_schema()
        except sqlite3.Error as exc:
            self._closed = True
            if self._conn is not None:
                try:
                    self._conn.close()
                except sqlite3.Error:
                    pass
                self._conn = None
            self._cleanup_temp_files()
            raise PredictionStorageError(
                f"Failed to initialize DiskBackedPredictionStore at {self._db_path}: {exc}"
            ) from exc

    def _create_schema(self) -> None:
        with self._conn:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS normalized_predictions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    profile_key TEXT NOT NULL,
                    guide_id TEXT NOT NULL,
                    chromosome_ucsc TEXT NOT NULL,
                    full_window_start_1based INTEGER NOT NULL,
                    full_window_end_1based INTEGER NOT NULL,
                    strand TEXT NOT NULL,
                    target_sequence TEXT NOT NULL,
                    pam_sequence TEXT NOT NULL,
                    pam_category TEXT NOT NULL,
                    mismatch_count INTEGER NOT NULL,
                    seed_mismatches INTEGER NOT NULL,
                    score REAL NOT NULL,
                    raw_score REAL NOT NULL,
                    rank INTEGER NOT NULL
                )
                """
            )
            self._conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_pred_coord
                ON normalized_predictions (
                    profile_key,
                    guide_id,
                    chromosome_ucsc,
                    full_window_start_1based,
                    full_window_end_1based,
                    strand,
                    rank ASC,
                    score DESC
                )
                """
            )
            self._conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_pred_guide_rank
                ON normalized_predictions (profile_key, guide_id, rank ASC, score DESC)
                """
            )

    @property
    def db_path(self) -> Path:
        return self._db_path

    def add_predictions(
        self,
        profile_key: str,
        guide_id: str,
        predictions: Sequence[NormalizedPrediction],
    ) -> int:
        """Stores predictions for (profile_key, guide_id), replacing any prior rows for that pair."""
        if self._closed:
            raise PredictionStorageError("DiskBackedPredictionStore is closed.")

        rows: List[Tuple[object, ...]] = [
            (
                profile_key,
                guide_id,
                p.chromosome_ucsc,
                int(p.full_window_start_1based),
                int(p.full_window_end_1based),
                p.strand,
                p.target_sequence,
                p.pam_sequence,
                p.pam_category.value,
                int(p.mismatch_count),
                int(p.seed_mismatches),
                float(p.score),
                float(p.raw_score),
                int(p.rank),
            )
            for p in predictions
        ]

        try:
            with self._conn:
                self._conn.execute(
                    "DELETE FROM normalized_predictions WHERE profile_key = ? AND guide_id = ?",
                    (profile_key, guide_id),
                )
                if rows:
                    self._conn.executemany(
                        """
                        INSERT INTO normalized_predictions (
                            profile_key,
                            guide_id,
                            chromosome_ucsc,
                            full_window_start_1based,
                            full_window_end_1based,
                            strand,
                            target_sequence,
                            pam_sequence,
                            pam_category,
                            mismatch_count,
                            seed_mismatches,
                            score,
                            raw_score,
                            rank
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        rows,
                    )
        except sqlite3.Error as exc:
            raise PredictionStorageError(
                f"Failed to store predictions for guide {guide_id} ({profile_key}): {exc}"
            ) from exc

        return len(rows)

    @staticmethod
    def _row_to_prediction(row: Tuple[object, ...]) -> NormalizedPrediction:
        return NormalizedPrediction(
            guide_id=str(row[0]),
            chromosome_ucsc=str(row[1]),
            full_window_start_1based=int(row[2]),
            full_window_end_1based=int(row[3]),
            strand=str(row[4]),
            target_sequence=str(row[5]),
            pam_sequence=str(row[6]),
            pam_category=PAMCategory(str(row[7])),
            mismatch_count=int(row[8]),
            seed_mismatches=int(row[9]),
            score=float(row[10]),
            raw_score=float(row[11]),
            rank=int(row[12]),
        )

    def get_best_match(
        self,
        profile_key: str,
        guide_id: str,
        chromosome_ucsc: str,
        start_1based: int,
        end_1based: int,
        strand: str,
    ) -> Optional[NormalizedPrediction]:
        """Returns the highest-ranked prediction matching the 5-tuple coordinate key, if any."""
        if self._closed:
            raise PredictionStorageError("DiskBackedPredictionStore is closed.")
        try:
            cur = self._conn.execute(
                """
                SELECT
                    guide_id,
                    chromosome_ucsc,
                    full_window_start_1based,
                    full_window_end_1based,
                    strand,
                    target_sequence,
                    pam_sequence,
                    pam_category,
                    mismatch_count,
                    seed_mismatches,
                    score,
                    raw_score,
                    rank
                FROM normalized_predictions
                WHERE profile_key = ?
                  AND guide_id = ?
                  AND chromosome_ucsc = ?
                  AND full_window_start_1based = ?
                  AND full_window_end_1based = ?
                  AND strand = ?
                ORDER BY rank ASC, score DESC, id ASC
                LIMIT 1
                """,
                (profile_key, guide_id, chromosome_ucsc, int(start_1based), int(end_1based), strand),
            )
            row = cur.fetchone()
        except sqlite3.Error as exc:
            raise PredictionStorageError(f"Failed querying coordinate match: {exc}") from exc

        return self._row_to_prediction(row) if row is not None else None

    def iter_guide_predictions(
        self,
        profile_key: str,
        guide_id: str,
        batch_size: int = 1000,
    ) -> Iterator[NormalizedPrediction]:
        """Streams predictions for a guide in deterministic (rank ASC, score DESC, id ASC) order."""
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")
        if self._closed:
            raise PredictionStorageError("DiskBackedPredictionStore is closed.")
        try:
            cur = self._conn.execute(
                """
                SELECT
                    guide_id,
                    chromosome_ucsc,
                    full_window_start_1based,
                    full_window_end_1based,
                    strand,
                    target_sequence,
                    pam_sequence,
                    pam_category,
                    mismatch_count,
                    seed_mismatches,
                    score,
                    raw_score,
                    rank
                FROM normalized_predictions
                WHERE profile_key = ? AND guide_id = ?
                ORDER BY rank ASC, score DESC, id ASC
                """,
                (profile_key, guide_id),
            )
            while True:
                batch = cur.fetchmany(batch_size)
                if not batch:
                    break
                for row in batch:
                    yield self._row_to_prediction(row)
        except sqlite3.Error as exc:
            raise PredictionStorageError(
                f"Failed streaming predictions for guide {guide_id} ({profile_key}): {exc}"
            ) from exc

    def count_predictions(self, profile_key: str, guide_id: Optional[str] = None) -> int:
        if self._closed:
            raise PredictionStorageError("DiskBackedPredictionStore is closed.")
        try:
            if guide_id is None:
                cur = self._conn.execute(
                    "SELECT COUNT(*) FROM normalized_predictions WHERE profile_key = ?",
                    (profile_key,),
                )
            else:
                cur = self._conn.execute(
                    "SELECT COUNT(*) FROM normalized_predictions WHERE profile_key = ? AND guide_id = ?",
                    (profile_key, guide_id),
                )
            row = cur.fetchone()
            return int(row[0]) if row else 0
        except sqlite3.Error as exc:
            raise PredictionStorageError(f"Failed counting predictions: {exc}") from exc

    def guide_ids(self, profile_key: str) -> List[str]:
        if self._closed:
            raise PredictionStorageError("DiskBackedPredictionStore is closed.")
        try:
            cur = self._conn.execute(
                "SELECT DISTINCT guide_id FROM normalized_predictions WHERE profile_key = ? ORDER BY guide_id ASC",
                (profile_key,),
            )
            return [str(r[0]) for r in cur.fetchall()]
        except sqlite3.Error as exc:
            raise PredictionStorageError(f"Failed listing guide IDs: {exc}") from exc

    def _cleanup_temp_files(self) -> None:
        if not self._cleanup_on_close:
            return
        for suffix in ("", "-wal", "-shm"):
            p = Path(f"{self._db_path}{suffix}")
            try:
                if p.exists():
                    p.unlink()
            except OSError:
                pass

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            if self._conn is not None:
                self._conn.close()
                self._conn = None
        finally:
            self._cleanup_temp_files()

    def __enter__(self) -> "DiskBackedPredictionStore":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

