"""SQLite connection, schema management, and idempotent repositories."""

from __future__ import annotations

import logging
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Literal

from reelscope.models import (
    AIDetectionResult,
    DMShareEvent,
    FeedSessionRecord,
    GroundTruthLabel,
    ReelAvailability,
    ReelRecord,
    ReelSource,
)
from reelscope.utils import utc_now_iso

logger = logging.getLogger(__name__)

SCHEMA_VERSION = 1
_SCHEMA_SQL_PATH = Path(__file__).with_name("schema.sql")


def _row_to_reel(row: sqlite3.Row) -> ReelRecord:
    ig_label_raw = row["ig_ai_label"]
    ig_ai_label = None if ig_label_raw is None else bool(ig_label_raw)
    return ReelRecord(
        reel_id=row["reel_id"],
        url=row["url"],
        source=row["source"],
        author_handle=row["author_handle"],
        caption=row["caption"],
        duration_sec=row["duration_sec"],
        ig_ai_label=ig_ai_label,
        availability=row["availability"],
        video_path=row["video_path"],
        frames_dir=row["frames_dir"],
        audio_path=row["audio_path"],
        raw_metadata_json=row["raw_metadata_json"],
        captured_at=row["captured_at"],
        updated_at=row["updated_at"],
    )


def _row_to_dm_event(row: sqlite3.Row) -> DMShareEvent:
    return DMShareEvent(
        event_id=row["event_id"],
        reel_id=row["reel_id"],
        thread_id=row["thread_id"],
        thread_name=row["thread_name"],
        sender=row["sender"],
        timestamp_ms=int(row["timestamp_ms"]),
        reaction_count=int(row["reaction_count"]),
        reactions_json=row["reactions_json"],
        is_from_me=bool(row["is_from_me"]),
    )


def _row_to_assessment(row: sqlite3.Row) -> AIDetectionResult:
    return AIDetectionResult(
        reel_id=row["reel_id"],
        detector_version=row["detector_version"],
        final_label=row["final_label"],
        confidence=float(row["confidence"]),
        visual_score=None if row["visual_score"] is None else float(row["visual_score"]),
        audio_score=None if row["audio_score"] is None else float(row["audio_score"]),
        metadata_flag=bool(row["metadata_flag"]),
        signals_json=row["signals_json"],
        evidence_json=row["evidence_json"],
        assessed_at=row["assessed_at"],
    )


def _row_to_ground_truth(row: sqlite3.Row) -> GroundTruthLabel:
    return GroundTruthLabel(
        reel_id=row["reel_id"],
        human_label=row["human_label"],
        notes=row["notes"],
        labeled_at=row["labeled_at"],
    )


def _row_to_feed_session(row: sqlite3.Row) -> FeedSessionRecord:
    return FeedSessionRecord(
        session_id=row["session_id"],
        started_at=row["started_at"],
        finished_at=row["finished_at"],
        target_limit=int(row["target_limit"]),
        captured_count=int(row["captured_count"]),
        status=row["status"],
        raw_dump_path=row["raw_dump_path"],
    )


class Database:
    """Idempotent SQLite persistence layer for ReelScope."""

    def __init__(self, db_path: Path | str) -> None:
        self._db_path_str = str(db_path)
        self._is_memory = self._db_path_str == ":memory:"
        if not self._is_memory:
            Path(self._db_path_str).parent.mkdir(parents=True, exist_ok=True)

        self.conn = sqlite3.connect(self._db_path_str)
        self.conn.row_factory = sqlite3.Row
        if not self._is_memory:
            self.conn.execute("PRAGMA journal_mode = WAL;")
        self.conn.execute("PRAGMA foreign_keys = ON;")
        self.conn.execute("PRAGMA busy_timeout = 5000;")

    def __enter__(self) -> Database:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def close(self) -> None:
        """Close the underlying SQLite connection."""
        self.conn.close()

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        """Execute a block inside a single atomic SQLite transaction."""
        try:
            yield self.conn
            self.conn.commit()
        except Exception:
            self.conn.rollback()
            raise

    def init_schema(self) -> None:
        """Idempotently create all tables, indexes, and schema version record."""
        schema_sql = _SCHEMA_SQL_PATH.read_text(encoding="utf-8")
        self.conn.executescript(schema_sql)
        self.conn.execute("PRAGMA foreign_keys = ON;")
        self.conn.execute(
            "INSERT OR IGNORE INTO schema_migrations (version, applied_at) VALUES (?, ?)",
            (SCHEMA_VERSION, utc_now_iso()),
        )
        self.conn.commit()
        logger.debug(
            "Initialized ReelScope SQLite schema v%d at %s", SCHEMA_VERSION, self._db_path_str
        )

    # ------------------------------------------------------------------
    # Upserts & Writes
    # ------------------------------------------------------------------
    def upsert_reel(self, reel: ReelRecord, *, commit: bool = True) -> None:
        """Insert or merge a ReelRecord without clobbering existing populated fields."""
        now = utc_now_iso()
        captured_at = reel.captured_at or now
        updated_at = reel.updated_at or now
        ig_ai_int = None if reel.ig_ai_label is None else int(reel.ig_ai_label)

        self.conn.execute(
            """
            INSERT INTO reels (
                reel_id, url, source, author_handle, caption, duration_sec,
                ig_ai_label, availability, video_path, frames_dir, audio_path,
                raw_metadata_json, captured_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(reel_id) DO UPDATE SET
                url = COALESCE(excluded.url, reels.url),
                source = CASE
                    WHEN reels.source = excluded.source THEN reels.source
                    ELSE 'both'
                END,
                author_handle = COALESCE(excluded.author_handle, reels.author_handle),
                caption = COALESCE(excluded.caption, reels.caption),
                duration_sec = COALESCE(excluded.duration_sec, reels.duration_sec),
                ig_ai_label = COALESCE(excluded.ig_ai_label, reels.ig_ai_label),
                availability = CASE
                    WHEN excluded.availability != 'unknown' THEN excluded.availability
                    ELSE reels.availability
                END,
                video_path = COALESCE(excluded.video_path, reels.video_path),
                frames_dir = COALESCE(excluded.frames_dir, reels.frames_dir),
                audio_path = COALESCE(excluded.audio_path, reels.audio_path),
                raw_metadata_json = COALESCE(excluded.raw_metadata_json, reels.raw_metadata_json),
                updated_at = excluded.updated_at
            """,
            (
                reel.reel_id,
                reel.url,
                reel.source,
                reel.author_handle,
                reel.caption,
                reel.duration_sec,
                ig_ai_int,
                reel.availability,
                reel.video_path,
                reel.frames_dir,
                reel.audio_path,
                reel.raw_metadata_json,
                captured_at,
                updated_at,
            ),
        )
        if commit:
            self.conn.commit()

    def insert_dm_event(self, event: DMShareEvent, *, commit: bool = True) -> bool:
        """Idempotently insert a DMShareEvent. Returns True if newly inserted."""
        cursor = self.conn.execute(
            """
            INSERT OR IGNORE INTO dm_events (
                event_id, reel_id, thread_id, thread_name, sender,
                timestamp_ms, reaction_count, reactions_json, is_from_me
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                event.event_id,
                event.reel_id,
                event.thread_id,
                event.thread_name,
                event.sender,
                event.timestamp_ms,
                event.reaction_count,
                event.reactions_json,
                int(event.is_from_me),
            ),
        )
        if commit:
            self.conn.commit()
        return cursor.rowcount == 1

    def upsert_ai_assessment(self, result: AIDetectionResult, *, commit: bool = True) -> None:
        """Insert or update an AI assessment keyed by (reel_id, detector_version)."""
        assessed_at = result.assessed_at or utc_now_iso()
        self.conn.execute(
            """
            INSERT INTO ai_assessments (
                reel_id, detector_version, final_label, confidence,
                visual_score, audio_score, metadata_flag,
                signals_json, evidence_json, assessed_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(reel_id, detector_version) DO UPDATE SET
                final_label = excluded.final_label,
                confidence = excluded.confidence,
                visual_score = excluded.visual_score,
                audio_score = excluded.audio_score,
                metadata_flag = excluded.metadata_flag,
                signals_json = excluded.signals_json,
                evidence_json = excluded.evidence_json,
                assessed_at = excluded.assessed_at
            """,
            (
                result.reel_id,
                result.detector_version,
                result.final_label,
                result.confidence,
                result.visual_score,
                result.audio_score,
                int(result.metadata_flag),
                result.signals_json,
                result.evidence_json,
                assessed_at,
            ),
        )
        if commit:
            self.conn.commit()

    def upsert_feed_session(self, session: FeedSessionRecord, *, commit: bool = True) -> None:
        """Insert or update a Playwright feed session checkpoint."""
        self.conn.execute(
            """
            INSERT INTO feed_sessions (
                session_id, started_at, finished_at, target_limit,
                captured_count, status, raw_dump_path
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(session_id) DO UPDATE SET
                finished_at = COALESCE(excluded.finished_at, feed_sessions.finished_at),
                target_limit = excluded.target_limit,
                captured_count = excluded.captured_count,
                status = excluded.status,
                raw_dump_path = COALESCE(excluded.raw_dump_path, feed_sessions.raw_dump_path)
            """,
            (
                session.session_id,
                session.started_at,
                session.finished_at,
                session.target_limit,
                session.captured_count,
                session.status,
                session.raw_dump_path,
            ),
        )
        if commit:
            self.conn.commit()

    def upsert_ground_truth(self, label: GroundTruthLabel, *, commit: bool = True) -> None:
        """Insert or update a manual ground-truth validation label."""
        labeled_at = label.labeled_at or utc_now_iso()
        self.conn.execute(
            """
            INSERT INTO ground_truth (reel_id, human_label, notes, labeled_at)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(reel_id) DO UPDATE SET
                human_label = excluded.human_label,
                notes = excluded.notes,
                labeled_at = excluded.labeled_at
            """,
            (label.reel_id, label.human_label, label.notes, labeled_at),
        )
        if commit:
            self.conn.commit()

    # ------------------------------------------------------------------
    # Reads & Resumability Queries
    # ------------------------------------------------------------------
    def get_reel(self, reel_id: str) -> ReelRecord | None:
        row = self.conn.execute("SELECT * FROM reels WHERE reel_id = ?", (reel_id,)).fetchone()
        return _row_to_reel(row) if row is not None else None

    def reel_exists(self, reel_id: str) -> bool:
        row = self.conn.execute("SELECT 1 FROM reels WHERE reel_id = ?", (reel_id,)).fetchone()
        return row is not None

    def list_reels(
        self,
        source: ReelSource | Literal["all"] = "all",
        availability: ReelAvailability | None = None,
    ) -> list[ReelRecord]:
        clauses: list[str] = []
        params: list[Any] = []
        if source != "all":
            if source == "dm":
                clauses.append("source IN ('dm', 'both')")
            elif source == "feed":
                clauses.append("source IN ('feed', 'both')")
            else:
                clauses.append("source = ?")
                params.append(source)
        if availability is not None:
            clauses.append("availability = ?")
            params.append(availability)

        sql = "SELECT * FROM reels"
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)
        sql += " ORDER BY captured_at ASC, reel_id ASC"
        rows = self.conn.execute(sql, params).fetchall()
        return [_row_to_reel(r) for r in rows]

    def get_reels_needing_download(
        self,
        limit: int | None = None,
        force: bool = False,
    ) -> list[ReelRecord]:
        if force:
            sql = "SELECT * FROM reels WHERE source IN ('dm', 'both') ORDER BY captured_at ASC"
        else:
            sql = (
                "SELECT * FROM reels "
                "WHERE source IN ('dm', 'both') "
                "AND availability = 'unknown' "
                "AND video_path IS NULL "
                "ORDER BY captured_at ASC"
            )
        params: list[Any] = []
        if limit is not None:
            sql += " LIMIT ?"
            params.append(limit)
        rows = self.conn.execute(sql, params).fetchall()
        return [_row_to_reel(r) for r in rows]

    def get_reels_needing_media_prep(
        self,
        source: ReelSource | Literal["all"] = "all",
        limit: int | None = None,
        force: bool = False,
    ) -> list[ReelRecord]:
        clauses = ["video_path IS NOT NULL"]
        params: list[Any] = []
        if not force:
            clauses.append("frames_dir IS NULL")
        if source == "dm":
            clauses.append("source IN ('dm', 'both')")
        elif source == "feed":
            clauses.append("source IN ('feed', 'both')")
        elif source == "both":
            clauses.append("source = 'both'")

        sql = "SELECT * FROM reels WHERE " + " AND ".join(clauses) + " ORDER BY captured_at ASC"
        if limit is not None:
            sql += " LIMIT ?"
            params.append(limit)
        rows = self.conn.execute(sql, params).fetchall()
        return [_row_to_reel(r) for r in rows]

    def get_reels_needing_detection(
        self,
        detector_version: str,
        source: ReelSource | Literal["all"] = "all",
        limit: int | None = None,
        force: bool = False,
    ) -> list[ReelRecord]:
        clauses = ["r.availability NOT IN ('deleted', 'private')"]
        params: list[Any] = []
        if source == "dm":
            clauses.append("r.source IN ('dm', 'both')")
        elif source == "feed":
            clauses.append("r.source IN ('feed', 'both')")
        elif source == "both":
            clauses.append("r.source = 'both'")

        if not force:
            clauses.append(
                "NOT EXISTS ("
                "SELECT 1 FROM ai_assessments a "
                "WHERE a.reel_id = r.reel_id AND a.detector_version = ?"
                ")"
            )
            params.append(detector_version)

        sql = (
            "SELECT r.* FROM reels r WHERE " + " AND ".join(clauses) + " ORDER BY r.captured_at ASC"
        )
        if limit is not None:
            sql += " LIMIT ?"
            params.append(limit)
        rows = self.conn.execute(sql, params).fetchall()
        return [_row_to_reel(r) for r in rows]

    def list_dm_events(self) -> list[DMShareEvent]:
        rows = self.conn.execute(
            "SELECT * FROM dm_events ORDER BY timestamp_ms ASC, event_id ASC"
        ).fetchall()
        return [_row_to_dm_event(r) for r in rows]

    def get_latest_detector_version(self) -> str | None:
        row = self.conn.execute(
            "SELECT detector_version FROM ai_assessments ORDER BY assessed_at DESC, assessment_id DESC LIMIT 1"
        ).fetchone()
        return str(row["detector_version"]) if row is not None else None

    def list_assessments(self, detector_version: str | None = None) -> list[AIDetectionResult]:
        version = detector_version or self.get_latest_detector_version()
        if version is None:
            return []
        rows = self.conn.execute(
            "SELECT * FROM ai_assessments WHERE detector_version = ? ORDER BY assessed_at ASC",
            (version,),
        ).fetchall()
        return [_row_to_assessment(r) for r in rows]

    def list_ground_truth(self) -> list[GroundTruthLabel]:
        rows = self.conn.execute("SELECT * FROM ground_truth ORDER BY labeled_at ASC").fetchall()
        return [_row_to_ground_truth(r) for r in rows]

    def list_feed_sessions(self) -> list[FeedSessionRecord]:
        rows = self.conn.execute("SELECT * FROM feed_sessions ORDER BY started_at ASC").fetchall()
        return [_row_to_feed_session(r) for r in rows]

    def get_pipeline_status(self) -> dict[str, Any]:
        """Return aggregate table counts for pipeline progress visibility."""
        source_rows = self.conn.execute(
            "SELECT source, COUNT(*) AS cnt FROM reels GROUP BY source"
        ).fetchall()
        avail_rows = self.conn.execute(
            "SELECT availability, COUNT(*) AS cnt FROM reels GROUP BY availability"
        ).fetchall()
        version_rows = self.conn.execute(
            "SELECT detector_version, COUNT(*) AS cnt FROM ai_assessments GROUP BY detector_version"
        ).fetchall()

        total_reels = int(self.conn.execute("SELECT COUNT(*) FROM reels").fetchone()[0])
        videos_downloaded = int(
            self.conn.execute("SELECT COUNT(*) FROM reels WHERE video_path IS NOT NULL").fetchone()[
                0
            ]
        )
        frames_extracted = int(
            self.conn.execute("SELECT COUNT(*) FROM reels WHERE frames_dir IS NOT NULL").fetchone()[
                0
            ]
        )
        audio_extracted = int(
            self.conn.execute("SELECT COUNT(*) FROM reels WHERE audio_path IS NOT NULL").fetchone()[
                0
            ]
        )
        dm_events = int(self.conn.execute("SELECT COUNT(*) FROM dm_events").fetchone()[0])
        ground_truth = int(self.conn.execute("SELECT COUNT(*) FROM ground_truth").fetchone()[0])
        feed_sessions = int(self.conn.execute("SELECT COUNT(*) FROM feed_sessions").fetchone()[0])

        return {
            "total_reels": total_reels,
            "reels_by_source": {str(r["source"]): int(r["cnt"]) for r in source_rows},
            "reels_by_availability": {str(r["availability"]): int(r["cnt"]) for r in avail_rows},
            "videos_downloaded": videos_downloaded,
            "frames_extracted": frames_extracted,
            "audio_extracted": audio_extracted,
            "dm_events": dm_events,
            "assessments_by_version": {
                str(r["detector_version"]): int(r["cnt"]) for r in version_rows
            },
            "latest_detector_version": self.get_latest_detector_version(),
            "ground_truth_labels": ground_truth,
            "feed_sessions": feed_sessions,
        }
