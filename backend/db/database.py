"""SQLite storage and query helpers for TruthFrame AI analysis history."""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

from backend.core.config import DB_PATH
from backend.schemas.analysis import (
    AnalysisResponse,
    HistoryListItem,
    HistoryListResponse,
    HistoryStats,
)


@contextmanager
def get_connection(db_path: Path = DB_PATH) -> Iterator[sqlite3.Connection]:
    """Open a SQLite connection with row access and automatic cleanup."""
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), timeout=15.0)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(db_path: Path = DB_PATH) -> None:
    """Create the analyses table and indexes if they do not exist."""
    with get_connection(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS analyses (
                analysis_id TEXT PRIMARY KEY,
                report_id TEXT UNIQUE NOT NULL,
                filename TEXT NOT NULL,
                sha256_hash TEXT NOT NULL,
                prediction TEXT NOT NULL,
                raw_prediction TEXT NOT NULL,
                real_score REAL NOT NULL,
                fake_score REAL NOT NULL,
                confidence REAL NOT NULL,
                model_version TEXT NOT NULL,
                analyzed_at TEXT NOT NULL,
                report_status TEXT NOT NULL,
                duration_seconds REAL NOT NULL,
                resolution TEXT NOT NULL,
                fps REAL NOT NULL,
                file_size_bytes INTEGER NOT NULL,
                payload_json TEXT NOT NULL
            )
            """
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_analyses_analyzed_at ON analyses (analyzed_at DESC)"
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_analyses_prediction ON analyses (prediction)"
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_analyses_sha256 ON analyses (sha256_hash)"
        )


def save_analysis(record: AnalysisResponse, db_path: Path = DB_PATH) -> None:
    """Persist a completed video analysis record to SQLite."""
    init_db(db_path)
    payload_json = record.model_dump_json()
    with get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT INTO analyses (
                analysis_id,
                report_id,
                filename,
                sha256_hash,
                prediction,
                raw_prediction,
                real_score,
                fake_score,
                confidence,
                model_version,
                analyzed_at,
                report_status,
                duration_seconds,
                resolution,
                fps,
                file_size_bytes,
                payload_json
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                record.analysis_id,
                record.report_id,
                record.filename,
                record.metadata.sha256_hash,
                record.prediction,
                record.raw_prediction,
                record.real_score,
                record.fake_score,
                record.confidence,
                record.ledger.model_version,
                record.analyzed_at,
                record.ledger.report_status,
                record.metadata.duration_seconds,
                record.metadata.resolution,
                record.metadata.fps,
                record.metadata.file_size_bytes,
                payload_json,
            ),
        )


def get_history_stats(db_path: Path = DB_PATH) -> HistoryStats:
    """Compute aggregate counts and average confidence across all stored records."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        row = conn.execute(
            """
            SELECT
                COUNT(*) AS total_analyses,
                COALESCE(SUM(CASE WHEN prediction = 'REAL' THEN 1 ELSE 0 END), 0) AS real_count,
                COALESCE(SUM(CASE WHEN prediction = 'FAKE' THEN 1 ELSE 0 END), 0) AS fake_count,
                COALESCE(SUM(CASE WHEN prediction = 'INCONCLUSIVE' THEN 1 ELSE 0 END), 0) AS inconclusive_count,
                COALESCE(AVG(confidence), 0.0) AS average_confidence
            FROM analyses
            """
        ).fetchone()
    return HistoryStats(
        total_analyses=int(row["total_analyses"]),
        real_count=int(row["real_count"]),
        fake_count=int(row["fake_count"]),
        inconclusive_count=int(row["inconclusive_count"]),
        average_confidence=round(float(row["average_confidence"]), 2),
    )


def list_analyses(
    search: str | None = None,
    prediction: str | None = None,
    limit: int = 50,
    offset: int = 0,
    db_path: Path = DB_PATH,
) -> HistoryListResponse:
    """List analysis summaries with optional search and prediction filter."""
    init_db(db_path)
    clauses: list[str] = []
    params: list[object] = []

    if search and search.strip():
        pattern = f"%{search.strip()}%"
        clauses.append(
            "(filename LIKE ? OR sha256_hash LIKE ? OR report_id LIKE ? OR analysis_id LIKE ?)"
        )
        params.extend([pattern, pattern, pattern, pattern])

    if prediction and prediction.upper() in {"REAL", "FAKE", "INCONCLUSIVE"}:
        clauses.append("prediction = ?")
        params.append(prediction.upper())

    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""

    with get_connection(db_path) as conn:
        total_row = conn.execute(
            f"SELECT COUNT(*) AS cnt FROM analyses {where_sql}",
            params,
        ).fetchone()
        rows = conn.execute(
            f"""
            SELECT
                analysis_id,
                report_id,
                filename,
                sha256_hash,
                prediction,
                raw_prediction,
                real_score,
                fake_score,
                confidence,
                model_version,
                analyzed_at,
                report_status,
                duration_seconds,
                resolution,
                fps,
                file_size_bytes
            FROM analyses
            {where_sql}
            ORDER BY analyzed_at DESC
            LIMIT ? OFFSET ?
            """,
            [*params, limit, offset],
        ).fetchall()

    items = [
        HistoryListItem(
            analysis_id=row["analysis_id"],
            report_id=row["report_id"],
            filename=row["filename"],
            sha256_hash=row["sha256_hash"],
            prediction=row["prediction"],
            raw_prediction=row["raw_prediction"],
            real_score=float(row["real_score"]),
            fake_score=float(row["fake_score"]),
            confidence=float(row["confidence"]),
            model_version=row["model_version"],
            analyzed_at=row["analyzed_at"],
            report_status=row["report_status"],
            duration_seconds=float(row["duration_seconds"]),
            resolution=row["resolution"],
            fps=float(row["fps"]),
            file_size_bytes=int(row["file_size_bytes"]),
        )
        for row in rows
    ]

    return HistoryListResponse(
        items=items,
        total=int(total_row["cnt"]),
        stats=get_history_stats(db_path),
    )


def get_analysis(analysis_id: str, db_path: Path = DB_PATH) -> AnalysisResponse | None:
    """Retrieve a full analysis record by analysis_id or report_id."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        row = conn.execute(
            """
            SELECT payload_json, report_status
            FROM analyses
            WHERE analysis_id = ? OR report_id = ?
            LIMIT 1
            """,
            (analysis_id, analysis_id),
        ).fetchone()

    if row is None:
        return None

    payload = json.loads(row["payload_json"])
    if "ledger" in payload:
        payload["ledger"]["report_status"] = row["report_status"]
    return AnalysisResponse.model_validate(payload)


def mark_report_generated(analysis_id: str, db_path: Path = DB_PATH) -> None:
    """Update report_status once a PDF forensic report has been exported."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        conn.execute(
            """
            UPDATE analyses
            SET report_status = 'PDF Exported'
            WHERE analysis_id = ? OR report_id = ?
            """,
            (analysis_id, analysis_id),
        )


def delete_analysis(analysis_id: str, db_path: Path = DB_PATH) -> bool:
    """Delete a single analysis record. Returns True if a row was removed."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        cursor = conn.execute(
            "DELETE FROM analyses WHERE analysis_id = ? OR report_id = ?",
            (analysis_id, analysis_id),
        )
        return cursor.rowcount > 0


def clear_analyses(db_path: Path = DB_PATH) -> int:
    """Delete all analysis records and return the number removed."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        cursor = conn.execute("DELETE FROM analyses")
        return int(cursor.rowcount)
