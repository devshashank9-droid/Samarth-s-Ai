"""Persistent File Location Memory Store for Samarth's AI Workbench.

Tracks, remembers, and recalls all created, modified, saved, and referenced files
across turns and sessions using SQLite in logs/chat_history.db.
100% offline, local-first, air-gapped.
"""

from __future__ import annotations

import contextlib
import logging
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Iterator, List, Optional

from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)


class FileLocationRecord(BaseModel):
    """Schema for a persisted file location record."""

    id: int = Field(..., description="Unique database ID")
    file_path: str = Field(..., description="Workspace or relative file path")
    absolute_path: str = Field(..., description="Canonical absolute filesystem path")
    file_name: str = Field(..., description="Basename with extension")
    language: Optional[str] = Field(default=None, description="Programming language or format")
    action: str = Field(default="CREATED", description="Action: CREATED, MODIFIED, SAVED_SCRIPT, ACCESSED")
    purpose: Optional[str] = Field(default=None, description="Reason or context of file operation")
    session_id: Optional[str] = Field(default=None, description="Associated session identifier")
    created_at: str = Field(..., description="ISO 8601 creation timestamp")
    last_accessed_at: str = Field(..., description="ISO 8601 last accessed timestamp")


class FileMemoryStore:
    """Persistent SQLite-backed file location memory store."""

    DEFAULT_DB_PATH = "./logs/chat_history.db"

    def __init__(self, db_path: Optional[str | Path] = None) -> None:
        self.db_path = Path(db_path or self.DEFAULT_DB_PATH).resolve()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    @contextlib.contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        """Provide a managed SQLite connection."""
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode = WAL;")
        try:
            yield conn
        finally:
            conn.close()

    def _init_db(self) -> None:
        """Create file_locations table and index if they do not exist."""
        with self._connection() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS file_locations (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    file_path TEXT NOT NULL,
                    absolute_path TEXT NOT NULL UNIQUE,
                    file_name TEXT NOT NULL,
                    language TEXT,
                    action TEXT NOT NULL,
                    purpose TEXT,
                    session_id TEXT,
                    created_at TEXT NOT NULL,
                    last_accessed_at TEXT NOT NULL
                );
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_file_name ON file_locations(file_name);"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_file_accessed ON file_locations(last_accessed_at DESC);"
            )
            conn.commit()

    def record_file(
        self,
        file_path: str | Path,
        language: Optional[str] = None,
        action: str = "CREATED",
        purpose: Optional[str] = None,
        session_id: Optional[str] = None,
    ) -> FileLocationRecord:
        """Record or update a file location in memory."""
        path_obj = Path(file_path)
        abs_path = str(path_obj.resolve()) if path_obj.is_absolute() else str(Path(path_obj).resolve())
        rel_path = str(file_path).replace("\\", "/")
        file_name = path_obj.name
        now_iso = datetime.now().isoformat()

        # Infer language if not provided
        if not language and "." in file_name:
            ext = file_name.split(".")[-1].lower()
            lang_map = {
                "py": "python",
                "c": "c",
                "cpp": "cpp",
                "cc": "cpp",
                "cxx": "cpp",
                "h": "c",
                "hpp": "cpp",
                "js": "javascript",
                "jsx": "javascript",
                "ts": "typescript",
                "tsx": "typescript",
                "html": "html",
                "css": "css",
                "ps1": "powershell",
                "sh": "bash",
                "json": "json",
                "md": "markdown",
                "txt": "text",
            }
            language = lang_map.get(ext, ext)

        with self._connection() as conn:
            existing = conn.execute(
                "SELECT id, created_at FROM file_locations WHERE absolute_path = ?;",
                (abs_path,),
            ).fetchone()

            if existing:
                conn.execute(
                    """
                    UPDATE file_locations
                    SET file_path = ?,
                        file_name = ?,
                        language = COALESCE(?, language),
                        action = ?,
                        purpose = COALESCE(?, purpose),
                        session_id = COALESCE(?, session_id),
                        last_accessed_at = ?
                    WHERE absolute_path = ?;
                    """,
                    (rel_path, file_name, language, action, purpose, session_id, now_iso, abs_path),
                )
                rec_id = existing["id"]
                created_at = existing["created_at"]
            else:
                cursor = conn.execute(
                    """
                    INSERT INTO file_locations (
                        file_path, absolute_path, file_name, language,
                        action, purpose, session_id, created_at, last_accessed_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?);
                    """,
                    (rel_path, abs_path, file_name, language, action, purpose, session_id, now_iso, now_iso),
                )
                rec_id = cursor.lastrowid
                created_at = now_iso

            conn.commit()

        logger.info("Recorded file in memory: %s (%s, %s)", file_name, language, action)
        return FileLocationRecord(
            id=rec_id,
            file_path=rel_path,
            absolute_path=abs_path,
            file_name=file_name,
            language=language,
            action=action,
            purpose=purpose,
            session_id=session_id,
            created_at=created_at,
            last_accessed_at=now_iso,
        )

    def get_recent_files(self, limit: int = 15) -> List[FileLocationRecord]:
        """Retrieve the most recently accessed or created file locations."""
        with self._connection() as conn:
            rows = conn.execute(
                """
                SELECT id, file_path, absolute_path, file_name, language,
                       action, purpose, session_id, created_at, last_accessed_at
                FROM file_locations
                ORDER BY last_accessed_at DESC
                LIMIT ?;
                """,
                (limit,),
            ).fetchall()

            return [FileLocationRecord(**dict(r)) for r in rows]

    def find_files(self, query: str, limit: int = 10) -> List[FileLocationRecord]:
        """Search remembered files by name, path, extension, or purpose."""
        pattern = f"%{query.strip()}%"
        with self._connection() as conn:
            rows = conn.execute(
                """
                SELECT id, file_path, absolute_path, file_name, language,
                       action, purpose, session_id, created_at, last_accessed_at
                FROM file_locations
                WHERE file_name LIKE ?
                   OR file_path LIKE ?
                   OR language LIKE ?
                   OR purpose LIKE ?
                ORDER BY last_accessed_at DESC
                LIMIT ?;
                """,
                (pattern, pattern, pattern, pattern, limit),
            ).fetchall()

            return [FileLocationRecord(**dict(r)) for r in rows]

    def find_by_name(self, filename: str) -> Optional[FileLocationRecord]:
        """Find the most recent file matching an exact or fuzzy filename."""
        clean_name = Path(filename).name.lower()
        with self._connection() as conn:
            row = conn.execute(
                """
                SELECT id, file_path, absolute_path, file_name, language,
                       action, purpose, session_id, created_at, last_accessed_at
                FROM file_locations
                WHERE LOWER(file_name) = ? OR LOWER(file_name) LIKE ?
                ORDER BY last_accessed_at DESC
                LIMIT 1;
                """,
                (clean_name, f"%{clean_name}%"),
            ).fetchone()

            if row:
                return FileLocationRecord(**dict(row))
            return None

    def format_memory_summary(self, limit: int = 10) -> str:
        """Format remembered file locations into a clean markdown summary."""
        files = self.get_recent_files(limit=limit)
        if not files:
            return "No files currently remembered in local memory."

        lines = ["| File Name | Language | Action | Path | Last Accessed |",
                 "| :--- | :--- | :--- | :--- | :--- |"]
        for f in files:
            lang = f.language or "-"
            time_str = f.last_accessed_at[11:19] if len(f.last_accessed_at) >= 19 else f.last_accessed_at
            lines.append(f"| `{f.file_name}` | {lang} | {f.action} | `{f.file_path}` | {time_str} |")

        return "\n".join(lines)
