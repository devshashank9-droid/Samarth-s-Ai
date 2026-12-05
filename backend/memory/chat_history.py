"""Persistent Local Chat History Store for Sovereign AI Workbench.

Uses embedded SQLite database to persist session metadata, user prompts,
assistant responses, model provenance, and invoked tool traces.
100% local, air-gapped, zero external network dependency.
"""

from __future__ import annotations

import contextlib
import json
import logging
import sqlite3
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)


class ChatMessageRecord(BaseModel):
    """Schema for a persisted chat message record."""

    id: int = Field(..., description="Unique message database ID")
    session_id: str = Field(..., description="Parent session identifier")
    role: str = Field(..., description="Sender role (e.g. user, assistant, system)")
    content: str = Field(..., description="Text content of the message")
    timestamp: str = Field(..., description="ISO 8601 timestamp")
    model_used: Optional[str] = Field(default=None, description="LLM model name used for generation")
    tools_invoked: List[str] = Field(default_factory=list, description="Names of tools invoked during generation")


class ChatSessionRecord(BaseModel):
    """Schema for a persisted chat session record."""

    session_id: str = Field(..., description="Unique session identifier")
    created_at: str = Field(..., description="ISO 8601 creation timestamp")
    title: str = Field(default="New Session", description="Session title")
    message_count: int = Field(default=0, description="Number of messages in session")


class ChatHistoryStore:
    """SQLite-backed persistent history store."""

    DEFAULT_DB_PATH = "./logs/chat_history.db"

    def __init__(self, db_path: Optional[str | Path] = None) -> None:
        self.db_path = Path(db_path or self.DEFAULT_DB_PATH).resolve()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    @contextlib.contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        """Provide a managed SQLite connection, closing handle upon exit."""
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode = WAL;")
        conn.execute("PRAGMA foreign_keys = ON;")
        try:
            yield conn
        finally:
            conn.close()

    def _init_db(self) -> None:
        """Create sessions and messages tables if they do not exist."""
        with self._connection() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS sessions (
                    session_id TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL,
                    title TEXT NOT NULL
                );
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    model_used TEXT,
                    tools_invoked TEXT,
                    FOREIGN KEY (session_id) REFERENCES sessions (session_id) ON DELETE CASCADE
                );
                """
            )
            conn.commit()

    def create_session(
        self,
        title: Optional[str] = None,
        session_id: Optional[str] = None,
    ) -> str:
        """Create and store a new chat session."""
        sid = session_id or f"sess_{uuid.uuid4().hex[:12]}"
        now = datetime.now().isoformat()
        session_title = title or f"Session {now[:16].replace('T', ' ')}"

        with self._connection() as conn:
            conn.execute(
                "INSERT INTO sessions (session_id, created_at, title) VALUES (?, ?, ?);",
                (sid, now, session_title),
            )
            conn.commit()

        logger.info("Created chat session %s ('%s')", sid, session_title)
        return sid

    def save_message(
        self,
        session_id: str,
        role: str,
        content: str,
        model_used: Optional[str] = None,
        tools_invoked: Optional[List[str]] = None,
    ) -> int:
        """Save a message to the specified session."""
        self._ensure_session_exists(session_id)

        now = datetime.now().isoformat()
        tools_json = json.dumps(tools_invoked or [])

        with self._connection() as conn:
            cursor = conn.execute(
                """
                INSERT INTO messages (session_id, role, content, timestamp, model_used, tools_invoked)
                VALUES (?, ?, ?, ?, ?, ?);
                """,
                (session_id, role, content, now, model_used, tools_json),
            )
            conn.commit()
            return cursor.lastrowid or 0

    def get_session_history(
        self,
        session_id: str,
        limit: Optional[int] = None,
    ) -> List[ChatMessageRecord]:
        """Retrieve message history for a given session.

        When limit is specified, returns the most recent `limit` messages
        in ascending chronological order so the latest interaction is always included.
        """
        if limit is not None:
            query = """
                SELECT id, session_id, role, content, timestamp, model_used, tools_invoked
                FROM (
                    SELECT id, session_id, role, content, timestamp, model_used, tools_invoked
                    FROM messages
                    WHERE session_id = ?
                    ORDER BY id DESC
                    LIMIT ?
                )
                ORDER BY id ASC
            """
            params: List[Any] = [session_id, limit]
        else:
            query = """
                SELECT id, session_id, role, content, timestamp, model_used, tools_invoked
                FROM messages
                WHERE session_id = ?
                ORDER BY id ASC
            """
            params = [session_id]

        messages: List[ChatMessageRecord] = []
        with self._connection() as conn:
            cursor = conn.execute(query, params)
            for row in cursor.fetchall():
                tools = []
                if row["tools_invoked"]:
                    try:
                        tools = json.loads(row["tools_invoked"])
                    except Exception:
                        tools = []

                messages.append(
                    ChatMessageRecord(
                        id=row["id"],
                        session_id=row["session_id"],
                        role=row["role"],
                        content=row["content"],
                        timestamp=row["timestamp"],
                        model_used=row["model_used"],
                        tools_invoked=tools,
                    )
                )

        return messages

    def list_sessions(self, limit: int = 50) -> List[ChatSessionRecord]:
        """List stored chat sessions with message counts."""
        query = """
            SELECT s.session_id, s.created_at, s.title, COUNT(m.id) as message_count
            FROM sessions s
            LEFT JOIN messages m ON s.session_id = m.session_id
            GROUP BY s.session_id
            ORDER BY s.created_at DESC
            LIMIT ?;
        """
        sessions: List[ChatSessionRecord] = []
        with self._connection() as conn:
            cursor = conn.execute(query, (limit,))
            for row in cursor.fetchall():
                sessions.append(
                    ChatSessionRecord(
                        session_id=row["session_id"],
                        created_at=row["created_at"],
                        title=row["title"],
                        message_count=row["message_count"],
                    )
                )

        return sessions

    def delete_session(self, session_id: str) -> bool:
        """Delete a session and all its messages."""
        with self._connection() as conn:
            cursor = conn.execute("DELETE FROM sessions WHERE session_id = ?;", (session_id,))
            conn.commit()
            return cursor.rowcount > 0

    def _ensure_session_exists(self, session_id: str) -> None:
        """Verify session exists; create automatic entry if missing."""
        with self._connection() as conn:
            cursor = conn.execute("SELECT session_id FROM sessions WHERE session_id = ?;", (session_id,))
            if not cursor.fetchone():
                now = datetime.now().isoformat()
                conn.execute(
                    "INSERT INTO sessions (session_id, created_at, title) VALUES (?, ?, ?);",
                    (session_id, now, f"Session {now[:16].replace('T', ' ')}"),
                )
                conn.commit()
