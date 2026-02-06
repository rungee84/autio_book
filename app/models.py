"""Database layer for Story Narrator.

Provides a Database class wrapping SQLite operations for series, chapters,
segments, and voice assignments.
"""

import sqlite3


class Database:
    """SQLite database wrapper for Story Narrator persistence."""

    def __init__(self, db_path: str):
        self.db_path = db_path

    def _get_connection(self) -> sqlite3.Connection:
        """Create a new database connection with row factory enabled."""
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        return conn

    def init_db(self) -> None:
        """Create tables if they don't exist."""
        conn = self._get_connection()
        try:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS series (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT NOT NULL UNIQUE,
                    narrator_voice_id TEXT NOT NULL DEFAULT 'am_adam',
                    inner_monologue_mode TEXT NOT NULL DEFAULT 'narrator',
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );

                CREATE TABLE IF NOT EXISTS voice_assignments (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    series_id INTEGER NOT NULL,
                    character_name TEXT NOT NULL,
                    voice_id TEXT NOT NULL,
                    description TEXT,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY (series_id) REFERENCES series(id),
                    UNIQUE(series_id, character_name)
                );

                CREATE TABLE IF NOT EXISTS chapters (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    series_id INTEGER NOT NULL,
                    title TEXT,
                    chapter_number INTEGER,
                    raw_text TEXT NOT NULL,
                    audio_path TEXT,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY (series_id) REFERENCES series(id)
                );

                CREATE TABLE IF NOT EXISTS segments (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    chapter_id INTEGER NOT NULL,
                    seq_order INTEGER NOT NULL,
                    speaker TEXT NOT NULL,
                    text TEXT NOT NULL,
                    voice_id TEXT NOT NULL,
                    FOREIGN KEY (chapter_id) REFERENCES chapters(id)
                );
                """
            )
            conn.commit()
        finally:
            conn.close()

    # ── Series operations ──────────────────────────────────────────────

    def create_series(
        self,
        name: str,
        narrator_voice_id: str = "am_adam",
        inner_monologue_mode: str = "narrator",
    ) -> int:
        """Create a new series. Returns the new series ID.

        Raises sqlite3.IntegrityError if the name already exists.
        """
        conn = self._get_connection()
        try:
            cursor = conn.execute(
                "INSERT INTO series (name, narrator_voice_id, inner_monologue_mode) "
                "VALUES (?, ?, ?)",
                (name, narrator_voice_id, inner_monologue_mode),
            )
            conn.commit()
            return cursor.lastrowid
        finally:
            conn.close()

    def get_series(self, series_id: int) -> dict | None:
        """Retrieve a series by ID. Returns a dict or None if not found."""
        conn = self._get_connection()
        try:
            row = conn.execute(
                "SELECT * FROM series WHERE id = ?", (series_id,)
            ).fetchone()
            return dict(row) if row else None
        finally:
            conn.close()

    def list_series(self) -> list[dict]:
        """Return all series ordered by creation date (newest first)."""
        conn = self._get_connection()
        try:
            rows = conn.execute(
                "SELECT * FROM series ORDER BY created_at DESC"
            ).fetchall()
            return [dict(r) for r in rows]
        finally:
            conn.close()

    # ── Chapter operations ─────────────────────────────────────────────

    def create_chapter(
        self,
        series_id: int,
        raw_text: str,
        title: str = None,
        chapter_number: int = None,
    ) -> int:
        """Store chapter text. Returns the new chapter ID."""
        conn = self._get_connection()
        try:
            cursor = conn.execute(
                "INSERT INTO chapters (series_id, raw_text, title, chapter_number) "
                "VALUES (?, ?, ?, ?)",
                (series_id, raw_text, title, chapter_number),
            )
            conn.commit()
            return cursor.lastrowid
        finally:
            conn.close()

    def get_chapter(self, chapter_id: int) -> dict | None:
        """Retrieve a chapter by ID. Returns a dict or None if not found."""
        conn = self._get_connection()
        try:
            row = conn.execute(
                "SELECT * FROM chapters WHERE id = ?", (chapter_id,)
            ).fetchone()
            return dict(row) if row else None
        finally:
            conn.close()

    def list_chapters(self, limit: int = 20) -> list[dict]:
        """Return recent chapters ordered by creation date (newest first).

        Includes series name via a JOIN for display purposes.
        """
        conn = self._get_connection()
        try:
            rows = conn.execute(
                "SELECT chapters.*, series.name AS series_name "
                "FROM chapters "
                "JOIN series ON chapters.series_id = series.id "
                "ORDER BY chapters.created_at DESC, chapters.id DESC "
                "LIMIT ?",
                (limit,),
            ).fetchall()
            return [dict(r) for r in rows]
        finally:
            conn.close()


    # ── Segment operations ─────────────────────────────────────────────

    def save_segments(self, chapter_id: int, segments: list[dict]) -> None:
        """Store segments with sequence ordering.

        Deletes any existing segments for the chapter first, then inserts
        the new segments with seq_order based on list position.
        """
        conn = self._get_connection()
        try:
            conn.execute(
                "DELETE FROM segments WHERE chapter_id = ?", (chapter_id,)
            )
            conn.executemany(
                "INSERT INTO segments (chapter_id, seq_order, speaker, text, voice_id) "
                "VALUES (?, ?, ?, ?, ?)",
                [
                    (
                        chapter_id,
                        idx,
                        seg["speaker"],
                        seg["text"],
                        seg["voice_id"],
                    )
                    for idx, seg in enumerate(segments)
                ],
            )
            conn.commit()
        finally:
            conn.close()

    def get_segments(self, chapter_id: int) -> list[dict]:
        """Retrieve segments for a chapter ordered by seq_order."""
        conn = self._get_connection()
        try:
            rows = conn.execute(
                "SELECT * FROM segments WHERE chapter_id = ? ORDER BY seq_order",
                (chapter_id,),
            ).fetchall()
            return [dict(r) for r in rows]
        finally:
            conn.close()

    # ── Voice assignment operations ────────────────────────────────────

    def save_voice_assignment(
        self,
        series_id: int,
        character_name: str,
        voice_id: str,
        description: str = None,
    ) -> None:
        """Upsert a voice assignment using INSERT OR REPLACE.

        Enforces the UNIQUE(series_id, character_name) constraint by
        replacing any existing row for the same series/character pair.
        """
        conn = self._get_connection()
        try:
            conn.execute(
                "INSERT OR REPLACE INTO voice_assignments "
                "(series_id, character_name, voice_id, description) "
                "VALUES (?, ?, ?, ?)",
                (series_id, character_name, voice_id, description),
            )
            conn.commit()
        finally:
            conn.close()

    def get_voice_assignments(self, series_id: int) -> dict[str, str]:
        """Return {character_name: voice_id} for a series."""
        conn = self._get_connection()
        try:
            rows = conn.execute(
                "SELECT character_name, voice_id FROM voice_assignments "
                "WHERE series_id = ?",
                (series_id,),
            ).fetchall()
            return {row["character_name"]: row["voice_id"] for row in rows}
        finally:
            conn.close()

    # ── Update operations ──────────────────────────────────────────────

    def update_chapter_audio_path(
        self, chapter_id: int, audio_path: str
    ) -> None:
        """Set the audio_path for a chapter after audio generation."""
        conn = self._get_connection()
        try:
            conn.execute(
                "UPDATE chapters SET audio_path = ? WHERE id = ?",
                (audio_path, chapter_id),
            )
            conn.commit()
        finally:
            conn.close()

    def update_series_settings(self, series_id: int, **kwargs) -> None:
        """Update series settings.

        Accepts keyword arguments for any updatable column:
        narrator_voice_id, inner_monologue_mode, name.
        """
        allowed = {"narrator_voice_id", "inner_monologue_mode", "name"}
        updates = {k: v for k, v in kwargs.items() if k in allowed}
        if not updates:
            return

        set_clause = ", ".join(f"{col} = ?" for col in updates)
        values = list(updates.values()) + [series_id]

        conn = self._get_connection()
        try:
            conn.execute(
                f"UPDATE series SET {set_clause} WHERE id = ?",
                values,
            )
            conn.commit()
        finally:
            conn.close()
