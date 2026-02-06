"""Tests for the Database class in app/models.py."""

import os
import sqlite3
import tempfile

import pytest

from app.models import Database


@pytest.fixture
def db():
    """Create a temporary database for each test."""
    fd, path = tempfile.mkstemp(suffix=".db")
    os.close(fd)
    database = Database(path)
    database.init_db()
    yield database
    os.unlink(path)


# ── init_db ────────────────────────────────────────────────────────────


class TestInitDb:
    def test_creates_all_four_tables(self, db: Database):
        conn = sqlite3.connect(db.db_path)
        tables = {
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }
        conn.close()
        assert {"series", "voice_assignments", "chapters", "segments"}.issubset(tables)

    def test_idempotent(self, db: Database):
        """Calling init_db twice should not raise."""
        db.init_db()


# ── Series CRUD ────────────────────────────────────────────────────────


class TestSeries:
    def test_create_and_get_series(self, db: Database):
        sid = db.create_series("My Series")
        series = db.get_series(sid)
        assert series is not None
        assert series["name"] == "My Series"
        assert series["narrator_voice_id"] == "am_adam"
        assert series["inner_monologue_mode"] == "narrator"

    def test_create_series_custom_defaults(self, db: Database):
        sid = db.create_series(
            "Custom", narrator_voice_id="af_bella", inner_monologue_mode="character"
        )
        series = db.get_series(sid)
        assert series["narrator_voice_id"] == "af_bella"
        assert series["inner_monologue_mode"] == "character"

    def test_get_series_not_found(self, db: Database):
        assert db.get_series(9999) is None

    def test_list_series_empty(self, db: Database):
        assert db.list_series() == []

    def test_list_series_returns_all(self, db: Database):
        db.create_series("Series A")
        db.create_series("Series B")
        result = db.list_series()
        assert len(result) == 2
        names = {s["name"] for s in result}
        assert names == {"Series A", "Series B"}

    def test_unique_series_name(self, db: Database):
        db.create_series("Duplicate")
        with pytest.raises(sqlite3.IntegrityError):
            db.create_series("Duplicate")


# ── Chapter CRUD ───────────────────────────────────────────────────────


class TestChapter:
    def test_create_and_get_chapter(self, db: Database):
        sid = db.create_series("S")
        cid = db.create_chapter(sid, "Chapter text here", title="Ch 1", chapter_number=1)
        chapter = db.get_chapter(cid)
        assert chapter is not None
        assert chapter["raw_text"] == "Chapter text here"
        assert chapter["title"] == "Ch 1"
        assert chapter["chapter_number"] == 1
        assert chapter["series_id"] == sid
        assert chapter["audio_path"] is None

    def test_create_chapter_minimal(self, db: Database):
        sid = db.create_series("S")
        cid = db.create_chapter(sid, "Some text")
        chapter = db.get_chapter(cid)
        assert chapter["title"] is None
        assert chapter["chapter_number"] is None

    def test_get_chapter_not_found(self, db: Database):
        assert db.get_chapter(9999) is None


class TestListChapters:
    def test_list_chapters_empty(self, db: Database):
        assert db.list_chapters() == []

    def test_list_chapters_returns_recent_first(self, db: Database):
        sid = db.create_series("S")
        cid1 = db.create_chapter(sid, "First chapter", title="Ch 1")
        cid2 = db.create_chapter(sid, "Second chapter", title="Ch 2")
        result = db.list_chapters()
        assert len(result) == 2
        # Newest first (higher ID = created later)
        assert result[0]["id"] == cid2
        assert result[1]["id"] == cid1

    def test_list_chapters_includes_series_name(self, db: Database):
        sid = db.create_series("My Novel")
        db.create_chapter(sid, "Some text", title="Ch 1")
        result = db.list_chapters()
        assert len(result) == 1
        assert result[0]["series_name"] == "My Novel"

    def test_list_chapters_respects_limit(self, db: Database):
        sid = db.create_series("S")
        for i in range(5):
            db.create_chapter(sid, f"Text {i}", title=f"Ch {i}")
        result = db.list_chapters(limit=3)
        assert len(result) == 3

    def test_list_chapters_across_series(self, db: Database):
        s1 = db.create_series("Series A")
        s2 = db.create_series("Series B")
        db.create_chapter(s1, "Text A", title="Ch A")
        db.create_chapter(s2, "Text B", title="Ch B")
        result = db.list_chapters()
        assert len(result) == 2
        series_names = {r["series_name"] for r in result}
        assert series_names == {"Series A", "Series B"}


# ── Segment operations ─────────────────────────────────────────────────


class TestSegments:
    def test_save_and_get_segments_ordered(self, db: Database):
        sid = db.create_series("S")
        cid = db.create_chapter(sid, "text")
        segments = [
            {"speaker": "Narrator", "text": "He walked in.", "voice_id": "am_adam"},
            {"speaker": "Alice", "text": "Hello!", "voice_id": "af_bella"},
            {"speaker": "Narrator", "text": "She said.", "voice_id": "am_adam"},
        ]
        db.save_segments(cid, segments)
        result = db.get_segments(cid)
        assert len(result) == 3
        assert result[0]["speaker"] == "Narrator"
        assert result[0]["text"] == "He walked in."
        assert result[0]["seq_order"] == 0
        assert result[1]["speaker"] == "Alice"
        assert result[1]["seq_order"] == 1
        assert result[2]["seq_order"] == 2

    def test_save_segments_replaces_existing(self, db: Database):
        sid = db.create_series("S")
        cid = db.create_chapter(sid, "text")
        db.save_segments(
            cid,
            [{"speaker": "A", "text": "old", "voice_id": "v1"}],
        )
        db.save_segments(
            cid,
            [{"speaker": "B", "text": "new", "voice_id": "v2"}],
        )
        result = db.get_segments(cid)
        assert len(result) == 1
        assert result[0]["speaker"] == "B"

    def test_get_segments_empty(self, db: Database):
        sid = db.create_series("S")
        cid = db.create_chapter(sid, "text")
        assert db.get_segments(cid) == []


# ── Voice assignment operations ────────────────────────────────────────


class TestVoiceAssignments:
    def test_save_and_get_voice_assignments(self, db: Database):
        sid = db.create_series("S")
        db.save_voice_assignment(sid, "Alice", "af_bella", description="Young woman")
        db.save_voice_assignment(sid, "Bob", "am_adam")
        assignments = db.get_voice_assignments(sid)
        assert assignments == {"Alice": "af_bella", "Bob": "am_adam"}

    def test_upsert_replaces_voice(self, db: Database):
        sid = db.create_series("S")
        db.save_voice_assignment(sid, "Alice", "af_bella")
        db.save_voice_assignment(sid, "Alice", "af_nicole")
        assignments = db.get_voice_assignments(sid)
        assert assignments["Alice"] == "af_nicole"

    def test_upsert_results_in_single_record(self, db: Database):
        sid = db.create_series("S")
        db.save_voice_assignment(sid, "Alice", "af_bella")
        db.save_voice_assignment(sid, "Alice", "af_nicole")
        # Verify only one record exists
        conn = sqlite3.connect(db.db_path)
        count = conn.execute(
            "SELECT COUNT(*) FROM voice_assignments WHERE series_id = ? AND character_name = ?",
            (sid, "Alice"),
        ).fetchone()[0]
        conn.close()
        assert count == 1

    def test_get_voice_assignments_empty(self, db: Database):
        sid = db.create_series("S")
        assert db.get_voice_assignments(sid) == {}

    def test_voice_assignments_scoped_to_series(self, db: Database):
        s1 = db.create_series("S1")
        s2 = db.create_series("S2")
        db.save_voice_assignment(s1, "Alice", "af_bella")
        db.save_voice_assignment(s2, "Alice", "af_nicole")
        assert db.get_voice_assignments(s1) == {"Alice": "af_bella"}
        assert db.get_voice_assignments(s2) == {"Alice": "af_nicole"}


# ── Update operations ──────────────────────────────────────────────────


class TestUpdates:
    def test_update_chapter_audio_path(self, db: Database):
        sid = db.create_series("S")
        cid = db.create_chapter(sid, "text")
        db.update_chapter_audio_path(cid, "/output/ch1.mp3")
        chapter = db.get_chapter(cid)
        assert chapter["audio_path"] == "/output/ch1.mp3"

    def test_update_series_settings_inner_monologue(self, db: Database):
        sid = db.create_series("S")
        db.update_series_settings(sid, inner_monologue_mode="character")
        series = db.get_series(sid)
        assert series["inner_monologue_mode"] == "character"

    def test_update_series_settings_narrator_voice(self, db: Database):
        sid = db.create_series("S")
        db.update_series_settings(sid, narrator_voice_id="af_bella")
        series = db.get_series(sid)
        assert series["narrator_voice_id"] == "af_bella"

    def test_update_series_settings_multiple(self, db: Database):
        sid = db.create_series("S")
        db.update_series_settings(
            sid, narrator_voice_id="af_bella", inner_monologue_mode="character"
        )
        series = db.get_series(sid)
        assert series["narrator_voice_id"] == "af_bella"
        assert series["inner_monologue_mode"] == "character"

    def test_update_series_settings_ignores_unknown_keys(self, db: Database):
        sid = db.create_series("S")
        db.update_series_settings(sid, unknown_field="value")
        series = db.get_series(sid)
        assert series["name"] == "S"  # unchanged


# ── App factory integration ────────────────────────────────────────────


class TestAppFactoryIntegration:
    def test_database_created_on_app_start(self):
        """Verify that creating the app initializes the database."""
        from app import create_app
        from app.config import Config

        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = os.path.join(tmpdir, "test.db")
            config = Config(database_path=db_path, output_dir=os.path.join(tmpdir, "out"))
            app = create_app(config)

            # The database should exist and have tables
            assert os.path.exists(db_path)
            db = app.config["DATABASE"]
            assert isinstance(db, Database)

            # Verify tables exist by doing a simple operation
            sid = db.create_series("Test Series")
            assert db.get_series(sid) is not None
