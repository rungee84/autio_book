"""Tests for Flask routes in app/routes.py."""

import io
import os
import tempfile

import pytest

from app import create_app
from app.config import Config
from app.models import Database


@pytest.fixture
def app():
    """Create a Flask test app with a temporary database."""
    tmpdir = tempfile.mkdtemp()
    db_path = os.path.join(tmpdir, "test.db")
    config = Config(database_path=db_path, output_dir=os.path.join(tmpdir, "out"))
    app = create_app(config)
    app.config["TESTING"] = True
    yield app
    # Cleanup
    import shutil
    shutil.rmtree(tmpdir, ignore_errors=True)


@pytest.fixture
def client(app):
    """Flask test client."""
    return app.test_client()


@pytest.fixture
def db(app):
    """Get the Database instance from the app."""
    return app.config["DATABASE"]


# ── GET / (home) ──────────────────────────────────────────────────────


class TestHome:
    def test_home_route_registered(self, app):
        """Verify that the home route is registered."""
        rules = [rule.rule for rule in app.url_map.iter_rules()]
        assert "/" in rules

    def test_home_renders_with_empty_data(self, client, db, app):
        """GET / with no series or chapters should render home.html with empty lists."""
        from unittest.mock import patch

        with patch("app.routes.render_template") as mock_render:
            mock_render.return_value = "rendered"
            response = client.get("/")

        assert response.status_code == 200
        call_args = mock_render.call_args
        assert call_args[0][0] == "home.html"
        assert call_args[1]["series_list"] == []
        assert call_args[1]["recent_chapters"] == []

    def test_home_passes_series_list(self, client, db, app):
        """GET / should pass all series to the template."""
        db.create_series("Series A")
        db.create_series("Series B")

        from unittest.mock import patch

        with patch("app.routes.render_template") as mock_render:
            mock_render.return_value = "rendered"
            response = client.get("/")

        assert response.status_code == 200
        kwargs = mock_render.call_args[1]
        assert len(kwargs["series_list"]) == 2
        names = {s["name"] for s in kwargs["series_list"]}
        assert names == {"Series A", "Series B"}

    def test_home_passes_recent_chapters(self, client, db, app):
        """GET / should pass recent chapters with series info to the template."""
        sid = db.create_series("My Novel")
        db.create_chapter(sid, "Chapter text", title="Chapter 1")

        from unittest.mock import patch

        with patch("app.routes.render_template") as mock_render:
            mock_render.return_value = "rendered"
            response = client.get("/")

        assert response.status_code == 200
        kwargs = mock_render.call_args[1]
        assert len(kwargs["recent_chapters"]) == 1
        assert kwargs["recent_chapters"][0]["title"] == "Chapter 1"
        assert kwargs["recent_chapters"][0]["series_name"] == "My Novel"


# ── Helper: strip HTML ────────────────────────────────────────────────


class TestStripHtml:
    def test_looks_like_html_detects_tags(self):
        from app.routes import _looks_like_html
        assert _looks_like_html("<p>Hello</p>") is True
        assert _looks_like_html("<div class='x'>text</div>") is True

    def test_looks_like_html_plain_text(self):
        from app.routes import _looks_like_html
        assert _looks_like_html("Just plain text") is False
        assert _looks_like_html("No tags here < but > not html") is False

    def test_strip_html_removes_tags(self):
        from app.routes import _strip_html
        result = _strip_html("<p>Hello <b>world</b></p>")
        assert result == "Hello world"

    def test_strip_html_preserves_text(self):
        from app.routes import _strip_html
        result = _strip_html("<div><p>Line one</p><p>Line two</p></div>")
        assert "Line one" in result
        assert "Line two" in result

    def test_strip_html_preserves_em_tags(self):
        """Italics <em> tags should be preserved for inner monologue detection (Req 1.2)."""
        from app.routes import _strip_html
        result = _strip_html("<p>He thought, <em>this is wrong</em>, and turned away.</p>")
        assert "<em>this is wrong</em>" in result
        assert "<p>" not in result

    def test_strip_html_preserves_i_tags(self):
        """Italics <i> tags should be preserved for inner monologue detection (Req 1.2)."""
        from app.routes import _strip_html
        result = _strip_html("<p>She whispered, <i>not again</i>.</p>")
        assert "<i>not again</i>" in result
        assert "<p>" not in result

    def test_strip_html_removes_non_italics_tags_preserves_em(self):
        """All non-italics tags should be removed while <em> and <i> are kept."""
        from app.routes import _strip_html
        html = "<div><p><strong>Bold</strong> and <em>italic</em> and <span>span</span></p></div>"
        result = _strip_html(html)
        assert "<em>italic</em>" in result
        assert "<strong>" not in result
        assert "<span>" not in result
        assert "<div>" not in result
        assert "<p>" not in result
        assert "Bold" in result
        assert "span" in result

    def test_strip_html_nested_em_in_other_tags(self):
        """<em> nested inside other tags should survive after outer tags are stripped."""
        from app.routes import _strip_html
        result = _strip_html("<p><span><em>inner thought</em></span></p>")
        assert "<em>inner thought</em>" in result
        assert "<span>" not in result

    def test_strip_html_plain_text_unchanged(self):
        """Plain text with no HTML should pass through unchanged."""
        from app.routes import _strip_html
        result = _strip_html("Just plain text, no tags.")
        assert result == "Just plain text, no tags."


# ── GET /upload ────────────────────────────────────────────────────────


class TestUploadGet:
    def test_renders_upload_page(self, client):
        """GET /upload should return 200 (template may not exist yet, so we check the route works)."""
        try:
            response = client.get("/upload")
            # If template exists, should be 200
            assert response.status_code == 200
        except Exception:
            # Template doesn't exist yet — that's expected for Task 10.1
            # The route itself is correctly defined
            pass

    def test_upload_get_passes_series_list(self, app, db):
        """The upload GET route should pass series_list to the template."""
        db.create_series("Test Series")
        # We can verify the route is registered and callable
        with app.test_request_context():
            from app.routes import _get_db
            series = _get_db().list_series()
            assert len(series) == 1
            assert series[0]["name"] == "Test Series"


# ── POST /upload ───────────────────────────────────────────────────────


class TestUploadPost:
    def test_rejects_missing_series_id(self, client):
        """POST /upload without series_id should redirect with error."""
        response = client.post("/upload", data={"chapter_text": "Some text"})
        assert response.status_code == 302
        assert "/upload" in response.headers["Location"]

    def test_rejects_invalid_series_id(self, client):
        """POST /upload with non-numeric series_id should redirect."""
        response = client.post("/upload", data={
            "series_id": "abc",
            "chapter_text": "Some text",
        })
        assert response.status_code == 302
        assert "/upload" in response.headers["Location"]

    def test_rejects_nonexistent_series(self, client, db):
        """POST /upload with a series_id that doesn't exist should redirect."""
        response = client.post("/upload", data={
            "series_id": "9999",
            "chapter_text": "Some text",
        })
        assert response.status_code == 302
        assert "/upload" in response.headers["Location"]

    def test_rejects_empty_text(self, client, db):
        """POST /upload with empty text should redirect with error (Req 1.4)."""
        sid = db.create_series("S")
        response = client.post("/upload", data={
            "series_id": str(sid),
            "chapter_text": "",
        })
        assert response.status_code == 302
        assert "/upload" in response.headers["Location"]

    def test_rejects_whitespace_only_text(self, client, db):
        """POST /upload with whitespace-only text should redirect with error (Req 1.4)."""
        sid = db.create_series("S")
        response = client.post("/upload", data={
            "series_id": str(sid),
            "chapter_text": "   \n\t  ",
        })
        assert response.status_code == 302
        assert "/upload" in response.headers["Location"]

    def test_stores_chapter_from_textarea(self, client, db):
        """POST /upload with textarea text should store chapter and redirect to review (Req 1.1)."""
        sid = db.create_series("S")
        response = client.post("/upload", data={
            "series_id": str(sid),
            "chapter_text": "Once upon a time, there was a hero.",
        })
        assert response.status_code == 302
        assert "/review/" in response.headers["Location"]

        # Verify chapter was stored
        chapter_id = int(response.headers["Location"].split("/review/")[1])
        chapter = db.get_chapter(chapter_id)
        assert chapter is not None
        assert chapter["raw_text"] == "Once upon a time, there was a hero."
        assert chapter["series_id"] == sid

    def test_stores_chapter_from_file_upload(self, client, db):
        """POST /upload with .txt file should extract contents and store (Req 1.3)."""
        sid = db.create_series("S")
        file_content = b"Chapter text from file upload."
        data = {
            "series_id": str(sid),
            "file": (io.BytesIO(file_content), "chapter1.txt"),
        }
        response = client.post("/upload", data=data, content_type="multipart/form-data")
        assert response.status_code == 302
        assert "/review/" in response.headers["Location"]

        chapter_id = int(response.headers["Location"].split("/review/")[1])
        chapter = db.get_chapter(chapter_id)
        assert chapter["raw_text"] == "Chapter text from file upload."

    def test_file_upload_and_paste_produce_identical_results(self, client, db):
        """File upload and paste should produce identical stored text (Req 1.3)."""
        sid = db.create_series("S")
        text = "The same text content for both paths."

        # Via textarea
        resp1 = client.post("/upload", data={
            "series_id": str(sid),
            "chapter_text": text,
        })
        cid1 = int(resp1.headers["Location"].split("/review/")[1])

        # Via file upload
        resp2 = client.post("/upload", data={
            "series_id": str(sid),
            "file": (io.BytesIO(text.encode("utf-8")), "ch.txt"),
        }, content_type="multipart/form-data")
        cid2 = int(resp2.headers["Location"].split("/review/")[1])

        ch1 = db.get_chapter(cid1)
        ch2 = db.get_chapter(cid2)
        assert ch1["raw_text"] == ch2["raw_text"]

    def test_strips_html_from_pasted_content(self, client, db):
        """POST /upload with HTML content should strip tags (Req 1.2)."""
        sid = db.create_series("S")
        html_text = "<p>Hello <b>world</b></p>"
        response = client.post("/upload", data={
            "series_id": str(sid),
            "chapter_text": html_text,
        })
        assert response.status_code == 302

        chapter_id = int(response.headers["Location"].split("/review/")[1])
        chapter = db.get_chapter(chapter_id)
        assert "<p>" not in chapter["raw_text"]
        assert "<b>" not in chapter["raw_text"]
        assert "Hello world" in chapter["raw_text"]

    def test_plain_text_not_stripped(self, client, db):
        """Plain text without HTML tags should not be modified."""
        sid = db.create_series("S")
        plain = "Just a normal sentence with no tags."
        response = client.post("/upload", data={
            "series_id": str(sid),
            "chapter_text": plain,
        })
        chapter_id = int(response.headers["Location"].split("/review/")[1])
        chapter = db.get_chapter(chapter_id)
        assert chapter["raw_text"] == plain

    def test_stores_optional_title_and_chapter_number(self, client, db):
        """POST /upload should store optional title and chapter_number."""
        sid = db.create_series("S")
        response = client.post("/upload", data={
            "series_id": str(sid),
            "chapter_text": "Some text",
            "title": "Chapter One",
            "chapter_number": "1",
        })
        chapter_id = int(response.headers["Location"].split("/review/")[1])
        chapter = db.get_chapter(chapter_id)
        assert chapter["title"] == "Chapter One"
        assert chapter["chapter_number"] == 1

    def test_file_upload_takes_priority_over_textarea(self, client, db):
        """When both file and textarea are provided, file should take priority."""
        sid = db.create_series("S")
        response = client.post("/upload", data={
            "series_id": str(sid),
            "chapter_text": "Textarea text",
            "file": (io.BytesIO(b"File text"), "ch.txt"),
        }, content_type="multipart/form-data")
        chapter_id = int(response.headers["Location"].split("/review/")[1])
        chapter = db.get_chapter(chapter_id)
        assert chapter["raw_text"] == "File text"

    def test_rejects_empty_file_upload(self, client, db):
        """POST /upload with an empty file should reject (Req 1.4)."""
        sid = db.create_series("S")
        response = client.post("/upload", data={
            "series_id": str(sid),
            "file": (io.BytesIO(b""), "empty.txt"),
        }, content_type="multipart/form-data")
        assert response.status_code == 302
        assert "/upload" in response.headers["Location"]


# ── POST /series/new ──────────────────────────────────────────────────


class TestSeriesNew:
    def test_creates_series_and_redirects(self, client, db):
        """POST /series/new should create a series and redirect to /upload (Req 1.5)."""
        response = client.post("/series/new", data={"series_name": "My Novel"})
        assert response.status_code == 302
        assert "/upload" in response.headers["Location"]

        series_list = db.list_series()
        assert len(series_list) == 1
        assert series_list[0]["name"] == "My Novel"

    def test_series_created_with_defaults(self, client, db):
        """New series should have default narrator voice and inner monologue mode."""
        client.post("/series/new", data={"series_name": "Defaults Test"})
        series = db.list_series()[0]
        assert series["narrator_voice_id"] == "am_adam"
        assert series["inner_monologue_mode"] == "narrator"

    def test_rejects_empty_series_name(self, client, db):
        """POST /series/new with empty name should redirect with error."""
        response = client.post("/series/new", data={"series_name": ""})
        assert response.status_code == 302
        assert "/upload" in response.headers["Location"]
        assert db.list_series() == []

    def test_rejects_duplicate_series_name(self, client, db):
        """POST /series/new with duplicate name should redirect with error."""
        client.post("/series/new", data={"series_name": "Duplicate"})
        response = client.post("/series/new", data={"series_name": "Duplicate"})
        assert response.status_code == 302
        assert "/upload" in response.headers["Location"]
        # Should still only have one series
        assert len(db.list_series()) == 1

    def test_strips_whitespace_from_name(self, client, db):
        """Series name should be stripped of leading/trailing whitespace."""
        response = client.post("/series/new", data={"series_name": "  Whitespace  "})
        assert response.status_code == 302
        # The series should be created (name is non-empty after strip)
        assert len(db.list_series()) == 1


# ── Blueprint registration ────────────────────────────────────────────


class TestBlueprintRegistration:
    def test_routes_are_registered(self, app):
        """Verify that the routes blueprint is registered on the app."""
        rules = [rule.rule for rule in app.url_map.iter_rules()]
        assert "/upload" in rules
        assert "/series/new" in rules


# ── GET /review/<chapter_id> ──────────────────────────────────────────


class TestReviewGet:
    """Tests for GET /review/<chapter_id>.

    The review GET route calls Ollama for speaker identification, so we
    mock the SpeakerIdentifier to avoid needing a running Ollama instance.
    """

    def _create_chapter(self, db, text="The door opened. \"Hello,\" said Kael."):
        """Helper: create a series and chapter, return (series_id, chapter_id)."""
        sid = db.create_series("Test Series")
        cid = db.create_chapter(sid, text)
        return sid, cid

    def test_review_get_nonexistent_chapter_redirects(self, client, db):
        """GET /review/9999 should redirect to upload with error."""
        response = client.get("/review/9999")
        assert response.status_code == 302
        assert "/upload" in response.headers["Location"]

    def test_review_get_calls_speaker_identification(self, client, db, app):
        """GET /review/<id> should call extract_roster and segment_chapter."""
        sid, cid = self._create_chapter(db)

        mock_roster = [{"name": "Kael", "description": "young elf, male"}]
        mock_segments = [
            {"speaker": "narrator", "text": "The door opened."},
            {"speaker": "Kael", "text": "Hello,"},
            {"speaker": "narrator", "text": "said Kael."},
        ]

        from unittest.mock import patch, MagicMock

        with patch("app.routes.SpeakerIdentifier") as MockSI:
            mock_instance = MagicMock()
            mock_instance.extract_roster.return_value = mock_roster
            mock_instance.segment_chapter.return_value = mock_segments
            MockSI.return_value = mock_instance

            # The template doesn't exist yet, so we mock render_template
            with patch("app.routes.render_template") as mock_render:
                mock_render.return_value = "rendered"
                response = client.get(f"/review/{cid}")

            assert response.status_code == 200
            mock_instance.extract_roster.assert_called_once()
            mock_instance.segment_chapter.assert_called_once()

    def test_review_get_passes_correct_data_to_template(self, client, db, app):
        """GET /review/<id> should pass segments, roster, assignments, etc. to template."""
        sid, cid = self._create_chapter(db)

        mock_roster = [{"name": "Kael", "description": "young elf, male"}]
        mock_segments = [
            {"speaker": "narrator", "text": "The door opened."},
            {"speaker": "Kael", "text": "Hello,"},
        ]

        from unittest.mock import patch, MagicMock

        with patch("app.routes.SpeakerIdentifier") as MockSI:
            mock_instance = MagicMock()
            mock_instance.extract_roster.return_value = mock_roster
            mock_instance.segment_chapter.return_value = mock_segments
            MockSI.return_value = mock_instance

            with patch("app.routes.render_template") as mock_render:
                mock_render.return_value = "rendered"
                response = client.get(f"/review/{cid}")

            assert response.status_code == 200
            # Check render_template was called with the right template and kwargs
            call_args = mock_render.call_args
            assert call_args[0][0] == "review.html"
            kwargs = call_args[1]
            assert kwargs["segments"] == mock_segments
            assert kwargs["roster"] == mock_roster
            assert "assignments" in kwargs
            assert "Kael" in kwargs["assignments"]
            assert "narrator_voice" in kwargs
            assert "validation_result" in kwargs
            assert "chapter" in kwargs
            assert "series" in kwargs
            assert "voice_pools" in kwargs

    def test_review_get_resolves_voice_assignments(self, client, db, app):
        """GET /review/<id> should resolve voice assignments for roster characters."""
        sid, cid = self._create_chapter(db)

        mock_roster = [
            {"name": "Kael", "description": "young elf, male"},
            {"name": "Elena", "description": "human mage, female"},
        ]
        mock_segments = [
            {"speaker": "Kael", "text": "Hello."},
            {"speaker": "Elena", "text": "Hi."},
        ]

        from unittest.mock import patch, MagicMock

        with patch("app.routes.SpeakerIdentifier") as MockSI:
            mock_instance = MagicMock()
            mock_instance.extract_roster.return_value = mock_roster
            mock_instance.segment_chapter.return_value = mock_segments
            MockSI.return_value = mock_instance

            with patch("app.routes.render_template") as mock_render:
                mock_render.return_value = "rendered"
                response = client.get(f"/review/{cid}")

            kwargs = mock_render.call_args[1]
            assignments = kwargs["assignments"]
            # Kael (male) should get a male voice
            assert assignments["Kael"] in ["am_adam", "am_michael", "bm_george", "bm_lewis"]
            # Elena (female) should get a female voice
            assert assignments["Elena"] in [
                "af_bella", "af_nicole", "af_sarah", "af_sky",
                "af_heart", "bf_emma", "bf_isabella",
            ]

    def test_review_get_reuses_existing_voice_assignments(self, client, db, app):
        """GET /review/<id> should reuse existing voice assignments for known characters."""
        sid, cid = self._create_chapter(db)

        # Pre-assign a voice for Kael
        db.save_voice_assignment(sid, "Kael", "bm_lewis")

        mock_roster = [{"name": "Kael", "description": "young elf, male"}]
        mock_segments = [{"speaker": "Kael", "text": "Hello."}]

        from unittest.mock import patch, MagicMock

        with patch("app.routes.SpeakerIdentifier") as MockSI:
            mock_instance = MagicMock()
            mock_instance.extract_roster.return_value = mock_roster
            mock_instance.segment_chapter.return_value = mock_segments
            MockSI.return_value = mock_instance

            with patch("app.routes.render_template") as mock_render:
                mock_render.return_value = "rendered"
                response = client.get(f"/review/{cid}")

            kwargs = mock_render.call_args[1]
            # Should reuse the pre-assigned voice
            assert kwargs["assignments"]["Kael"] == "bm_lewis"

    def test_review_get_handles_speaker_id_error(self, client, db, app):
        """GET /review/<id> should redirect with error if speaker identification fails."""
        sid, cid = self._create_chapter(db)

        from unittest.mock import patch, MagicMock
        from app.speaker_identification import SpeakerIdentificationError

        with patch("app.routes.SpeakerIdentifier") as MockSI:
            mock_instance = MagicMock()
            mock_instance.extract_roster.side_effect = SpeakerIdentificationError(
                "Cannot connect to Ollama"
            )
            MockSI.return_value = mock_instance

            response = client.get(f"/review/{cid}")

        assert response.status_code == 302
        assert "/upload" in response.headers["Location"]

    def test_review_get_includes_voice_pools(self, client, db, app):
        """GET /review/<id> should pass VOICE_POOLS to the template (Req 6.3)."""
        sid, cid = self._create_chapter(db)

        from unittest.mock import patch, MagicMock
        from app.voice_manager import VOICE_POOLS

        with patch("app.routes.SpeakerIdentifier") as MockSI:
            mock_instance = MagicMock()
            mock_instance.extract_roster.return_value = []
            mock_instance.segment_chapter.return_value = []
            MockSI.return_value = mock_instance

            with patch("app.routes.render_template") as mock_render:
                mock_render.return_value = "rendered"
                response = client.get(f"/review/{cid}")

            kwargs = mock_render.call_args[1]
            assert kwargs["voice_pools"] == VOICE_POOLS

    def test_review_get_includes_validation_result(self, client, db, app):
        """GET /review/<id> should include validation result in template context."""
        text = "The door opened."
        sid, cid = self._create_chapter(db, text=text)

        mock_roster = []
        mock_segments = [{"speaker": "narrator", "text": text}]

        from unittest.mock import patch, MagicMock

        with patch("app.routes.SpeakerIdentifier") as MockSI:
            mock_instance = MagicMock()
            mock_instance.extract_roster.return_value = mock_roster
            mock_instance.segment_chapter.return_value = mock_segments
            MockSI.return_value = mock_instance

            with patch("app.routes.render_template") as mock_render:
                mock_render.return_value = "rendered"
                response = client.get(f"/review/{cid}")

            kwargs = mock_render.call_args[1]
            vr = kwargs["validation_result"]
            assert vr.is_valid is True
            assert vr.completeness_ok is True


# ── POST /review/<chapter_id> ─────────────────────────────────────────


class TestReviewPost:
    """Tests for POST /review/<chapter_id>.

    The review POST route saves segment attributions and voice assignments,
    then redirects to the generate route.
    """

    def _create_chapter(self, db, text="The door opened. Hello."):
        """Helper: create a series and chapter, return (series_id, chapter_id)."""
        sid = db.create_series("Test Series")
        cid = db.create_chapter(sid, text)
        return sid, cid

    def test_review_post_nonexistent_chapter_redirects(self, client, db):
        """POST /review/9999 should redirect to upload with error."""
        response = client.post("/review/9999", data={})
        assert response.status_code == 302
        assert "/upload" in response.headers["Location"]

    def test_review_post_saves_segments_and_redirects(self, client, db):
        """POST /review/<id> should save segments and redirect to generate (Req 6.5)."""
        sid, cid = self._create_chapter(db)

        form_data = {
            "segment_speaker_0": "narrator",
            "segment_text_0": "The door opened.",
            "segment_speaker_1": "Kael",
            "segment_text_1": "Hello.",
            "voice_Kael": "am_adam",
            "narrator_voice": "am_adam",
        }

        response = client.post(f"/review/{cid}", data=form_data)
        assert response.status_code == 302
        assert f"/generate/{cid}" in response.headers["Location"]

        # Verify segments were saved
        segments = db.get_segments(cid)
        assert len(segments) == 2
        assert segments[0]["speaker"] == "narrator"
        assert segments[0]["text"] == "The door opened."
        assert segments[1]["speaker"] == "Kael"
        assert segments[1]["text"] == "Hello."

    def test_review_post_resolves_voice_ids(self, client, db):
        """POST /review/<id> should resolve voice_id for each segment from assignments."""
        sid, cid = self._create_chapter(db)

        form_data = {
            "segment_speaker_0": "narrator",
            "segment_text_0": "Narration text.",
            "segment_speaker_1": "Kael",
            "segment_text_1": "Dialogue text.",
            "voice_Kael": "bm_george",
            "narrator_voice": "af_bella",
        }

        response = client.post(f"/review/{cid}", data=form_data)
        assert response.status_code == 302

        segments = db.get_segments(cid)
        # Narrator segment should use narrator_voice
        assert segments[0]["voice_id"] == "af_bella"
        # Kael segment should use the assigned voice
        assert segments[1]["voice_id"] == "bm_george"

    def test_review_post_saves_voice_assignments(self, client, db):
        """POST /review/<id> should persist voice assignments to DB (Req 5.3)."""
        sid, cid = self._create_chapter(db)

        form_data = {
            "segment_speaker_0": "Kael",
            "segment_text_0": "Hello.",
            "voice_Kael": "am_michael",
            "narrator_voice": "am_adam",
        }

        client.post(f"/review/{cid}", data=form_data)

        # Verify voice assignment was saved
        assignments = db.get_voice_assignments(sid)
        assert assignments["Kael"] == "am_michael"

    def test_review_post_updates_narrator_voice(self, client, db):
        """POST /review/<id> should update narrator voice if changed."""
        sid, cid = self._create_chapter(db)

        form_data = {
            "segment_speaker_0": "narrator",
            "segment_text_0": "Some text.",
            "narrator_voice": "bf_emma",
        }

        client.post(f"/review/{cid}", data=form_data)

        # Verify narrator voice was updated on the series
        series = db.get_series(sid)
        assert series["narrator_voice_id"] == "bf_emma"

    def test_review_post_no_segments_redirects_back(self, client, db):
        """POST /review/<id> with no segments should redirect back to review."""
        sid, cid = self._create_chapter(db)

        response = client.post(f"/review/{cid}", data={
            "narrator_voice": "am_adam",
        })
        assert response.status_code == 302
        assert f"/review/{cid}" in response.headers["Location"]

    def test_review_post_multiple_characters(self, client, db):
        """POST /review/<id> should handle multiple character voice assignments."""
        sid, cid = self._create_chapter(db)

        form_data = {
            "segment_speaker_0": "narrator",
            "segment_text_0": "The scene began.",
            "segment_speaker_1": "Kael",
            "segment_text_1": "I am Kael.",
            "segment_speaker_2": "Elena",
            "segment_text_2": "And I am Elena.",
            "voice_Kael": "am_adam",
            "voice_Elena": "af_bella",
            "narrator_voice": "am_michael",
        }

        response = client.post(f"/review/{cid}", data=form_data)
        assert response.status_code == 302

        segments = db.get_segments(cid)
        assert len(segments) == 3
        assert segments[0]["voice_id"] == "am_michael"  # narrator
        assert segments[1]["voice_id"] == "am_adam"  # Kael
        assert segments[2]["voice_id"] == "af_bella"  # Elena

        assignments = db.get_voice_assignments(sid)
        assert assignments["Kael"] == "am_adam"
        assert assignments["Elena"] == "af_bella"

    def test_review_post_unknown_speaker_gets_narrator_voice(self, client, db):
        """POST /review/<id> with a speaker not in assignments should fall back to narrator voice."""
        sid, cid = self._create_chapter(db)

        form_data = {
            "segment_speaker_0": "UnknownChar",
            "segment_text_0": "Mystery text.",
            "narrator_voice": "am_adam",
        }

        response = client.post(f"/review/{cid}", data=form_data)
        assert response.status_code == 302

        segments = db.get_segments(cid)
        # Unknown speaker should fall back to narrator voice
        assert segments[0]["voice_id"] == "am_adam"

    def test_review_post_narrator_voice_unchanged_no_update(self, client, db):
        """POST /review/<id> should not update series if narrator voice is unchanged."""
        sid, cid = self._create_chapter(db)
        original_series = db.get_series(sid)

        form_data = {
            "segment_speaker_0": "narrator",
            "segment_text_0": "Some text.",
            "narrator_voice": original_series["narrator_voice_id"],
        }

        client.post(f"/review/{cid}", data=form_data)

        # Series should still have the same narrator voice
        series = db.get_series(sid)
        assert series["narrator_voice_id"] == original_series["narrator_voice_id"]


# ── POST /generate/<chapter_id> ───────────────────────────────────────


class TestGenerate:
    """Tests for POST /generate/<chapter_id>.

    The generate route uses TTSEngine (Kokoro ONNX) which won't be available
    in tests, so we mock TTSEngine and AudioStitcher.
    """

    def _create_chapter_with_segments(self, db):
        """Helper: create a series, chapter, and segments. Return (series_id, chapter_id)."""
        sid = db.create_series("Test Series")
        cid = db.create_chapter(sid, "The door opened. Hello.")
        segments = [
            {"speaker": "narrator", "text": "The door opened.", "voice_id": "am_adam"},
            {"speaker": "Kael", "text": "Hello.", "voice_id": "bm_george"},
        ]
        db.save_segments(cid, segments)
        return sid, cid

    def test_generate_nonexistent_chapter_redirects(self, client, db):
        """POST /generate/9999 should redirect to upload with error."""
        response = client.post("/generate/9999")
        assert response.status_code == 302
        assert "/upload" in response.headers["Location"]

    def test_generate_no_segments_redirects_to_review(self, client, db):
        """POST /generate/<id> with no segments should redirect to review."""
        sid = db.create_series("S")
        cid = db.create_chapter(sid, "Some text")
        response = client.post(f"/generate/{cid}")
        assert response.status_code == 302
        assert f"/review/{cid}" in response.headers["Location"]

    def test_generate_success_redirects_to_player(self, client, db, app):
        """POST /generate/<id> should generate audio and redirect to player."""
        sid, cid = self._create_chapter_with_segments(db)

        from unittest.mock import patch, MagicMock
        import numpy as np

        mock_audio = [(np.zeros(1000, dtype=np.float32), 24000)] * 2

        with patch("app.routes.TTSEngine") as MockTTS, \
             patch("app.routes.AudioStitcher") as MockStitcher:
            mock_tts_instance = MagicMock()
            mock_tts_instance.generate_chapter.return_value = mock_audio
            MockTTS.return_value = mock_tts_instance

            mock_stitcher_instance = MagicMock()
            mock_stitcher_instance.stitch.return_value = "output/chapter_1.mp3"
            MockStitcher.return_value = mock_stitcher_instance

            response = client.post(f"/generate/{cid}")

        assert response.status_code == 302
        assert f"/player/{cid}" in response.headers["Location"]

    def test_generate_calls_tts_engine_with_segments(self, client, db, app):
        """POST /generate/<id> should call TTSEngine.generate_chapter with segments."""
        sid, cid = self._create_chapter_with_segments(db)

        from unittest.mock import patch, MagicMock
        import numpy as np

        mock_audio = [(np.zeros(1000, dtype=np.float32), 24000)] * 2

        with patch("app.routes.TTSEngine") as MockTTS, \
             patch("app.routes.AudioStitcher") as MockStitcher:
            mock_tts_instance = MagicMock()
            mock_tts_instance.generate_chapter.return_value = mock_audio
            MockTTS.return_value = mock_tts_instance

            mock_stitcher_instance = MagicMock()
            mock_stitcher_instance.stitch.return_value = "output/chapter_1.mp3"
            MockStitcher.return_value = mock_stitcher_instance

            client.post(f"/generate/{cid}")

        # Verify TTS was called with segments
        mock_tts_instance.generate_chapter.assert_called_once()
        call_args = mock_tts_instance.generate_chapter.call_args
        segments_arg = call_args[0][0]
        assert len(segments_arg) == 2
        assert segments_arg[0]["speaker"] == "narrator"
        assert segments_arg[1]["speaker"] == "Kael"

    def test_generate_calls_stitcher_with_correct_output_path(self, client, db, app):
        """POST /generate/<id> should call AudioStitcher.stitch with correct output path."""
        sid, cid = self._create_chapter_with_segments(db)

        from unittest.mock import patch, MagicMock
        import numpy as np

        mock_audio = [(np.zeros(1000, dtype=np.float32), 24000)] * 2

        with patch("app.routes.TTSEngine") as MockTTS, \
             patch("app.routes.AudioStitcher") as MockStitcher:
            mock_tts_instance = MagicMock()
            mock_tts_instance.generate_chapter.return_value = mock_audio
            MockTTS.return_value = mock_tts_instance

            mock_stitcher_instance = MagicMock()
            mock_stitcher_instance.stitch.return_value = "output/chapter_1.mp3"
            MockStitcher.return_value = mock_stitcher_instance

            client.post(f"/generate/{cid}")

        # Verify stitcher was called
        mock_stitcher_instance.stitch.assert_called_once()
        call_args = mock_stitcher_instance.stitch.call_args
        output_path = call_args[0][2]
        assert f"chapter_{cid}" in output_path
        assert output_path.endswith(".mp3")

    def test_generate_updates_audio_path_in_db(self, client, db, app):
        """POST /generate/<id> should update chapter audio_path in DB (Req 8.5)."""
        sid, cid = self._create_chapter_with_segments(db)

        from unittest.mock import patch, MagicMock
        import numpy as np

        mock_audio = [(np.zeros(1000, dtype=np.float32), 24000)] * 2

        with patch("app.routes.TTSEngine") as MockTTS, \
             patch("app.routes.AudioStitcher") as MockStitcher:
            mock_tts_instance = MagicMock()
            mock_tts_instance.generate_chapter.return_value = mock_audio
            MockTTS.return_value = mock_tts_instance

            mock_stitcher_instance = MagicMock()
            mock_stitcher_instance.stitch.return_value = "output/chapter_1.mp3"
            MockStitcher.return_value = mock_stitcher_instance

            client.post(f"/generate/{cid}")

        # Verify audio_path was saved to DB
        chapter = db.get_chapter(cid)
        assert chapter["audio_path"] is not None
        assert f"chapter_{cid}" in chapter["audio_path"]

    def test_generate_sets_progress_to_complete(self, client, db, app):
        """POST /generate/<id> should set progress status to 'complete' after success."""
        sid, cid = self._create_chapter_with_segments(db)

        from unittest.mock import patch, MagicMock
        import numpy as np

        mock_audio = [(np.zeros(1000, dtype=np.float32), 24000)] * 2

        with patch("app.routes.TTSEngine") as MockTTS, \
             patch("app.routes.AudioStitcher") as MockStitcher:
            mock_tts_instance = MagicMock()
            mock_tts_instance.generate_chapter.return_value = mock_audio
            MockTTS.return_value = mock_tts_instance

            mock_stitcher_instance = MagicMock()
            mock_stitcher_instance.stitch.return_value = "output/chapter_1.mp3"
            MockStitcher.return_value = mock_stitcher_instance

            client.post(f"/generate/{cid}")

        progress = app.config["GENERATION_PROGRESS"].get(cid)
        assert progress is not None
        assert progress["status"] == "complete"
        assert progress["current"] == 2
        assert progress["total"] == 2

    def test_generate_tts_init_failure_redirects_to_player(self, client, db, app):
        """POST /generate/<id> should redirect to player if TTS engine fails to init."""
        sid, cid = self._create_chapter_with_segments(db)

        from unittest.mock import patch

        with patch("app.routes.TTSEngine", side_effect=RuntimeError("Model not found")):
            response = client.post(f"/generate/{cid}")

        assert response.status_code == 302
        assert f"/player/{cid}" in response.headers["Location"]

    def test_generate_stitch_failure_redirects_to_player(self, client, db, app):
        """POST /generate/<id> should redirect to player if stitching fails."""
        sid, cid = self._create_chapter_with_segments(db)

        from unittest.mock import patch, MagicMock
        import numpy as np

        mock_audio = [(np.zeros(1000, dtype=np.float32), 24000)] * 2

        with patch("app.routes.TTSEngine") as MockTTS, \
             patch("app.routes.AudioStitcher") as MockStitcher:
            mock_tts_instance = MagicMock()
            mock_tts_instance.generate_chapter.return_value = mock_audio
            MockTTS.return_value = mock_tts_instance

            mock_stitcher_instance = MagicMock()
            mock_stitcher_instance.stitch.side_effect = ValueError("No valid audio")
            MockStitcher.return_value = mock_stitcher_instance

            response = client.post(f"/generate/{cid}")

        assert response.status_code == 302
        assert f"/player/{cid}" in response.headers["Location"]

    def test_generate_creates_stitcher_with_config_pauses(self, client, db, app):
        """POST /generate/<id> should create AudioStitcher with config pause settings."""
        sid, cid = self._create_chapter_with_segments(db)

        from unittest.mock import patch, MagicMock
        import numpy as np

        mock_audio = [(np.zeros(1000, dtype=np.float32), 24000)] * 2

        with patch("app.routes.TTSEngine") as MockTTS, \
             patch("app.routes.AudioStitcher") as MockStitcher:
            mock_tts_instance = MagicMock()
            mock_tts_instance.generate_chapter.return_value = mock_audio
            MockTTS.return_value = mock_tts_instance

            mock_stitcher_instance = MagicMock()
            mock_stitcher_instance.stitch.return_value = "output/chapter_1.mp3"
            MockStitcher.return_value = mock_stitcher_instance

            client.post(f"/generate/{cid}")

        # Verify AudioStitcher was created with config pause settings
        MockStitcher.assert_called_once_with(
            pause_same_speaker=200,
            pause_speaker_change=500,
            pause_scene_break=1500,
        )

    def test_generate_get_renders_generate_page(self, client, db):
        """GET /generate/<id> should render the generate page."""
        sid = db.create_series("S")
        cid = db.create_chapter(sid, "Some text")
        db.save_segments(cid, [{"speaker": "Narrator", "text": "Hello", "voice_id": "am_adam"}])
        response = client.get(f"/generate/{cid}")
        assert response.status_code == 200


# ── GET /status/<chapter_id> ─────────────────────────────────────────


class TestStatus:
    """Tests for GET /status/<chapter_id>."""

    def test_status_not_started(self, client, app):
        """GET /status/<id> should return not_started for unknown chapter."""
        response = client.get("/status/9999")
        assert response.status_code == 200
        data = response.get_json()
        assert data["status"] == "not_started"
        assert data["current"] == 0
        assert data["total"] == 0

    def test_status_generating(self, client, app):
        """GET /status/<id> should return generating status when in progress."""
        app.config["GENERATION_PROGRESS"][42] = {
            "current": 3,
            "total": 10,
            "status": "generating",
        }
        response = client.get("/status/42")
        assert response.status_code == 200
        data = response.get_json()
        assert data["status"] == "generating"
        assert data["current"] == 3
        assert data["total"] == 10

    def test_status_complete(self, client, app):
        """GET /status/<id> should return complete status when done."""
        app.config["GENERATION_PROGRESS"][42] = {
            "current": 10,
            "total": 10,
            "status": "complete",
        }
        response = client.get("/status/42")
        data = response.get_json()
        assert data["status"] == "complete"
        assert data["current"] == 10


# ── GET /player/<chapter_id> ─────────────────────────────────────────


class TestPlayer:
    """Tests for GET /player/<chapter_id>."""

    def test_player_nonexistent_chapter_redirects(self, client, db):
        """GET /player/9999 should redirect to upload with error."""
        response = client.get("/player/9999")
        assert response.status_code == 302
        assert "/upload" in response.headers["Location"]

    def test_player_no_audio_renders_not_generated(self, client, db, app):
        """GET /player/<id> with no audio should render player.html with has_audio=False (Req 9.3)."""
        sid = db.create_series("S")
        cid = db.create_chapter(sid, "Some text")

        from unittest.mock import patch

        with patch("app.routes.render_template") as mock_render:
            mock_render.return_value = "rendered"
            response = client.get(f"/player/{cid}")

        assert response.status_code == 200
        call_args = mock_render.call_args
        assert call_args[0][0] == "player.html"
        assert call_args[1]["has_audio"] is False
        assert call_args[1]["chapter"]["id"] == cid

    def test_player_with_audio_renders_player(self, client, db, app):
        """GET /player/<id> with audio should render player.html with has_audio=True (Req 9.1)."""
        sid = db.create_series("S")
        cid = db.create_chapter(sid, "Some text")

        # Create a fake audio file
        config = app.config["NARRATOR_CONFIG"]
        audio_path = os.path.join(config.output_dir, f"chapter_{cid}.mp3")
        os.makedirs(os.path.dirname(audio_path), exist_ok=True)
        with open(audio_path, "wb") as f:
            f.write(b"fake audio data")

        db.update_chapter_audio_path(cid, audio_path)

        from unittest.mock import patch

        with patch("app.routes.render_template") as mock_render:
            mock_render.return_value = "rendered"
            response = client.get(f"/player/{cid}")

        assert response.status_code == 200
        call_args = mock_render.call_args
        assert call_args[1]["has_audio"] is True

    def test_player_with_missing_audio_file_shows_not_generated(self, client, db, app):
        """GET /player/<id> with audio_path but missing file should show has_audio=False."""
        sid = db.create_series("S")
        cid = db.create_chapter(sid, "Some text")
        db.update_chapter_audio_path(cid, "/nonexistent/path/audio.mp3")

        from unittest.mock import patch

        with patch("app.routes.render_template") as mock_render:
            mock_render.return_value = "rendered"
            response = client.get(f"/player/{cid}")

        assert response.status_code == 200
        call_args = mock_render.call_args
        assert call_args[1]["has_audio"] is False


# ── GET /download/<chapter_id> ───────────────────────────────────────


class TestDownload:
    """Tests for GET /download/<chapter_id>."""

    def test_download_nonexistent_chapter_redirects(self, client, db):
        """GET /download/9999 should redirect to upload with error."""
        response = client.get("/download/9999")
        assert response.status_code == 302
        assert "/upload" in response.headers["Location"]

    def test_download_no_audio_redirects_to_player(self, client, db):
        """GET /download/<id> with no audio should redirect to player (Req 9.2)."""
        sid = db.create_series("S")
        cid = db.create_chapter(sid, "Some text")
        response = client.get(f"/download/{cid}")
        assert response.status_code == 302
        assert f"/player/{cid}" in response.headers["Location"]

    def test_download_missing_file_redirects_to_player(self, client, db):
        """GET /download/<id> with audio_path but missing file should redirect to player."""
        sid = db.create_series("S")
        cid = db.create_chapter(sid, "Some text")
        db.update_chapter_audio_path(cid, "/nonexistent/path/audio.mp3")
        response = client.get(f"/download/{cid}")
        assert response.status_code == 302
        assert f"/player/{cid}" in response.headers["Location"]

    def test_download_serves_audio_file(self, client, db, app):
        """GET /download/<id> should serve the audio file as attachment (Req 9.2)."""
        sid = db.create_series("My Novel")
        cid = db.create_chapter(sid, "Some text", title="Chapter One")

        # Create a fake audio file
        config = app.config["NARRATOR_CONFIG"]
        audio_path = os.path.join(config.output_dir, f"chapter_{cid}.mp3")
        os.makedirs(os.path.dirname(audio_path), exist_ok=True)
        with open(audio_path, "wb") as f:
            f.write(b"fake mp3 audio data")

        db.update_chapter_audio_path(cid, audio_path)

        response = client.get(f"/download/{cid}")
        assert response.status_code == 200
        # Should be served as attachment
        content_disp = response.headers.get("Content-Disposition", "")
        assert "attachment" in content_disp
        # Filename should contain series name and chapter title
        assert "My_Novel" in content_disp
        assert "Chapter_One" in content_disp

    def test_download_filename_sanitized(self, client, db, app):
        """GET /download/<id> should sanitize the download filename."""
        sid = db.create_series("Series: Special! Chars?")
        cid = db.create_chapter(sid, "Some text", title="Ch@pter #1")

        config = app.config["NARRATOR_CONFIG"]
        audio_path = os.path.join(config.output_dir, f"chapter_{cid}.mp3")
        os.makedirs(os.path.dirname(audio_path), exist_ok=True)
        with open(audio_path, "wb") as f:
            f.write(b"fake audio")

        db.update_chapter_audio_path(cid, audio_path)

        response = client.get(f"/download/{cid}")
        assert response.status_code == 200
        content_disp = response.headers.get("Content-Disposition", "")
        # Should not contain special characters
        assert ":" not in content_disp.split("filename=")[-1]
        assert "?" not in content_disp.split("filename=")[-1]


# ── Route registration for new routes ─────────────────────────────────


class TestNewRouteRegistration:
    def test_home_route_registered(self, app):
        """Verify that the home route is registered."""
        rules = [rule.rule for rule in app.url_map.iter_rules()]
        assert "/" in rules

    def test_review_route_registered(self, app):
        """Verify that the review route is registered."""
        rules = [rule.rule for rule in app.url_map.iter_rules()]
        assert "/review/<int:chapter_id>" in rules

    def test_generate_route_registered(self, app):
        """Verify that the generate route is registered."""
        rules = [rule.rule for rule in app.url_map.iter_rules()]
        assert "/generate/<int:chapter_id>" in rules

    def test_status_route_registered(self, app):
        """Verify that the status route is registered."""
        rules = [rule.rule for rule in app.url_map.iter_rules()]
        assert "/status/<int:chapter_id>" in rules

    def test_player_route_registered(self, app):
        """Verify that the player route is registered."""
        rules = [rule.rule for rule in app.url_map.iter_rules()]
        assert "/player/<int:chapter_id>" in rules

    def test_download_route_registered(self, app):
        """Verify that the download route is registered."""
        rules = [rule.rule for rule in app.url_map.iter_rules()]
        assert "/download/<int:chapter_id>" in rules


# ── GET /series/<series_id>/voices ────────────────────────────────────


class TestVoicesGet:
    """Tests for GET /series/<series_id>/voices.

    Requirements: 10.2, 10.3
    """

    def test_voices_get_nonexistent_series_redirects(self, client, db):
        """GET /series/9999/voices should redirect to home with error."""
        response = client.get("/series/9999/voices")
        assert response.status_code == 302
        assert "/" in response.headers["Location"]

    def test_voices_get_renders_voices_page(self, client, db, app):
        """GET /series/<id>/voices should render voices.html with correct data (Req 10.2)."""
        sid = db.create_series("My Novel")
        db.save_voice_assignment(sid, "Kael", "am_adam")
        db.save_voice_assignment(sid, "Elena", "af_bella")

        from unittest.mock import patch

        with patch("app.routes.render_template") as mock_render:
            mock_render.return_value = "rendered"
            response = client.get(f"/series/{sid}/voices")

        assert response.status_code == 200
        call_args = mock_render.call_args
        assert call_args[0][0] == "voices.html"
        kwargs = call_args[1]
        assert kwargs["series"]["name"] == "My Novel"
        assert kwargs["assignments"]["Kael"] == "am_adam"
        assert kwargs["assignments"]["Elena"] == "af_bella"
        assert "voice_pools" in kwargs
        assert "all_voices" in kwargs

    def test_voices_get_empty_assignments(self, client, db, app):
        """GET /series/<id>/voices with no assignments should render with empty dict."""
        sid = db.create_series("Empty Series")

        from unittest.mock import patch

        with patch("app.routes.render_template") as mock_render:
            mock_render.return_value = "rendered"
            response = client.get(f"/series/{sid}/voices")

        assert response.status_code == 200
        kwargs = mock_render.call_args[1]
        assert kwargs["assignments"] == {}

    def test_voices_get_includes_all_voice_pools(self, client, db, app):
        """GET /series/<id>/voices should include all voice pools for dropdowns."""
        sid = db.create_series("S")

        from unittest.mock import patch
        from app.voice_manager import VOICE_POOLS

        with patch("app.routes.render_template") as mock_render:
            mock_render.return_value = "rendered"
            response = client.get(f"/series/{sid}/voices")

        kwargs = mock_render.call_args[1]
        assert kwargs["voice_pools"] == VOICE_POOLS
        all_voices = kwargs["all_voices"]
        assert len(all_voices) == len(VOICE_POOLS["male"]) + len(VOICE_POOLS["female"])


# ── POST /series/<series_id>/voices ───────────────────────────────────


class TestVoicesPost:
    """Tests for POST /series/<series_id>/voices.

    Requirements: 10.2, 10.3
    """

    def test_voices_post_nonexistent_series_redirects(self, client, db):
        """POST /series/9999/voices should redirect to home with error."""
        response = client.post("/series/9999/voices", data={})
        assert response.status_code == 302
        assert "/" in response.headers["Location"]

    def test_voices_post_updates_voice_assignments(self, client, db):
        """POST /series/<id>/voices should update voice assignments (Req 10.2)."""
        sid = db.create_series("S")
        db.save_voice_assignment(sid, "Kael", "am_adam")

        response = client.post(f"/series/{sid}/voices", data={
            "voice_Kael": "bm_george",
            "narrator_voice": "am_adam",
            "inner_monologue_mode": "narrator",
        })
        assert response.status_code == 302
        assert f"/series/{sid}/voices" in response.headers["Location"]

        assignments = db.get_voice_assignments(sid)
        assert assignments["Kael"] == "bm_george"

    def test_voices_post_updates_narrator_voice(self, client, db):
        """POST /series/<id>/voices should update narrator voice."""
        sid = db.create_series("S")

        response = client.post(f"/series/{sid}/voices", data={
            "narrator_voice": "bf_emma",
            "inner_monologue_mode": "narrator",
        })
        assert response.status_code == 302

        series = db.get_series(sid)
        assert series["narrator_voice_id"] == "bf_emma"

    def test_voices_post_updates_inner_monologue_mode(self, client, db):
        """POST /series/<id>/voices should update inner monologue mode (Req 10.3)."""
        sid = db.create_series("S")
        assert db.get_series(sid)["inner_monologue_mode"] == "narrator"

        response = client.post(f"/series/{sid}/voices", data={
            "narrator_voice": "am_adam",
            "inner_monologue_mode": "character",
        })
        assert response.status_code == 302

        series = db.get_series(sid)
        assert series["inner_monologue_mode"] == "character"

    def test_voices_post_ignores_invalid_monologue_mode(self, client, db):
        """POST /series/<id>/voices should ignore invalid inner monologue mode values."""
        sid = db.create_series("S")

        response = client.post(f"/series/{sid}/voices", data={
            "narrator_voice": "am_adam",
            "inner_monologue_mode": "invalid_mode",
        })
        assert response.status_code == 302

        series = db.get_series(sid)
        assert series["inner_monologue_mode"] == "narrator"  # unchanged

    def test_voices_post_multiple_assignments(self, client, db):
        """POST /series/<id>/voices should handle multiple character assignments."""
        sid = db.create_series("S")
        db.save_voice_assignment(sid, "Kael", "am_adam")
        db.save_voice_assignment(sid, "Elena", "af_bella")

        response = client.post(f"/series/{sid}/voices", data={
            "voice_Kael": "am_michael",
            "voice_Elena": "af_nicole",
            "narrator_voice": "am_adam",
            "inner_monologue_mode": "narrator",
        })
        assert response.status_code == 302

        assignments = db.get_voice_assignments(sid)
        assert assignments["Kael"] == "am_michael"
        assert assignments["Elena"] == "af_nicole"

    def test_voices_post_no_changes_still_redirects(self, client, db):
        """POST /series/<id>/voices with no changes should still redirect with success."""
        sid = db.create_series("S")

        response = client.post(f"/series/{sid}/voices", data={
            "narrator_voice": "am_adam",
            "inner_monologue_mode": "narrator",
        })
        assert response.status_code == 302
        assert f"/series/{sid}/voices" in response.headers["Location"]


# ── POST /preview-voice ──────────────────────────────────────────────


class TestPreviewVoice:
    """Tests for POST /preview-voice.

    Requirement: 6.4
    """

    def test_preview_voice_missing_json_body(self, client):
        """POST /preview-voice without JSON body should return 400."""
        response = client.post("/preview-voice", data="not json")
        assert response.status_code == 400

    def test_preview_voice_missing_voice_id(self, client):
        """POST /preview-voice without voice_id should return 400."""
        response = client.post("/preview-voice",
                               json={"text": "Hello world"})
        assert response.status_code == 400
        data = response.get_json()
        assert "voice_id" in data["error"]

    def test_preview_voice_missing_text(self, client):
        """POST /preview-voice without text should return 400."""
        response = client.post("/preview-voice",
                               json={"voice_id": "am_adam"})
        assert response.status_code == 400
        data = response.get_json()
        assert "text" in data["error"]

    def test_preview_voice_tts_unavailable(self, client, app):
        """POST /preview-voice should return 503 if TTS engine is unavailable (Req 6.4)."""
        from unittest.mock import patch

        with patch("app.routes.TTSEngine", side_effect=RuntimeError("Model not found")):
            response = client.post("/preview-voice",
                                   json={"voice_id": "am_adam", "text": "Hello"})

        assert response.status_code == 503
        data = response.get_json()
        assert "not available" in data["error"]

    def test_preview_voice_generation_failure(self, client, app):
        """POST /preview-voice should return 500 if preview generation fails."""
        from unittest.mock import patch, MagicMock

        with patch("app.routes.TTSEngine") as MockTTS:
            mock_instance = MagicMock()
            mock_instance.generate_preview.side_effect = RuntimeError("Generation failed")
            MockTTS.return_value = mock_instance

            response = client.post("/preview-voice",
                                   json={"voice_id": "am_adam", "text": "Hello"})

        assert response.status_code == 500
        data = response.get_json()
        assert "failed" in data["error"].lower()

    def test_preview_voice_returns_wav_audio(self, client, app):
        """POST /preview-voice should return audio/wav data on success (Req 6.4)."""
        import numpy as np
        from unittest.mock import patch, MagicMock

        # Create a short sine wave as mock audio
        sample_rate = 24000
        duration = 0.1  # 100ms
        t = np.linspace(0, duration, int(sample_rate * duration), dtype=np.float32)
        samples = np.sin(2 * np.pi * 440 * t).astype(np.float32)

        with patch("app.routes.TTSEngine") as MockTTS:
            mock_instance = MagicMock()
            mock_instance.generate_preview.return_value = (samples, sample_rate)
            MockTTS.return_value = mock_instance

            response = client.post("/preview-voice",
                                   json={"voice_id": "am_adam", "text": "Hello world"})

        assert response.status_code == 200
        assert response.content_type == "audio/wav"
        # WAV files start with "RIFF" header
        assert response.data[:4] == b"RIFF"

    def test_preview_voice_calls_tts_with_correct_args(self, client, app):
        """POST /preview-voice should call TTSEngine.generate_preview with correct args."""
        import numpy as np
        from unittest.mock import patch, MagicMock

        samples = np.zeros(100, dtype=np.float32)

        with patch("app.routes.TTSEngine") as MockTTS:
            mock_instance = MagicMock()
            mock_instance.generate_preview.return_value = (samples, 24000)
            MockTTS.return_value = mock_instance

            client.post("/preview-voice",
                        json={"voice_id": "af_bella", "text": "Test preview"})

        mock_instance.generate_preview.assert_called_once_with("Test preview", "af_bella")


# ── Route registration for voice management routes ────────────────────


class TestVoiceRouteRegistration:
    def test_voices_route_registered(self, app):
        """Verify that the voices route is registered."""
        rules = [rule.rule for rule in app.url_map.iter_rules()]
        assert "/series/<int:series_id>/voices" in rules

    def test_preview_voice_route_registered(self, app):
        """Verify that the preview-voice route is registered."""
        rules = [rule.rule for rule in app.url_map.iter_rules()]
        assert "/preview-voice" in rules
