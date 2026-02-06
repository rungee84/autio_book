"""Tests for the SpeakerIdentifier class in app/speaker_identification.py."""

import json
from unittest.mock import MagicMock, patch

import pytest

from app.speaker_identification import (
    SpeakerIdentificationError,
    SpeakerIdentifier,
    _ROSTER_SCHEMA,
    _SEGMENTATION_SCHEMA,
)


@pytest.fixture
def identifier():
    """Create a SpeakerIdentifier with default test settings."""
    return SpeakerIdentifier(
        ollama_base_url="http://localhost:11434",
        model="qwen3:8b",
        temperature=0.0,
    )


# ── _split_at_scene_breaks ─────────────────────────────────────────────


class TestSplitAtSceneBreaks:
    def test_short_text_returns_single_chunk(self, identifier: SpeakerIdentifier):
        text = "A short paragraph."
        result = identifier._split_at_scene_breaks(text, max_chars=1000)
        assert result == ["A short paragraph."]

    def test_empty_text_returns_empty_list(self, identifier: SpeakerIdentifier):
        assert identifier._split_at_scene_breaks("", max_chars=100) == []

    def test_whitespace_only_returns_empty_list(self, identifier: SpeakerIdentifier):
        assert identifier._split_at_scene_breaks("   \n\n  ", max_chars=100) == []

    def test_splits_at_scene_break_markers(self, identifier: SpeakerIdentifier):
        text = "First section.\n***\nSecond section."
        result = identifier._split_at_scene_breaks(text, max_chars=20)
        assert len(result) == 2
        assert result[0] == "First section."
        assert result[1] == "Second section."

    def test_splits_at_triple_dashes(self, identifier: SpeakerIdentifier):
        text = "Part one.\n---\nPart two."
        result = identifier._split_at_scene_breaks(text, max_chars=15)
        assert len(result) == 2
        assert result[0] == "Part one."
        assert result[1] == "Part two."

    def test_splits_at_triple_equals(self, identifier: SpeakerIdentifier):
        text = "Part one.\n===\nPart two."
        result = identifier._split_at_scene_breaks(text, max_chars=15)
        assert len(result) == 2
        assert result[0] == "Part one."
        assert result[1] == "Part two."

    def test_splits_at_double_newlines(self, identifier: SpeakerIdentifier):
        text = "Paragraph one.\n\nParagraph two."
        result = identifier._split_at_scene_breaks(text, max_chars=20)
        assert len(result) == 2
        assert result[0] == "Paragraph one."
        assert result[1] == "Paragraph two."

    def test_splits_at_single_newlines_as_last_resort(self, identifier: SpeakerIdentifier):
        text = "Line one.\nLine two.\nLine three."
        result = identifier._split_at_scene_breaks(text, max_chars=15)
        assert len(result) >= 2
        # All original content should be preserved
        combined = " ".join(result)
        assert "Line one." in combined
        assert "Line two." in combined
        assert "Line three." in combined

    def test_no_chunk_exceeds_max_chars(self, identifier: SpeakerIdentifier):
        text = "A" * 50 + "\n" + "B" * 50 + "\n" + "C" * 50
        result = identifier._split_at_scene_breaks(text, max_chars=60)
        for chunk in result:
            assert len(chunk) <= 60

    def test_hard_split_when_no_breaks(self, identifier: SpeakerIdentifier):
        text = "A" * 200  # No natural break points
        result = identifier._split_at_scene_breaks(text, max_chars=100)
        assert len(result) == 2
        for chunk in result:
            assert len(chunk) <= 100

    def test_prefers_scene_breaks_over_double_newlines(self, identifier: SpeakerIdentifier):
        text = "Part one.\n\nMiddle.\n***\nPart two."
        result = identifier._split_at_scene_breaks(text, max_chars=30)
        # Should prefer the *** break
        assert any("Part two." in chunk for chunk in result)

    def test_multiple_scene_breaks(self, identifier: SpeakerIdentifier):
        text = "Section 1.\n***\nSection 2.\n***\nSection 3."
        result = identifier._split_at_scene_breaks(text, max_chars=20)
        assert len(result) == 3


# ── _parse_segments ────────────────────────────────────────────────────


class TestParseSegments:
    def test_parses_list_of_segments(self):
        data = [
            {"speaker": "narrator", "text": "He walked in."},
            {"speaker": "Alice", "text": "Hello!"},
        ]
        result = SpeakerIdentifier._parse_segments(data)
        assert len(result) == 2
        assert result[0] == {"speaker": "narrator", "text": "He walked in."}
        assert result[1] == {"speaker": "Alice", "text": "Hello!"}

    def test_parses_wrapped_segments(self):
        data = {"segments": [{"speaker": "narrator", "text": "Text."}]}
        result = SpeakerIdentifier._parse_segments(data)
        assert len(result) == 1
        assert result[0]["speaker"] == "narrator"

    def test_skips_entries_missing_speaker(self):
        data = [
            {"speaker": "narrator", "text": "Good."},
            {"text": "Missing speaker."},
        ]
        result = SpeakerIdentifier._parse_segments(data)
        assert len(result) == 1

    def test_skips_entries_missing_text(self):
        data = [
            {"speaker": "narrator", "text": "Good."},
            {"speaker": "Alice"},
        ]
        result = SpeakerIdentifier._parse_segments(data)
        assert len(result) == 1

    def test_empty_list(self):
        assert SpeakerIdentifier._parse_segments([]) == []

    def test_non_list_non_dict(self):
        assert SpeakerIdentifier._parse_segments("invalid") == []

    def test_dict_without_known_key(self):
        assert SpeakerIdentifier._parse_segments({"unknown": []}) == []


# ── _call_ollama ───────────────────────────────────────────────────────


class TestCallOllama:
    def test_successful_call(self, identifier: SpeakerIdentifier):
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "message": {
                "role": "assistant",
                "content": json.dumps({"speakers": [{"name": "Alice", "description": "young woman"}]}),
            }
        }
        mock_response.raise_for_status = MagicMock()

        with patch("app.speaker_identification.requests.post", return_value=mock_response):
            result = identifier._call_ollama("system instructions", "user content", _ROSTER_SCHEMA, 0.0)
            assert result == {"speakers": [{"name": "Alice", "description": "young woman"}]}

    def test_connection_error(self, identifier: SpeakerIdentifier):
        with patch(
            "app.speaker_identification.requests.post",
            side_effect=__import__("requests").ConnectionError("refused"),
        ):
            with pytest.raises(SpeakerIdentificationError, match="Cannot connect"):
                identifier._call_ollama("system", "user", _ROSTER_SCHEMA, 0.0)

    def test_timeout_error(self, identifier: SpeakerIdentifier):
        with patch(
            "app.speaker_identification.requests.post",
            side_effect=__import__("requests").Timeout("timed out"),
        ):
            with pytest.raises(SpeakerIdentificationError, match="timed out"):
                identifier._call_ollama("system", "user", _ROSTER_SCHEMA, 0.0, timeout=5)

    def test_invalid_json_response(self, identifier: SpeakerIdentifier):
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "message": {"role": "assistant", "content": "not valid json {{{"}
        }
        mock_response.raise_for_status = MagicMock()

        with patch("app.speaker_identification.requests.post", return_value=mock_response):
            with pytest.raises(SpeakerIdentificationError, match="invalid JSON"):
                identifier._call_ollama("system", "user", _ROSTER_SCHEMA, 0.0)

    def test_sends_correct_payload(self, identifier: SpeakerIdentifier):
        mock_response = MagicMock()
        mock_response.json.return_value = {
            "message": {"role": "assistant", "content": "{}"}
        }
        mock_response.raise_for_status = MagicMock()

        with patch("app.speaker_identification.requests.post", return_value=mock_response) as mock_post:
            identifier._call_ollama("system instructions", "user content", _ROSTER_SCHEMA, 0.0, timeout=60)
            mock_post.assert_called_once()
            call_kwargs = mock_post.call_args
            payload = call_kwargs.kwargs.get("json") or call_kwargs[1].get("json")
            assert payload["model"] == "qwen3:8b"
            assert payload["messages"] == [
                {"role": "system", "content": "system instructions"},
                {"role": "user", "content": "user content"},
            ]
            assert payload["stream"] is False
            assert payload["options"]["temperature"] == 0.0
            assert payload["format"] == _ROSTER_SCHEMA
            assert payload["think"] is False
            # Verify endpoint is /api/chat
            call_url = call_kwargs.args[0] if call_kwargs.args else call_kwargs.kwargs.get("url", "")
            assert call_url.endswith("/api/chat")
            assert call_kwargs.kwargs.get("timeout") == 60 or call_kwargs[1].get("timeout") == 60


# ── _call_ollama_with_retry ────────────────────────────────────────────


class TestCallOllamaWithRetry:
    def test_returns_on_first_success(self, identifier: SpeakerIdentifier):
        with patch.object(
            identifier, "_call_ollama", return_value={"speakers": []}
        ) as mock:
            result = identifier._call_ollama_with_retry("system", "user", _ROSTER_SCHEMA, 0.0)
            assert result == {"speakers": []}
            mock.assert_called_once()

    def test_retries_on_invalid_json(self, identifier: SpeakerIdentifier):
        call_count = 0

        def side_effect(system_prompt, user_content, schema, temp, timeout=None):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                raise SpeakerIdentificationError("Ollama returned invalid JSON: ...")
            return {"speakers": []}

        with patch.object(identifier, "_call_ollama", side_effect=side_effect):
            result = identifier._call_ollama_with_retry("system", "user", _ROSTER_SCHEMA, 0.0)
            assert result == {"speakers": []}
            assert call_count == 2

    def test_does_not_retry_on_connection_error(self, identifier: SpeakerIdentifier):
        with patch.object(
            identifier,
            "_call_ollama",
            side_effect=SpeakerIdentificationError("Cannot connect to Ollama"),
        ):
            with pytest.raises(SpeakerIdentificationError, match="Cannot connect"):
                identifier._call_ollama_with_retry("system", "user", _ROSTER_SCHEMA, 0.0)

    def test_raises_after_both_attempts_fail(self, identifier: SpeakerIdentifier):
        with patch.object(
            identifier,
            "_call_ollama",
            side_effect=SpeakerIdentificationError("Ollama returned invalid JSON: ..."),
        ):
            with pytest.raises(SpeakerIdentificationError, match="both attempts"):
                identifier._call_ollama_with_retry("system", "user", _ROSTER_SCHEMA, 0.0)


# ── extract_roster ─────────────────────────────────────────────────────


class TestExtractRoster:
    def test_extracts_speakers(self, identifier: SpeakerIdentifier):
        ollama_response = {
            "speakers": [
                {"name": "Kael", "description": "young elven ranger, male"},
                {"name": "Elena", "description": "human mage, female"},
            ]
        }
        with patch.object(
            identifier, "_call_ollama_with_retry", return_value=ollama_response
        ):
            result = identifier.extract_roster("chapter text")
            assert len(result) == 2
            assert result[0] == {"name": "Kael", "description": "young elven ranger, male"}
            assert result[1] == {"name": "Elena", "description": "human mage, female"}

    def test_handles_bare_list_response(self, identifier: SpeakerIdentifier):
        ollama_response = [
            {"name": "Alice", "description": "warrior"},
        ]
        with patch.object(
            identifier, "_call_ollama_with_retry", return_value=ollama_response
        ):
            result = identifier.extract_roster("text")
            assert len(result) == 1
            assert result[0]["name"] == "Alice"

    def test_skips_entries_without_name(self, identifier: SpeakerIdentifier):
        ollama_response = {
            "speakers": [
                {"name": "Alice", "description": "warrior"},
                {"description": "no name here"},
            ]
        }
        with patch.object(
            identifier, "_call_ollama_with_retry", return_value=ollama_response
        ):
            result = identifier.extract_roster("text")
            assert len(result) == 1

    def test_defaults_missing_description(self, identifier: SpeakerIdentifier):
        ollama_response = {"speakers": [{"name": "Bob"}]}
        with patch.object(
            identifier, "_call_ollama_with_retry", return_value=ollama_response
        ):
            result = identifier.extract_roster("text")
            assert result[0]["description"] == ""


# ── segment_chapter ────────────────────────────────────────────────────


class TestSegmentChapter:
    def test_uses_single_pass_for_short_text(self, identifier: SpeakerIdentifier):
        roster = [{"name": "Alice", "description": "warrior"}]
        segments = [{"speaker": "narrator", "text": "Short text."}]

        with patch.object(
            identifier, "_segment_single_pass", return_value=segments
        ) as mock_single:
            result = identifier.segment_chapter(
                "Short text.", roster, "narrator", max_single_pass_chars=1000
            )
            mock_single.assert_called_once()
            assert result == segments

    def test_uses_chunked_for_long_text(self, identifier: SpeakerIdentifier):
        roster = [{"name": "Alice", "description": "warrior"}]
        segments = [{"speaker": "narrator", "text": "Long text."}]
        long_text = "A" * 2000

        with patch.object(
            identifier, "_segment_chunked", return_value=segments
        ) as mock_chunked:
            result = identifier.segment_chapter(
                long_text, roster, "narrator", max_single_pass_chars=1000
            )
            mock_chunked.assert_called_once()
            assert result == segments

    def test_boundary_uses_single_pass(self, identifier: SpeakerIdentifier):
        """Text exactly at the limit should use single pass."""
        roster = [{"name": "Alice", "description": "warrior"}]
        segments = [{"speaker": "narrator", "text": "Exact."}]
        text = "A" * 100

        with patch.object(
            identifier, "_segment_single_pass", return_value=segments
        ) as mock_single:
            identifier.segment_chapter(text, roster, "narrator", max_single_pass_chars=100)
            mock_single.assert_called_once()


# ── _segment_single_pass ──────────────────────────────────────────────


class TestSegmentSinglePass:
    def test_returns_parsed_segments(self, identifier: SpeakerIdentifier):
        ollama_response = [
            {"speaker": "narrator", "text": "He walked in."},
            {"speaker": "Alice", "text": "Hello!"},
        ]
        with patch.object(
            identifier, "_call_ollama_with_retry", return_value=ollama_response
        ):
            result = identifier._segment_single_pass(
                "He walked in. \"Hello!\"",
                [{"name": "Alice", "description": "warrior"}],
                "narrator",
            )
            assert len(result) == 2
            assert result[0]["speaker"] == "narrator"
            assert result[1]["speaker"] == "Alice"


# ── _segment_chunked ──────────────────────────────────────────────────


class TestSegmentChunked:
    def test_combines_chunks(self, identifier: SpeakerIdentifier):
        roster = [{"name": "Alice", "description": "warrior"}]

        # Simulate two chunks being processed
        call_count = 0

        def mock_call(system_prompt, user_content, schema, temp, timeout=None):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                return {"segments": [{"speaker": "narrator", "text": "First chunk."}]}
            return {"segments": [{"speaker": "Alice", "text": "Second chunk."}]}

        text = "First chunk.\n\nSecond chunk."

        with patch.object(identifier, "_call_ollama_with_retry", side_effect=mock_call):
            result = identifier._segment_chunked(text, roster, "narrator", chunk_size=20)
            assert len(result) == 2
            assert result[0]["text"] == "First chunk."
            assert result[1]["text"] == "Second chunk."


# ── _build_segmentation_prompt ─────────────────────────────────────────


class TestBuildSegmentationPrompt:
    def test_includes_speakers_json(self, identifier: SpeakerIdentifier):
        roster = [{"name": "Alice", "description": "warrior"}]
        system_prompt, user_content = identifier._build_segmentation_prompt(
            "Chapter text.", roster, "narrator"
        )
        assert '"Alice"' in system_prompt
        assert '"warrior"' in system_prompt

    def test_narrator_mode_uses_narrator_speaker(self, identifier: SpeakerIdentifier):
        roster = [{"name": "Alice", "description": "warrior"}]
        system_prompt, user_content = identifier._build_segmentation_prompt(
            "Chapter text.", roster, "narrator"
        )
        assert 'speaker "narrator"' in system_prompt

    def test_character_mode_uses_first_character(self, identifier: SpeakerIdentifier):
        roster = [{"name": "Alice", "description": "warrior"}]
        system_prompt, user_content = identifier._build_segmentation_prompt(
            "Chapter text.", roster, "character"
        )
        assert 'speaker "Alice"' in system_prompt

    def test_character_mode_empty_roster_falls_back_to_narrator(
        self, identifier: SpeakerIdentifier
    ):
        system_prompt, user_content = identifier._build_segmentation_prompt(
            "Chapter text.", [], "character"
        )
        assert 'speaker "narrator"' in system_prompt

    def test_includes_context_when_provided(self, identifier: SpeakerIdentifier):
        roster = [{"name": "Alice", "description": "warrior"}]
        system_prompt, user_content = identifier._build_segmentation_prompt(
            "Chapter text.", roster, "narrator", context="Previous context."
        )
        assert "Previous context." in user_content
        assert "preceding section" in user_content

    def test_no_context_section_when_none(self, identifier: SpeakerIdentifier):
        roster = [{"name": "Alice", "description": "warrior"}]
        system_prompt, user_content = identifier._build_segmentation_prompt(
            "Chapter text.", roster, "narrator", context=None
        )
        assert "preceding section" not in user_content

    def test_includes_no_think_directive(self, identifier: SpeakerIdentifier):
        """Verify /no_think is present in system prompt for Qwen3."""
        roster = [{"name": "Alice", "description": "warrior"}]
        system_prompt, user_content = identifier._build_segmentation_prompt(
            "Chapter text.", roster, "narrator"
        )
        assert "/no_think" in system_prompt

    def test_chapter_text_in_user_content(self, identifier: SpeakerIdentifier):
        roster = [{"name": "Alice", "description": "warrior"}]
        system_prompt, user_content = identifier._build_segmentation_prompt(
            "Chapter text.", roster, "narrator"
        )
        assert "Chapter text." in user_content
