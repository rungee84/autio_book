"""Tests for the SegmentationValidator class in app/validation.py."""

import pytest

from app.validation import SegmentationValidator, ValidationResult


@pytest.fixture
def validator():
    """Create a SegmentationValidator with default threshold."""
    return SegmentationValidator(similarity_threshold=0.95)


# ── normalize_whitespace ───────────────────────────────────────────────


class TestNormalizeWhitespace:
    def test_collapses_multiple_spaces(self, validator: SegmentationValidator):
        assert validator.normalize_whitespace("hello   world") == "hello world"

    def test_collapses_tabs(self, validator: SegmentationValidator):
        assert validator.normalize_whitespace("hello\tworld") == "hello world"

    def test_collapses_newlines(self, validator: SegmentationValidator):
        assert validator.normalize_whitespace("hello\n\nworld") == "hello world"

    def test_collapses_mixed_whitespace(self, validator: SegmentationValidator):
        assert validator.normalize_whitespace("hello \t\n  world") == "hello world"

    def test_strips_leading_trailing(self, validator: SegmentationValidator):
        assert validator.normalize_whitespace("  hello world  ") == "hello world"

    def test_empty_string(self, validator: SegmentationValidator):
        assert validator.normalize_whitespace("") == ""

    def test_whitespace_only(self, validator: SegmentationValidator):
        assert validator.normalize_whitespace("   \t\n  ") == ""

    def test_single_word(self, validator: SegmentationValidator):
        assert validator.normalize_whitespace("hello") == "hello"

    def test_already_normalized(self, validator: SegmentationValidator):
        assert validator.normalize_whitespace("hello world") == "hello world"

    def test_idempotent(self, validator: SegmentationValidator):
        text = "  hello \t\n  world  "
        once = validator.normalize_whitespace(text)
        twice = validator.normalize_whitespace(once)
        assert once == twice


# ── check_completeness ─────────────────────────────────────────────────


class TestCheckCompleteness:
    def test_exact_match(self, validator: SegmentationValidator):
        segments = [
            {"speaker": "narrator", "text": "Hello world."},
        ]
        ok, score = validator.check_completeness(segments, "Hello world.")
        assert ok is True
        assert score == 1.0

    def test_whitespace_differences_still_match(self, validator: SegmentationValidator):
        segments = [
            {"speaker": "narrator", "text": "Hello"},
            {"speaker": "Alice", "text": "world."},
        ]
        ok, score = validator.check_completeness(segments, "Hello\n\nworld.")
        assert ok is True
        assert score == 1.0

    def test_completely_different_text_fails(self, validator: SegmentationValidator):
        segments = [
            {"speaker": "narrator", "text": "Something completely different."},
        ]
        ok, score = validator.check_completeness(segments, "Original text here.")
        assert ok is False
        assert score < 0.95

    def test_minor_difference_above_threshold(self, validator: SegmentationValidator):
        # A very long text with a tiny difference should still pass
        original = "The quick brown fox jumps over the lazy dog. " * 10
        # Change one word
        modified = original.replace("lazy", "sleepy", 1)
        segments = [{"speaker": "narrator", "text": modified}]
        ok, score = validator.check_completeness(segments, original)
        assert ok is True
        assert score >= 0.95

    def test_empty_segments_vs_empty_text(self, validator: SegmentationValidator):
        ok, score = validator.check_completeness([], "")
        assert ok is True
        assert score == 1.0

    def test_empty_segments_vs_nonempty_text(self, validator: SegmentationValidator):
        ok, score = validator.check_completeness([], "Some text here.")
        assert ok is False

    def test_custom_threshold(self):
        validator = SegmentationValidator(similarity_threshold=0.5)
        segments = [{"speaker": "narrator", "text": "Hello world"}]
        ok, score = validator.check_completeness(segments, "Hello beautiful world")
        # With a low threshold, partial matches should pass
        assert ok is True

    def test_segments_missing_text_field(self, validator: SegmentationValidator):
        segments = [{"speaker": "narrator"}]
        ok, score = validator.check_completeness(segments, "")
        assert ok is True  # empty text from .get("text", "") matches empty original


# ── check_speaker_consistency ──────────────────────────────────────────


class TestCheckSpeakerConsistency:
    def test_all_known_speakers(self, validator: SegmentationValidator):
        roster = [{"name": "Alice"}, {"name": "Bob"}]
        segments = [
            {"speaker": "narrator", "text": "He said."},
            {"speaker": "Alice", "text": "Hello!"},
            {"speaker": "Bob", "text": "Hi!"},
        ]
        unknown = validator.check_speaker_consistency(segments, roster)
        assert unknown == []

    def test_unknown_speaker_detected(self, validator: SegmentationValidator):
        roster = [{"name": "Alice"}]
        segments = [
            {"speaker": "narrator", "text": "He said."},
            {"speaker": "Charlie", "text": "Who am I?"},
        ]
        unknown = validator.check_speaker_consistency(segments, roster)
        assert unknown == ["Charlie"]

    def test_narrator_always_known(self, validator: SegmentationValidator):
        roster = []
        segments = [{"speaker": "narrator", "text": "Narration."}]
        unknown = validator.check_speaker_consistency(segments, roster)
        assert unknown == []

    def test_case_insensitive_matching(self, validator: SegmentationValidator):
        roster = [{"name": "Alice"}]
        segments = [
            {"speaker": "alice", "text": "Hello!"},
            {"speaker": "ALICE", "text": "Hi again!"},
            {"speaker": "Narrator", "text": "She said."},
        ]
        unknown = validator.check_speaker_consistency(segments, roster)
        assert unknown == []

    def test_multiple_unknown_speakers(self, validator: SegmentationValidator):
        roster = [{"name": "Alice"}]
        segments = [
            {"speaker": "Bob", "text": "Hi!"},
            {"speaker": "Charlie", "text": "Hey!"},
        ]
        unknown = validator.check_speaker_consistency(segments, roster)
        assert set(unknown) == {"Bob", "Charlie"}

    def test_duplicate_unknown_reported_once(self, validator: SegmentationValidator):
        roster = []
        segments = [
            {"speaker": "Unknown", "text": "First."},
            {"speaker": "Unknown", "text": "Second."},
        ]
        unknown = validator.check_speaker_consistency(segments, roster)
        assert unknown == ["Unknown"]

    def test_empty_segments(self, validator: SegmentationValidator):
        roster = [{"name": "Alice"}]
        unknown = validator.check_speaker_consistency([], roster)
        assert unknown == []

    def test_empty_roster_only_narrator_known(self, validator: SegmentationValidator):
        segments = [
            {"speaker": "narrator", "text": "Ok."},
            {"speaker": "Alice", "text": "Not ok."},
        ]
        unknown = validator.check_speaker_consistency(segments, [])
        assert unknown == ["Alice"]


# ── check_structure ────────────────────────────────────────────────────


class TestCheckStructure:
    def test_valid_segments(self, validator: SegmentationValidator):
        segments = [
            {"speaker": "narrator", "text": "Hello."},
            {"speaker": "Alice", "text": "Hi!"},
        ]
        issues = validator.check_structure(segments)
        assert issues == []

    def test_missing_speaker(self, validator: SegmentationValidator):
        segments = [{"text": "No speaker here."}]
        issues = validator.check_structure(segments)
        assert len(issues) == 1
        assert "Segment 0" in issues[0]
        assert "speaker" in issues[0]

    def test_missing_text(self, validator: SegmentationValidator):
        segments = [{"speaker": "narrator"}]
        issues = validator.check_structure(segments)
        assert len(issues) == 1
        assert "Segment 0" in issues[0]
        assert "text" in issues[0]

    def test_missing_both_fields(self, validator: SegmentationValidator):
        segments = [{}]
        issues = validator.check_structure(segments)
        assert len(issues) == 1
        assert "speaker" in issues[0]
        assert "text" in issues[0]

    def test_multiple_bad_segments(self, validator: SegmentationValidator):
        segments = [
            {"speaker": "narrator", "text": "Good."},
            {"text": "Missing speaker."},
            {"speaker": "Alice"},
        ]
        issues = validator.check_structure(segments)
        assert len(issues) == 2
        assert "Segment 1" in issues[0]
        assert "Segment 2" in issues[1]

    def test_empty_segments(self, validator: SegmentationValidator):
        issues = validator.check_structure([])
        assert issues == []

    def test_extra_fields_are_ok(self, validator: SegmentationValidator):
        segments = [{"speaker": "narrator", "text": "Hello.", "extra": "data"}]
        issues = validator.check_structure(segments)
        assert issues == []


# ── validate ───────────────────────────────────────────────────────────


class TestValidate:
    def test_all_checks_pass(self, validator: SegmentationValidator):
        segments = [
            {"speaker": "narrator", "text": "He walked in."},
            {"speaker": "Alice", "text": '"Hello!" she said.'},
        ]
        original = 'He walked in. "Hello!" she said.'
        roster = [{"name": "Alice", "description": "young woman"}]

        result = validator.validate(segments, original, roster)

        assert isinstance(result, ValidationResult)
        assert result.is_valid is True
        assert result.completeness_ok is True
        assert result.unknown_speakers == []
        assert result.structural_issues == []
        assert result.similarity_score == 1.0

    def test_completeness_failure(self, validator: SegmentationValidator):
        segments = [{"speaker": "narrator", "text": "Completely wrong text."}]
        original = "The actual original chapter text goes here."
        roster = []

        result = validator.validate(segments, original, roster)

        assert result.is_valid is False
        assert result.completeness_ok is False
        assert result.similarity_score is not None
        assert result.similarity_score < 0.95

    def test_unknown_speaker_failure(self, validator: SegmentationValidator):
        segments = [
            {"speaker": "narrator", "text": "He said."},
            {"speaker": "UnknownGuy", "text": "Who am I?"},
        ]
        original = "He said. Who am I?"
        roster = [{"name": "Alice"}]

        result = validator.validate(segments, original, roster)

        assert result.is_valid is False
        assert result.completeness_ok is True
        assert result.unknown_speakers == ["UnknownGuy"]

    def test_structural_failure(self, validator: SegmentationValidator):
        segments = [
            {"speaker": "narrator", "text": "Good."},
            {"text": "Missing speaker."},
        ]
        original = "Good. Missing speaker."
        roster = []

        result = validator.validate(segments, original, roster)

        assert result.is_valid is False
        assert len(result.structural_issues) == 1

    def test_multiple_failures(self, validator: SegmentationValidator):
        segments = [
            {"text": "Missing speaker."},  # structural issue
            {"speaker": "Ghost", "text": "Unknown."},  # unknown speaker
        ]
        original = "Completely different text."
        roster = [{"name": "Alice"}]

        result = validator.validate(segments, original, roster)

        assert result.is_valid is False
        assert result.completeness_ok is False
        assert len(result.unknown_speakers) >= 1
        assert len(result.structural_issues) >= 1

    def test_returns_validation_result_dataclass(self, validator: SegmentationValidator):
        result = validator.validate([], "", [])
        assert isinstance(result, ValidationResult)
        assert hasattr(result, "is_valid")
        assert hasattr(result, "completeness_ok")
        assert hasattr(result, "unknown_speakers")
        assert hasattr(result, "structural_issues")
        assert hasattr(result, "similarity_score")
