"""Tests for the AudioStitcher class in app/audio_stitcher.py."""

import os
import tempfile

import numpy as np
import pytest
from pydub import AudioSegment

from app.audio_stitcher import AudioStitcher


@pytest.fixture
def stitcher() -> AudioStitcher:
    """Create an AudioStitcher with default pause durations."""
    return AudioStitcher()


@pytest.fixture
def custom_stitcher() -> AudioStitcher:
    """Create an AudioStitcher with custom pause durations."""
    return AudioStitcher(
        pause_same_speaker=100,
        pause_speaker_change=300,
        pause_scene_break=1000,
    )


def make_samples(duration_s: float = 0.1, sample_rate: int = 24000) -> np.ndarray:
    """Generate a short sine wave as float32 samples."""
    t = np.linspace(0, duration_s, int(sample_rate * duration_s), dtype=np.float32)
    return np.sin(2 * np.pi * 440 * t).astype(np.float32)


# ── __init__ ───────────────────────────────────────────────────────────


class TestInit:
    def test_default_pause_durations(self, stitcher: AudioStitcher):
        assert stitcher.pause_same_speaker == 200
        assert stitcher.pause_speaker_change == 500
        assert stitcher.pause_scene_break == 1500

    def test_custom_pause_durations(self, custom_stitcher: AudioStitcher):
        assert custom_stitcher.pause_same_speaker == 100
        assert custom_stitcher.pause_speaker_change == 300
        assert custom_stitcher.pause_scene_break == 1000


# ── numpy_to_audiosegment ─────────────────────────────────────────────


class TestNumpyToAudiosegment:
    def test_returns_audiosegment(self, stitcher: AudioStitcher):
        samples = make_samples()
        result = stitcher.numpy_to_audiosegment(samples, 24000)
        assert isinstance(result, AudioSegment)

    def test_mono_channel(self, stitcher: AudioStitcher):
        samples = make_samples()
        result = stitcher.numpy_to_audiosegment(samples, 24000)
        assert result.channels == 1

    def test_16bit_sample_width(self, stitcher: AudioStitcher):
        samples = make_samples()
        result = stitcher.numpy_to_audiosegment(samples, 24000)
        assert result.sample_width == 2  # 16-bit = 2 bytes

    def test_frame_rate_preserved(self, stitcher: AudioStitcher):
        samples = make_samples(sample_rate=44100)
        result = stitcher.numpy_to_audiosegment(samples, 44100)
        assert result.frame_rate == 44100

    def test_duration_matches(self, stitcher: AudioStitcher):
        duration_s = 0.5
        sample_rate = 24000
        samples = make_samples(duration_s=duration_s, sample_rate=sample_rate)
        result = stitcher.numpy_to_audiosegment(samples, sample_rate)
        # pydub duration in ms, allow 1ms tolerance
        expected_ms = duration_s * 1000
        assert abs(len(result) - expected_ms) <= 1

    def test_clips_values_above_one(self, stitcher: AudioStitcher):
        """Values > 1.0 should be clipped to avoid int16 overflow."""
        samples = np.array([1.5, 2.0, -1.5, -2.0], dtype=np.float32)
        result = stitcher.numpy_to_audiosegment(samples, 24000)
        # Should not raise; result should be a valid AudioSegment
        assert isinstance(result, AudioSegment)

    def test_silence_input(self, stitcher: AudioStitcher):
        """All-zero samples should produce a valid silent AudioSegment."""
        samples = np.zeros(2400, dtype=np.float32)
        result = stitcher.numpy_to_audiosegment(samples, 24000)
        assert isinstance(result, AudioSegment)
        assert len(result) == 100  # 2400 samples / 24000 Hz = 0.1s = 100ms

    def test_preserves_relative_ordering(self, stitcher: AudioStitcher):
        """Conversion should preserve the relative ordering of samples."""
        samples = np.array([0.0, 0.25, 0.5, 0.75, 1.0], dtype=np.float32)
        seg = stitcher.numpy_to_audiosegment(samples, 24000)
        # Extract raw int16 data back
        raw = np.frombuffer(seg.raw_data, dtype=np.int16)
        # Check monotonically non-decreasing
        for i in range(len(raw) - 1):
            assert raw[i] <= raw[i + 1]


# ── get_pause_duration ─────────────────────────────────────────────────


class TestGetPauseDuration:
    def test_same_speaker_pause(self, stitcher: AudioStitcher):
        result = stitcher.get_pause_duration("Alice", "Alice", "Hello there.")
        assert result == 200

    def test_speaker_change_pause(self, stitcher: AudioStitcher):
        result = stitcher.get_pause_duration("Alice", "Bob", "Hello there.")
        assert result == 500

    def test_scene_break_triple_asterisk(self, stitcher: AudioStitcher):
        result = stitcher.get_pause_duration("Alice", "Bob", "*** Scene break")
        assert result == 1500

    def test_scene_break_triple_dash(self, stitcher: AudioStitcher):
        result = stitcher.get_pause_duration("Alice", "Alice", "--- divider")
        assert result == 1500

    def test_scene_break_triple_equals(self, stitcher: AudioStitcher):
        result = stitcher.get_pause_duration("Alice", "Bob", "=== new section")
        assert result == 1500

    def test_scene_break_priority_over_speaker_change(self, stitcher: AudioStitcher):
        """Scene break should take priority over speaker change."""
        result = stitcher.get_pause_duration("Alice", "Bob", "*** break")
        assert result == 1500

    def test_scene_break_priority_over_same_speaker(self, stitcher: AudioStitcher):
        """Scene break should take priority over same-speaker pause."""
        result = stitcher.get_pause_duration("Alice", "Alice", "*** break")
        assert result == 1500

    def test_scene_break_with_leading_whitespace(self, stitcher: AudioStitcher):
        """Leading whitespace should be stripped before checking markers."""
        result = stitcher.get_pause_duration("Alice", "Bob", "  *** break")
        assert result == 1500

    def test_first_segment_same_speaker_pause(self, stitcher: AudioStitcher):
        """First segment (prev_speaker=None) should get same-speaker pause."""
        result = stitcher.get_pause_duration(None, "Alice", "Hello.")
        assert result == 200

    def test_first_segment_scene_break(self, stitcher: AudioStitcher):
        """First segment with scene break marker should get scene-break pause."""
        result = stitcher.get_pause_duration(None, "Alice", "*** Start")
        assert result == 1500

    def test_custom_pause_durations(self, custom_stitcher: AudioStitcher):
        assert custom_stitcher.get_pause_duration("A", "A", "text") == 100
        assert custom_stitcher.get_pause_duration("A", "B", "text") == 300
        assert custom_stitcher.get_pause_duration("A", "B", "*** x") == 1000

    def test_narrator_to_character_is_speaker_change(self, stitcher: AudioStitcher):
        result = stitcher.get_pause_duration("narrator", "Alice", "Hello.")
        assert result == 500


# ── stitch ─────────────────────────────────────────────────────────────


class TestStitch:
    def test_single_segment_wav(self, stitcher: AudioStitcher):
        """Stitching a single segment should produce a valid WAV file."""
        samples = make_samples(duration_s=0.1)
        segment_audio = [(samples, 24000)]
        segments = [{"speaker": "narrator", "text": "Hello."}]

        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "out.wav")
            result = stitcher.stitch(segment_audio, segments, path, format="wav")
            assert result == path
            assert os.path.exists(path)
            assert os.path.getsize(path) > 0

    def test_multiple_segments_same_speaker(self, stitcher: AudioStitcher):
        """Multiple segments with same speaker should have same-speaker pauses."""
        samples = make_samples(duration_s=0.1)
        segment_audio = [(samples, 24000), (samples, 24000)]
        segments = [
            {"speaker": "narrator", "text": "First."},
            {"speaker": "narrator", "text": "Second."},
        ]

        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "out.wav")
            stitcher.stitch(segment_audio, segments, path, format="wav")
            result = AudioSegment.from_wav(path)
            # Expected: 100ms + 200ms pause + 100ms = 400ms
            assert abs(len(result) - 400) <= 5

    def test_speaker_change_pause_in_output(self, stitcher: AudioStitcher):
        """Speaker change should insert a 500ms pause."""
        samples = make_samples(duration_s=0.1)
        segment_audio = [(samples, 24000), (samples, 24000)]
        segments = [
            {"speaker": "narrator", "text": "He said."},
            {"speaker": "Alice", "text": "Hello!"},
        ]

        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "out.wav")
            stitcher.stitch(segment_audio, segments, path, format="wav")
            result = AudioSegment.from_wav(path)
            # Expected: 100ms + 500ms pause + 100ms = 700ms
            assert abs(len(result) - 700) <= 5

    def test_scene_break_pause_in_output(self, stitcher: AudioStitcher):
        """Scene break marker should insert a 1500ms pause."""
        samples = make_samples(duration_s=0.1)
        segment_audio = [(samples, 24000), (samples, 24000)]
        segments = [
            {"speaker": "narrator", "text": "End of scene."},
            {"speaker": "narrator", "text": "*** New scene begins."},
        ]

        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "out.wav")
            stitcher.stitch(segment_audio, segments, path, format="wav")
            result = AudioSegment.from_wav(path)
            # Expected: 100ms + 1500ms pause + 100ms = 1700ms
            assert abs(len(result) - 1700) <= 5

    def test_skips_none_entries(self, stitcher: AudioStitcher):
        """None entries (failed TTS) should be skipped."""
        samples = make_samples(duration_s=0.1)
        segment_audio = [(samples, 24000), None, (samples, 24000)]
        segments = [
            {"speaker": "narrator", "text": "First."},
            {"speaker": "Alice", "text": "Failed segment."},
            {"speaker": "narrator", "text": "Third."},
        ]

        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "out.wav")
            result_path = stitcher.stitch(
                segment_audio, segments, path, format="wav"
            )
            assert os.path.exists(result_path)
            # Should have 2 segments stitched, not 3
            result = AudioSegment.from_wav(path)
            # narrator -> narrator (skipping Alice): same speaker pause = 200ms
            # Expected: 100ms + 200ms + 100ms = 400ms
            assert abs(len(result) - 400) <= 5

    def test_empty_segment_audio_raises(self, stitcher: AudioStitcher):
        """Empty segment_audio list should raise ValueError."""
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "out.wav")
            with pytest.raises(ValueError, match="empty"):
                stitcher.stitch([], [], path, format="wav")

    def test_all_none_raises(self, stitcher: AudioStitcher):
        """All-None segment_audio should raise ValueError."""
        segments = [{"speaker": "narrator", "text": "Hello."}]
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "out.wav")
            with pytest.raises(ValueError, match="no valid"):
                stitcher.stitch([None], segments, path, format="wav")

    def test_returns_output_path(self, stitcher: AudioStitcher):
        """stitch() should return the output file path."""
        samples = make_samples(duration_s=0.1)
        segment_audio = [(samples, 24000)]
        segments = [{"speaker": "narrator", "text": "Hello."}]

        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "out.wav")
            result = stitcher.stitch(segment_audio, segments, path, format="wav")
            assert result == path

    def test_creates_output_directory(self, stitcher: AudioStitcher):
        """stitch() should create the output directory if it doesn't exist."""
        samples = make_samples(duration_s=0.1)
        segment_audio = [(samples, 24000)]
        segments = [{"speaker": "narrator", "text": "Hello."}]

        with tempfile.TemporaryDirectory() as tmpdir:
            nested_path = os.path.join(tmpdir, "sub", "dir", "out.wav")
            stitcher.stitch(segment_audio, segments, nested_path, format="wav")
            assert os.path.exists(nested_path)

    def test_three_segments_mixed_pauses(self, stitcher: AudioStitcher):
        """Three segments with different pause types."""
        samples = make_samples(duration_s=0.1)
        segment_audio = [(samples, 24000)] * 3
        segments = [
            {"speaker": "narrator", "text": "Narration."},
            {"speaker": "Alice", "text": "Dialogue."},  # speaker change: 500ms
            {"speaker": "Alice", "text": "More dialogue."},  # same speaker: 200ms
        ]

        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "out.wav")
            stitcher.stitch(segment_audio, segments, path, format="wav")
            result = AudioSegment.from_wav(path)
            # Expected: 100ms + 500ms + 100ms + 200ms + 100ms = 1000ms
            assert abs(len(result) - 1000) <= 5
