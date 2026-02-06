"""Tests for the TTSEngine class in app/tts_engine.py."""

import sys
import types
from unittest.mock import MagicMock, patch

import numpy as np
import pytest


# ── Mock kokoro_onnx before importing TTSEngine ───────────────────────

def _make_mock_kokoro_module():
    """Create a mock kokoro_onnx module with a Kokoro class."""
    mock_module = types.ModuleType("kokoro_onnx")

    class MockKokoro:
        def __init__(self, model_path, voices_path):
            self.model_path = model_path
            self.voices_path = voices_path

        def create(self, text, voice="af_bella", speed=1.0):
            # Return deterministic fake audio: 100 samples of silence
            samples = np.zeros(100, dtype=np.float32)
            sample_rate = 24000
            return samples, sample_rate

    mock_module.Kokoro = MockKokoro
    return mock_module


# Install the mock module so TTSEngine can import it
sys.modules["kokoro_onnx"] = _make_mock_kokoro_module()

from app.tts_engine import TTSEngine  # noqa: E402


# ── Fixtures ──────────────────────────────────────────────────────────


@pytest.fixture
def engine():
    """Create a TTSEngine with the mocked Kokoro backend."""
    return TTSEngine("fake_model.onnx", "fake_voices.bin")


# ── __init__ ──────────────────────────────────────────────────────────


class TestInit:
    def test_creates_engine_successfully(self, engine: TTSEngine):
        assert engine._kokoro is not None
        assert engine._model_path == "fake_model.onnx"
        assert engine._voices_path == "fake_voices.bin"

    def test_missing_kokoro_package_raises_runtime_error(self):
        """If kokoro_onnx is not importable, __init__ raises RuntimeError."""
        saved = sys.modules.get("kokoro_onnx")
        try:
            sys.modules["kokoro_onnx"] = None  # simulate missing package
            # Need to reload the module to pick up the None
            import importlib
            import app.tts_engine as tts_mod
            importlib.reload(tts_mod)
            with pytest.raises(RuntimeError, match="kokoro-onnx package is not installed"):
                tts_mod.TTSEngine("model.onnx", "voices.bin")
        finally:
            sys.modules["kokoro_onnx"] = saved
            import importlib
            import app.tts_engine as tts_mod
            importlib.reload(tts_mod)

    def test_file_not_found_raises(self):
        """If model files don't exist, __init__ raises FileNotFoundError."""
        mock_mod = _make_mock_kokoro_module()
        original_init = mock_mod.Kokoro.__init__

        def raising_init(self, model_path, voices_path):
            raise FileNotFoundError(f"No such file: {model_path}")

        mock_mod.Kokoro.__init__ = raising_init
        saved = sys.modules["kokoro_onnx"]
        try:
            sys.modules["kokoro_onnx"] = mock_mod
            import importlib
            import app.tts_engine as tts_mod
            importlib.reload(tts_mod)
            with pytest.raises(FileNotFoundError, match="Kokoro model files not found"):
                tts_mod.TTSEngine("missing.onnx", "missing.bin")
        finally:
            sys.modules["kokoro_onnx"] = saved
            import importlib
            import app.tts_engine as tts_mod
            importlib.reload(tts_mod)


# ── generate_segment ──────────────────────────────────────────────────


class TestGenerateSegment:
    def test_returns_tuple_of_samples_and_rate(self, engine: TTSEngine):
        samples, rate = engine.generate_segment("Hello world", "af_bella")
        assert isinstance(samples, np.ndarray)
        assert samples.dtype == np.float32
        assert isinstance(rate, int)
        assert rate == 24000

    def test_returns_non_empty_samples(self, engine: TTSEngine):
        samples, _ = engine.generate_segment("Hello world", "af_bella")
        assert len(samples) > 0

    def test_empty_text_raises_value_error(self, engine: TTSEngine):
        with pytest.raises(ValueError, match="empty text"):
            engine.generate_segment("", "af_bella")

    def test_whitespace_only_text_raises_value_error(self, engine: TTSEngine):
        with pytest.raises(ValueError, match="empty text"):
            engine.generate_segment("   \n\t  ", "af_bella")

    def test_custom_speed(self, engine: TTSEngine):
        """Speed parameter is passed through to Kokoro."""
        engine._kokoro.create = MagicMock(
            return_value=(np.zeros(50, dtype=np.float32), 24000)
        )
        engine.generate_segment("Test", "am_adam", speed=1.5)
        engine._kokoro.create.assert_called_once_with(
            "Test", voice="am_adam", speed=1.5
        )

    def test_default_speed_is_one(self, engine: TTSEngine):
        engine._kokoro.create = MagicMock(
            return_value=(np.zeros(50, dtype=np.float32), 24000)
        )
        engine.generate_segment("Test", "am_adam")
        engine._kokoro.create.assert_called_once_with(
            "Test", voice="am_adam", speed=1.0
        )

    def test_kokoro_error_raises_runtime_error(self, engine: TTSEngine):
        engine._kokoro.create = MagicMock(
            side_effect=Exception("Kokoro internal error")
        )
        with pytest.raises(RuntimeError, match="TTS generation failed"):
            engine.generate_segment("Hello", "af_bella")


# ── generate_chapter ──────────────────────────────────────────────────


class TestGenerateChapter:
    def test_generates_all_segments(self, engine: TTSEngine):
        segments = [
            {"text": "Hello", "voice_id": "af_bella", "speaker": "Alice"},
            {"text": "World", "voice_id": "am_adam", "speaker": "Bob"},
        ]
        results = engine.generate_chapter(segments)
        assert len(results) == 2
        assert all(r is not None for r in results)

    def test_returns_tuples_of_samples_and_rate(self, engine: TTSEngine):
        segments = [{"text": "Hello", "voice_id": "af_bella", "speaker": "Alice"}]
        results = engine.generate_chapter(segments)
        samples, rate = results[0]
        assert isinstance(samples, np.ndarray)
        assert isinstance(rate, int)

    def test_progress_callback_called_for_each_segment(self, engine: TTSEngine):
        segments = [
            {"text": "Seg 1", "voice_id": "af_bella", "speaker": "Alice"},
            {"text": "Seg 2", "voice_id": "am_adam", "speaker": "Bob"},
            {"text": "Seg 3", "voice_id": "af_bella", "speaker": "Alice"},
        ]
        calls = []
        engine.generate_chapter(segments, progress_callback=lambda c, t: calls.append((c, t)))
        assert calls == [(1, 3), (2, 3), (3, 3)]

    def test_progress_callback_with_single_segment(self, engine: TTSEngine):
        segments = [{"text": "Only one", "voice_id": "af_bella", "speaker": "Narrator"}]
        calls = []
        engine.generate_chapter(segments, progress_callback=lambda c, t: calls.append((c, t)))
        assert calls == [(1, 1)]

    def test_empty_segments_list(self, engine: TTSEngine):
        results = engine.generate_chapter([])
        assert results == []

    def test_no_progress_callback(self, engine: TTSEngine):
        """Should work fine without a progress callback."""
        segments = [{"text": "Hello", "voice_id": "af_bella", "speaker": "Alice"}]
        results = engine.generate_chapter(segments)
        assert len(results) == 1

    def test_skips_failed_segment_and_continues(self, engine: TTSEngine):
        """On per-segment error, logs and continues with None."""
        call_count = 0
        original_create = engine._kokoro.create

        def failing_on_second(text, voice="", speed=1.0):
            nonlocal call_count
            call_count += 1
            if call_count == 2:
                raise Exception("Segment 2 failed")
            return original_create(text, voice=voice, speed=speed)

        engine._kokoro.create = failing_on_second

        segments = [
            {"text": "Seg 1", "voice_id": "af_bella", "speaker": "Alice"},
            {"text": "Seg 2", "voice_id": "am_adam", "speaker": "Bob"},
            {"text": "Seg 3", "voice_id": "af_bella", "speaker": "Alice"},
        ]
        results = engine.generate_chapter(segments)
        assert len(results) == 3
        assert results[0] is not None
        assert results[1] is None  # failed segment
        assert results[2] is not None

    def test_progress_callback_called_even_on_failure(self, engine: TTSEngine):
        """Progress callback fires for failed segments too."""
        engine._kokoro.create = MagicMock(
            side_effect=Exception("All fail")
        )
        segments = [
            {"text": "Seg 1", "voice_id": "af_bella", "speaker": "Alice"},
            {"text": "Seg 2", "voice_id": "am_adam", "speaker": "Bob"},
        ]
        calls = []
        engine.generate_chapter(segments, progress_callback=lambda c, t: calls.append((c, t)))
        assert calls == [(1, 2), (2, 2)]
        assert all(r is None for r in engine.generate_chapter(segments))

    def test_uses_segment_speed_if_provided(self, engine: TTSEngine):
        engine._kokoro.create = MagicMock(
            return_value=(np.zeros(50, dtype=np.float32), 24000)
        )
        segments = [{"text": "Fast", "voice_id": "af_bella", "speaker": "Alice", "speed": 2.0}]
        engine.generate_chapter(segments)
        engine._kokoro.create.assert_called_once_with("Fast", voice="af_bella", speed=2.0)

    def test_defaults_speed_to_one(self, engine: TTSEngine):
        engine._kokoro.create = MagicMock(
            return_value=(np.zeros(50, dtype=np.float32), 24000)
        )
        segments = [{"text": "Normal", "voice_id": "af_bella", "speaker": "Alice"}]
        engine.generate_chapter(segments)
        engine._kokoro.create.assert_called_once_with("Normal", voice="af_bella", speed=1.0)


# ── generate_preview ──────────────────────────────────────────────────


class TestGeneratePreview:
    def test_returns_tuple_of_samples_and_rate(self, engine: TTSEngine):
        samples, rate = engine.generate_preview("Preview text", "af_bella")
        assert isinstance(samples, np.ndarray)
        assert isinstance(rate, int)

    def test_uses_default_speed(self, engine: TTSEngine):
        engine._kokoro.create = MagicMock(
            return_value=(np.zeros(50, dtype=np.float32), 24000)
        )
        engine.generate_preview("Preview", "am_adam")
        engine._kokoro.create.assert_called_once_with(
            "Preview", voice="am_adam", speed=1.0
        )

    def test_empty_text_raises_value_error(self, engine: TTSEngine):
        with pytest.raises(ValueError, match="empty text"):
            engine.generate_preview("", "af_bella")

    def test_kokoro_error_raises_runtime_error(self, engine: TTSEngine):
        engine._kokoro.create = MagicMock(
            side_effect=Exception("Preview failed")
        )
        with pytest.raises(RuntimeError, match="TTS generation failed"):
            engine.generate_preview("Hello", "af_bella")
