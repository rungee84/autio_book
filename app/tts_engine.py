"""TTS Engine module for Story Narrator.

Wraps the Kokoro ONNX text-to-speech engine to generate audio for
individual segments, full chapters, and short voice preview clips.
"""

import logging

import numpy as np

logger = logging.getLogger(__name__)


class TTSEngine:
    """Kokoro ONNX wrapper for text-to-speech generation.

    Generates audio as float32 numpy arrays with an associated sample rate,
    suitable for downstream stitching by the AudioStitcher.
    """

    def __init__(self, model_path: str, voices_path: str):
        """Initialize Kokoro ONNX with model and voice files.

        Args:
            model_path: Path to the Kokoro ONNX model file (e.g. kokoro-v1.0.onnx).
            voices_path: Path to the Kokoro voices file (e.g. voices-v1.0.bin).

        Raises:
            FileNotFoundError: If model or voice files are not found.
            RuntimeError: If the Kokoro engine fails to initialize.
        """
        try:
            from kokoro_onnx import Kokoro
        except ImportError as exc:
            raise RuntimeError(
                "kokoro-onnx package is not installed. "
                "Install it with: pip install kokoro-onnx"
            ) from exc

        try:
            self._kokoro = Kokoro(model_path, voices_path)
        except FileNotFoundError:
            raise FileNotFoundError(
                f"Kokoro model files not found. Ensure '{model_path}' and "
                f"'{voices_path}' exist. Download them from the Kokoro ONNX "
                "release page."
            )
        except Exception as exc:
            raise RuntimeError(
                f"Failed to initialize Kokoro ONNX engine: {exc}"
            ) from exc

        self._model_path = model_path
        self._voices_path = voices_path
        logger.info(
            "TTSEngine initialized with model=%s, voices=%s",
            model_path,
            voices_path,
        )

    def generate_segment(
        self, text: str, voice_id: str, speed: float = 1.0
    ) -> tuple[np.ndarray, int]:
        """Generate audio for a single text segment.

        Args:
            text: The text content to synthesize.
            voice_id: Kokoro voice identifier (e.g. 'af_bella', 'am_adam').
            speed: Speech speed multiplier (default 1.0).

        Returns:
            A tuple of (samples, sample_rate) where samples is a float32
            numpy array and sample_rate is an integer (e.g. 24000).

        Raises:
            ValueError: If text is empty.
            RuntimeError: If audio generation fails.
        """
        if not text or not text.strip():
            raise ValueError("Cannot generate audio for empty text")

        try:
            samples, sample_rate = self._kokoro.create(
                text, voice=voice_id, speed=speed
            )
            logger.debug(
                "Generated segment: voice=%s, speed=%.1f, samples=%d, rate=%d",
                voice_id,
                speed,
                len(samples),
                sample_rate,
            )
            return samples, sample_rate
        except Exception as exc:
            raise RuntimeError(
                f"TTS generation failed for voice={voice_id}, "
                f"text='{text[:50]}...': {exc}"
            ) from exc

    def generate_chapter(
        self,
        segments: list[dict],
        progress_callback=None,
    ) -> list[tuple[np.ndarray, int]]:
        """Generate audio for all segments in a chapter.

        Iterates through segments in order, generating audio for each.
        On per-segment errors, logs the error and skips the failed segment
        (appends None to the results list) to continue processing.

        Args:
            segments: List of segment dicts, each containing at minimum
                'text', 'voice_id', and optionally 'speed' keys.
            progress_callback: Optional callable invoked as
                progress_callback(current, total) after each segment,
                where current is 1-indexed.

        Returns:
            A list of (samples, sample_rate) tuples in segment order.
            Failed segments are represented as None in the list.
        """
        total = len(segments)
        results: list[tuple[np.ndarray, int] | None] = []

        for idx, segment in enumerate(segments):
            current = idx + 1
            text = segment.get("text", "")
            voice_id = segment.get("voice_id", "")
            speed = segment.get("speed", 1.0)

            try:
                samples, sample_rate = self.generate_segment(
                    text, voice_id, speed
                )
                results.append((samples, sample_rate))
                logger.info(
                    "Segment %d/%d generated: speaker=%s, voice=%s",
                    current,
                    total,
                    segment.get("speaker", "unknown"),
                    voice_id,
                )
            except Exception as exc:
                logger.error(
                    "Error generating segment %d/%d (speaker=%s, voice=%s, "
                    "text='%s'): %s",
                    current,
                    total,
                    segment.get("speaker", "unknown"),
                    voice_id,
                    text[:80],
                    exc,
                )
                results.append(None)

            if progress_callback is not None:
                progress_callback(current, total)

        logger.info(
            "Chapter generation complete: %d/%d segments succeeded",
            sum(1 for r in results if r is not None),
            total,
        )
        return results

    def generate_preview(
        self, text: str, voice_id: str
    ) -> tuple[np.ndarray, int]:
        """Generate a short preview clip for voice selection.

        Uses default speed (1.0) and a short text snippet to produce
        a quick audio sample suitable for previewing a voice.

        Args:
            text: Short preview text to synthesize.
            voice_id: Kokoro voice identifier to preview.

        Returns:
            A tuple of (samples, sample_rate) for the preview clip.

        Raises:
            ValueError: If text is empty.
            RuntimeError: If audio generation fails.
        """
        logger.debug("Generating preview: voice=%s, text='%s'", voice_id, text[:50])
        return self.generate_segment(text, voice_id, speed=1.0)
