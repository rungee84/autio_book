"""Audio Stitcher module for Story Narrator.

Concatenates per-segment audio clips into a single output file with
configurable pauses between segments based on speaker changes and
scene break markers. Uses pydub for audio manipulation and export.
"""

import logging
import os

import numpy as np
from pydub import AudioSegment

logger = logging.getLogger(__name__)


class AudioStitcher:
    """Concatenates segment audio clips with appropriate pauses.

    Converts numpy float32 audio arrays to pydub AudioSegments, inserts
    pauses based on speaker transitions and scene breaks, and exports
    the combined result to MP3 or WAV.
    """

    # Scene break markers commonly used in web fiction (e.g. Royal Road)
    SCENE_BREAK_MARKERS = ("***", "---", "===")

    def __init__(
        self,
        pause_same_speaker: int = 200,
        pause_speaker_change: int = 500,
        pause_scene_break: int = 1500,
    ):
        """Initialize the AudioStitcher with configurable pause durations.

        Args:
            pause_same_speaker: Pause in ms between segments with the
                same speaker (default 200).
            pause_speaker_change: Pause in ms when the speaker changes
                between consecutive segments (default 500).
            pause_scene_break: Pause in ms before a segment whose text
                starts with a scene break marker (default 1500).
        """
        self.pause_same_speaker = pause_same_speaker
        self.pause_speaker_change = pause_speaker_change
        self.pause_scene_break = pause_scene_break

    def numpy_to_audiosegment(
        self, samples: np.ndarray, sample_rate: int
    ) -> AudioSegment:
        """Convert a numpy float32 array to a pydub AudioSegment.

        Scales float32 values in [-1.0, 1.0] to 16-bit PCM integers
        and wraps the result in a mono AudioSegment.

        Args:
            samples: Numpy array of float32 audio samples in [-1.0, 1.0].
            sample_rate: Sample rate in Hz (e.g. 24000).

        Returns:
            A pydub AudioSegment containing 16-bit PCM mono audio.
        """
        # Clip to [-1.0, 1.0] to avoid overflow when scaling
        clipped = np.clip(samples, -1.0, 1.0)
        # Scale to int16 range and convert
        samples_int16 = (clipped * 32767).astype(np.int16)
        byte_data = samples_int16.tobytes()

        return AudioSegment(
            data=byte_data,
            sample_width=2,  # 16-bit = 2 bytes
            frame_rate=sample_rate,
            channels=1,  # Mono
        )

    def get_pause_duration(
        self,
        prev_speaker: str | None,
        current_speaker: str,
        text: str,
    ) -> int:
        """Determine the pause duration in ms before a segment.

        Priority order:
        1. Scene break: if the segment text starts with a scene break
           marker (``***``, ``---``, ``===``), return scene-break pause.
        2. Speaker change: if the previous and current speakers differ,
           return speaker-change pause.
        3. Same speaker: return same-speaker pause.

        Args:
            prev_speaker: Speaker of the previous segment, or None if
                this is the first segment.
            current_speaker: Speaker of the current segment.
            text: Text content of the current segment.

        Returns:
            Pause duration in milliseconds.
        """
        # Scene break detection takes highest priority
        stripped = text.strip()
        if stripped.startswith(self.SCENE_BREAK_MARKERS):
            return self.pause_scene_break

        # Speaker change
        if prev_speaker is not None and prev_speaker != current_speaker:
            return self.pause_speaker_change

        # Same speaker (or first segment)
        return self.pause_same_speaker

    def stitch(
        self,
        segment_audio: list[tuple[np.ndarray, int] | None],
        segments: list[dict],
        output_path: str,
        format: str = "mp3",
    ) -> str:
        """Concatenate segment audio clips with pauses and export.

        Iterates through segment audio in order, inserting appropriate
        pauses between segments based on speaker changes and scene
        breaks. Skips None entries (failed TTS segments). Exports the
        combined audio to the specified format.

        Args:
            segment_audio: List of (samples, sample_rate) tuples in
                segment order. None entries are skipped.
            segments: List of segment dicts with at least 'speaker'
                and 'text' keys, in the same order as segment_audio.
            output_path: File path for the output audio file.
            format: Output format, either 'mp3' or 'wav' (default 'mp3').

        Returns:
            The output file path.

        Raises:
            ValueError: If segment_audio is empty or contains no valid
                audio segments.
        """
        if not segment_audio:
            raise ValueError(
                "Cannot stitch audio: segment_audio list is empty"
            )

        combined: AudioSegment | None = None
        prev_speaker: str | None = None
        valid_count = 0

        for idx, audio_data in enumerate(segment_audio):
            # Skip None entries (failed TTS segments)
            if audio_data is None:
                logger.warning(
                    "Skipping segment %d: no audio data (TTS failed)", idx
                )
                continue

            samples, sample_rate = audio_data
            segment_info = segments[idx] if idx < len(segments) else {}
            current_speaker = segment_info.get("speaker", "narrator")
            text = segment_info.get("text", "")

            # Convert numpy audio to pydub AudioSegment
            audio_seg = self.numpy_to_audiosegment(samples, sample_rate)

            if combined is None:
                # First valid segment — no pause before it
                combined = audio_seg
            else:
                # Determine and insert pause
                pause_ms = self.get_pause_duration(
                    prev_speaker, current_speaker, text
                )
                pause_seg = AudioSegment.silent(duration=pause_ms)
                combined = combined + pause_seg + audio_seg

            prev_speaker = current_speaker
            valid_count += 1

        if combined is None:
            raise ValueError(
                "Cannot stitch audio: no valid audio segments found "
                "(all entries were None)"
            )

        # Ensure the output directory exists
        output_dir = os.path.dirname(output_path)
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)

        # Export to the requested format
        combined.export(output_path, format=format)
        logger.info(
            "Stitched %d segments into %s (format=%s, duration=%.1fs)",
            valid_count,
            output_path,
            format,
            len(combined) / 1000.0,
        )

        return output_path
