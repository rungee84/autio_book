"""Segmentation validation module for Story Narrator.

Provides the SegmentationValidator class that checks segmentation
completeness, speaker consistency, and structural correctness.
"""

import re
from dataclasses import dataclass

import Levenshtein


@dataclass
class ValidationResult:
    """Result of running all validation checks on a segmentation."""

    is_valid: bool
    completeness_ok: bool
    unknown_speakers: list[str]
    structural_issues: list[str]
    similarity_score: float | None


class SegmentationValidator:
    """Validates segmentation output against the original text and roster.

    Checks completeness (text coverage), speaker consistency (all speakers
    known), and structural correctness (required fields present).
    """

    def __init__(self, similarity_threshold: float = 0.95):
        self.similarity_threshold = similarity_threshold

    def normalize_whitespace(self, text: str) -> str:
        """Collapse all whitespace sequences to single spaces and strip.

        Handles spaces, tabs, newlines, and any other Unicode whitespace.
        """
        return re.sub(r"\s+", " ", text).strip()

    def check_completeness(
        self, segments: list[dict], original_text: str
    ) -> tuple[bool, float]:
        """Verify concatenated segment text matches original after normalization.

        Returns a tuple of (is_complete, similarity_score).
        If the normalized texts are exactly equal, similarity is 1.0.
        Otherwise computes the Levenshtein ratio and compares against
        the configured threshold.
        """
        concatenated = " ".join(seg.get("text", "") for seg in segments)
        normalized_concat = self.normalize_whitespace(concatenated)
        normalized_original = self.normalize_whitespace(original_text)

        if normalized_concat == normalized_original:
            return True, 1.0

        similarity = Levenshtein.ratio(normalized_concat, normalized_original)
        return similarity >= self.similarity_threshold, similarity

    def check_speaker_consistency(
        self, segments: list[dict], roster: list[dict]
    ) -> list[str]:
        """Return list of unknown speakers found in segments.

        A speaker is considered known if it matches (case-insensitive)
        any name in the roster or is "narrator".
        """
        known_names = {
            speaker["name"].lower() for speaker in roster if "name" in speaker
        }
        known_names.add("narrator")

        unknown = []
        seen = set()
        for seg in segments:
            speaker = seg.get("speaker", "")
            speaker_lower = speaker.lower()
            if speaker_lower not in known_names and speaker_lower not in seen:
                unknown.append(speaker)
                seen.add(speaker_lower)

        return unknown

    def check_structure(self, segments: list[dict]) -> list[str]:
        """Verify each segment has 'speaker' and 'text' fields.

        Returns a list of issue descriptions for segments with missing fields.
        """
        issues = []
        for i, seg in enumerate(segments):
            missing = []
            if "speaker" not in seg:
                missing.append("speaker")
            if "text" not in seg:
                missing.append("text")
            if missing:
                fields = " and ".join(missing)
                issues.append(
                    f"Segment {i} is missing required field(s): {fields}"
                )
        return issues

    def validate(
        self,
        segments: list[dict],
        original_text: str,
        roster: list[dict],
    ) -> ValidationResult:
        """Run all validation checks and return a ValidationResult.

        Runs structural checks, completeness check, and speaker consistency
        check. The result is valid only if all checks pass.
        """
        structural_issues = self.check_structure(segments)
        completeness_ok, similarity_score = self.check_completeness(
            segments, original_text
        )
        unknown_speakers = self.check_speaker_consistency(segments, roster)

        is_valid = (
            completeness_ok
            and len(unknown_speakers) == 0
            and len(structural_issues) == 0
        )

        return ValidationResult(
            is_valid=is_valid,
            completeness_ok=completeness_ok,
            unknown_speakers=unknown_speakers,
            structural_issues=structural_issues,
            similarity_score=similarity_score,
        )
