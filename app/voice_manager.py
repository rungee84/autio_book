"""Voice manager for Story Narrator.

Assigns, persists, and suggests Kokoro voice IDs for characters within a
series.  Voices are organised into male and female pools, and the manager
picks from the correct pool based on gender indicators found in a
character's description.

Requirements: 5.1, 5.2, 5.3, 5.4, 5.5
"""

from __future__ import annotations

VOICE_POOLS: dict[str, list[str]] = {
    "male": ["am_adam", "am_michael", "bm_george", "bm_lewis"],
    "female": [
        "af_bella",
        "af_nicole",
        "af_sarah",
        "af_sky",
        "af_heart",
        "bf_emma",
        "bf_isabella",
    ],
}

FEMALE_INDICATORS: list[str] = [
    "she",
    "her",
    "woman",
    "girl",
    "queen",
    "princess",
    "female",
    "lady",
    "maiden",
    "witch",
    "priestess",
]


class VoiceManager:
    """Manage Kokoro voice assignments for characters in a series."""

    def __init__(self, db):
        """Initialise with a Database instance.

        Parameters
        ----------
        db : app.models.Database
            The database used to persist and retrieve voice assignments.
        """
        self.db = db

    # ── Public API ─────────────────────────────────────────────────────

    def get_or_assign_voices(
        self, series_id: int, roster: list[dict]
    ) -> tuple[dict, list[dict]]:
        """Look up existing assignments and suggest voices for new characters.

        Parameters
        ----------
        series_id : int
            The series to scope voice assignments to.
        roster : list[dict]
            List of ``{"name": str, "description": str}`` dicts from the
            speaker identification pass.

        Returns
        -------
        tuple[dict, list[dict]]
            A two-element tuple:
            * ``assignments`` – ``{character_name: voice_id}`` for *all*
              characters in the roster (both existing and newly suggested).
            * ``new_characters`` – list of roster dicts for characters that
              did **not** already have a voice assignment.
        """
        existing = self.db.get_voice_assignments(series_id)
        assignments: dict[str, str] = dict(existing)
        new_characters: list[dict] = []
        already_used: set[str] = set(existing.values())

        for character in roster:
            name = character["name"]
            if name in assignments:
                # Requirement 5.2 – reuse existing voice
                continue

            description = character.get("description", "")
            voice_id = self.suggest_voice(description, already_used)
            assignments[name] = voice_id
            already_used.add(voice_id)
            new_characters.append(character)

        return assignments, new_characters

    def suggest_voice(self, description: str, already_used: set[str]) -> str:
        """Suggest a Kokoro voice ID based on gender indicators.

        The method inspects *description* for female indicator words.  If
        any are found the female pool is used; otherwise the male pool.

        Within the chosen pool the first voice **not** in *already_used* is
        returned.  If every voice in the pool is already used the first
        voice in the pool is returned (Requirement 5.5).

        Parameters
        ----------
        description : str
            Free-text character description (e.g. "a young woman with
            red hair").
        already_used : set[str]
            Voice IDs that are already assigned in the current series.

        Returns
        -------
        str
            A Kokoro voice ID from the appropriate gender pool.
        """
        pool = self._pick_pool(description)

        for voice_id in pool:
            if voice_id not in already_used:
                return voice_id

        # All voices exhausted – fall back to first in pool (Req 5.5)
        return pool[0]

    def save_assignments(
        self, series_id: int, assignments: dict[str, str]
    ) -> None:
        """Persist voice assignments to the database.

        Parameters
        ----------
        series_id : int
            The series to save assignments for.
        assignments : dict[str, str]
            ``{character_name: voice_id}`` mapping to persist.
        """
        for character_name, voice_id in assignments.items():
            self.db.save_voice_assignment(series_id, character_name, voice_id)

    def get_narrator_voice(self, series_id: int) -> str:
        """Return the narrator voice ID configured for a series.

        Falls back to ``"am_adam"`` if the series is not found.

        Parameters
        ----------
        series_id : int
            The series to look up.

        Returns
        -------
        str
            The Kokoro voice ID used for narrator segments.
        """
        series = self.db.get_series(series_id)
        if series is None:
            return "am_adam"
        return series["narrator_voice_id"]

    # ── Internal helpers ───────────────────────────────────────────────

    def _pick_pool(self, description: str) -> list[str]:
        """Return the voice pool matching the gender detected in *description*.

        If any female indicator word appears in the lowercased description
        the female pool is returned; otherwise the male pool.
        """
        desc_lower = description.lower()
        for indicator in FEMALE_INDICATORS:
            if indicator in desc_lower:
                return VOICE_POOLS["female"]
        return VOICE_POOLS["male"]
