"""Tests for the VoiceManager class in app/voice_manager.py."""

import os
import tempfile

import pytest

from app.models import Database
from app.voice_manager import (
    FEMALE_INDICATORS,
    VOICE_POOLS,
    VoiceManager,
)


@pytest.fixture
def db():
    """Create a temporary database for each test."""
    fd, path = tempfile.mkstemp(suffix=".db")
    os.close(fd)
    database = Database(path)
    database.init_db()
    yield database
    os.unlink(path)


@pytest.fixture
def vm(db: Database) -> VoiceManager:
    """Create a VoiceManager backed by a temporary database."""
    return VoiceManager(db)


# ── VOICE_POOLS and FEMALE_INDICATORS constants ───────────────────────


class TestConstants:
    def test_voice_pools_has_male_and_female(self):
        assert "male" in VOICE_POOLS
        assert "female" in VOICE_POOLS

    def test_voice_pools_non_empty(self):
        assert len(VOICE_POOLS["male"]) > 0
        assert len(VOICE_POOLS["female"]) > 0

    def test_voice_pools_no_overlap(self):
        male_set = set(VOICE_POOLS["male"])
        female_set = set(VOICE_POOLS["female"])
        assert male_set.isdisjoint(female_set)

    def test_female_indicators_non_empty(self):
        assert len(FEMALE_INDICATORS) > 0


# ── suggest_voice ──────────────────────────────────────────────────────


class TestSuggestVoice:
    def test_female_description_returns_female_voice(self, vm: VoiceManager):
        voice = vm.suggest_voice("A young woman with red hair", set())
        assert voice in VOICE_POOLS["female"]

    def test_male_description_returns_male_voice(self, vm: VoiceManager):
        voice = vm.suggest_voice("A tall man with a deep voice", set())
        assert voice in VOICE_POOLS["male"]

    def test_empty_description_returns_male_voice(self, vm: VoiceManager):
        voice = vm.suggest_voice("", set())
        assert voice in VOICE_POOLS["male"]

    def test_prefers_unused_voice(self, vm: VoiceManager):
        first_male = VOICE_POOLS["male"][0]
        voice = vm.suggest_voice("A warrior", {first_male})
        assert voice in VOICE_POOLS["male"]
        assert voice != first_male

    def test_exhausted_pool_falls_back_to_first(self, vm: VoiceManager):
        all_male = set(VOICE_POOLS["male"])
        voice = vm.suggest_voice("A warrior", all_male)
        assert voice == VOICE_POOLS["male"][0]

    def test_exhausted_female_pool_falls_back_to_first(self, vm: VoiceManager):
        all_female = set(VOICE_POOLS["female"])
        voice = vm.suggest_voice("A queen", all_female)
        assert voice == VOICE_POOLS["female"][0]

    def test_case_insensitive_gender_detection(self, vm: VoiceManager):
        voice = vm.suggest_voice("A PRINCESS of the realm", set())
        assert voice in VOICE_POOLS["female"]

    def test_each_female_indicator_detected(self, vm: VoiceManager):
        for indicator in FEMALE_INDICATORS:
            voice = vm.suggest_voice(f"A {indicator} character", set())
            assert voice in VOICE_POOLS["female"], (
                f"Indicator '{indicator}' was not detected"
            )

    def test_returns_first_available_in_order(self, vm: VoiceManager):
        """With no voices used, should return the first voice in the pool."""
        voice = vm.suggest_voice("A soldier", set())
        assert voice == VOICE_POOLS["male"][0]

    def test_skips_used_voices_in_order(self, vm: VoiceManager):
        used = {VOICE_POOLS["male"][0], VOICE_POOLS["male"][1]}
        voice = vm.suggest_voice("A soldier", used)
        assert voice == VOICE_POOLS["male"][2]


# ── get_or_assign_voices ───────────────────────────────────────────────


class TestGetOrAssignVoices:
    def test_new_characters_get_suggested_voices(self, vm: VoiceManager, db: Database):
        sid = db.create_series("S")
        roster = [
            {"name": "Alice", "description": "A young woman"},
            {"name": "Bob", "description": "A tall man"},
        ]
        assignments, new_chars = vm.get_or_assign_voices(sid, roster)
        assert "Alice" in assignments
        assert "Bob" in assignments
        assert assignments["Alice"] in VOICE_POOLS["female"]
        assert assignments["Bob"] in VOICE_POOLS["male"]
        assert len(new_chars) == 2

    def test_existing_characters_reuse_voice(self, vm: VoiceManager, db: Database):
        sid = db.create_series("S")
        db.save_voice_assignment(sid, "Alice", "af_nicole")
        roster = [
            {"name": "Alice", "description": "A young woman"},
            {"name": "Bob", "description": "A tall man"},
        ]
        assignments, new_chars = vm.get_or_assign_voices(sid, roster)
        assert assignments["Alice"] == "af_nicole"
        assert len(new_chars) == 1
        assert new_chars[0]["name"] == "Bob"

    def test_empty_roster(self, vm: VoiceManager, db: Database):
        sid = db.create_series("S")
        assignments, new_chars = vm.get_or_assign_voices(sid, [])
        assert assignments == {}
        assert new_chars == []

    def test_all_existing_characters(self, vm: VoiceManager, db: Database):
        sid = db.create_series("S")
        db.save_voice_assignment(sid, "Alice", "af_bella")
        db.save_voice_assignment(sid, "Bob", "am_adam")
        roster = [
            {"name": "Alice", "description": "A young woman"},
            {"name": "Bob", "description": "A tall man"},
        ]
        assignments, new_chars = vm.get_or_assign_voices(sid, roster)
        assert assignments == {"Alice": "af_bella", "Bob": "am_adam"}
        assert new_chars == []

    def test_new_characters_avoid_existing_voices(self, vm: VoiceManager, db: Database):
        sid = db.create_series("S")
        db.save_voice_assignment(sid, "Alice", "am_adam")
        roster = [
            {"name": "Alice", "description": "A young woman"},
            {"name": "Bob", "description": "A tall man"},
        ]
        assignments, new_chars = vm.get_or_assign_voices(sid, roster)
        # Bob should get a male voice that isn't am_adam (already used by Alice)
        assert assignments["Bob"] in VOICE_POOLS["male"]
        assert assignments["Bob"] != "am_adam"

    def test_multiple_new_characters_get_different_voices(
        self, vm: VoiceManager, db: Database
    ):
        sid = db.create_series("S")
        roster = [
            {"name": "Guard 1", "description": "A male guard"},
            {"name": "Guard 2", "description": "A male soldier"},
            {"name": "Guard 3", "description": "A male warrior"},
        ]
        assignments, new_chars = vm.get_or_assign_voices(sid, roster)
        voices = [assignments["Guard 1"], assignments["Guard 2"], assignments["Guard 3"]]
        # All should be male voices
        for v in voices:
            assert v in VOICE_POOLS["male"]
        # All should be different (we have 4 male voices, 3 characters)
        assert len(set(voices)) == 3


# ── save_assignments ───────────────────────────────────────────────────


class TestSaveAssignments:
    def test_persists_assignments(self, vm: VoiceManager, db: Database):
        sid = db.create_series("S")
        vm.save_assignments(sid, {"Alice": "af_bella", "Bob": "am_adam"})
        stored = db.get_voice_assignments(sid)
        assert stored == {"Alice": "af_bella", "Bob": "am_adam"}

    def test_empty_assignments(self, vm: VoiceManager, db: Database):
        sid = db.create_series("S")
        vm.save_assignments(sid, {})
        stored = db.get_voice_assignments(sid)
        assert stored == {}

    def test_overwrites_existing(self, vm: VoiceManager, db: Database):
        sid = db.create_series("S")
        vm.save_assignments(sid, {"Alice": "af_bella"})
        vm.save_assignments(sid, {"Alice": "af_nicole"})
        stored = db.get_voice_assignments(sid)
        assert stored["Alice"] == "af_nicole"


# ── get_narrator_voice ─────────────────────────────────────────────────


class TestGetNarratorVoice:
    def test_returns_default_narrator_voice(self, vm: VoiceManager, db: Database):
        sid = db.create_series("S")
        assert vm.get_narrator_voice(sid) == "am_adam"

    def test_returns_custom_narrator_voice(self, vm: VoiceManager, db: Database):
        sid = db.create_series("S", narrator_voice_id="af_bella")
        assert vm.get_narrator_voice(sid) == "af_bella"

    def test_returns_fallback_for_missing_series(self, vm: VoiceManager):
        assert vm.get_narrator_voice(9999) == "am_adam"
