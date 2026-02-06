# Implementation Plan: Story Narrator

## Overview

Build the Story Narrator application following the three-phase approach from the project outline: Core Pipeline first (end-to-end text-to-audio), then Voice Management (persistence and review UI), then Polish (progress, editing, chunking, HTML stripping). Each task builds incrementally on the previous, with no orphaned code.

## Tasks

- [x] 1. Project scaffolding and configuration
  - [x] 1.1 Create the project directory structure (`app/`, `app/templates/`, `data/`, `output/`) and `run.py` entry point
    - Create `app/__init__.py` with Flask app factory
    - Create `app/config.py` with the Config dataclass (all paths, Ollama settings, TTS settings, audio stitching settings, chapter processing settings)
    - Create `run.py` that calls the app factory and runs Flask in debug mode
    - Create `requirements.txt` with all dependencies (flask, kokoro-onnx, soundfile, numpy, pydub, requests, beautifulsoup4, python-Levenshtein)
    - _Requirements: 10.1 (config defaults for narrator voice, inner monologue mode)_

- [x] 2. Database layer
  - [x] 2.1 Implement `app/models.py` with the Database class
    - Implement `init_db()` to create all four tables (series, voice_assignments, chapters, segments) with the exact schema from the design
    - Implement `create_series()`, `get_series()`, `list_series()`
    - Implement `create_chapter()`, `get_chapter()`
    - Implement `save_segments()`, `get_segments()` (with seq_order ordering)
    - Implement `save_voice_assignment()` using INSERT OR REPLACE for upsert behavior
    - Implement `get_voice_assignments()` returning `{character_name: voice_id}` dict
    - Implement `update_chapter_audio_path()` and `update_series_settings()`
    - Wire `init_db()` into the Flask app factory so the database is created on first run
    - _Requirements: 11.1, 11.2, 11.3, 10.1, 10.3, 10.4_

- [x] 3. Checkpoint — Verify database layer
  - Ensure the app starts, database is created with all tables, and basic CRUD operations work. Ask the user if questions arise.

- [x] 4. Speaker identification module
  - [x] 4.1 Implement `app/speaker_identification.py` with the SpeakerIdentifier class
    - Implement `_call_ollama()` to send prompts to the Ollama API via `requests` and parse JSON responses, with timeout handling
    - Implement `extract_roster()` (Pass 1) using the roster extraction prompt from the project outline, returning `[{name, description}]`
    - Implement `_segment_single_pass()` (Pass 2) using the segmentation prompt from the project outline, returning `[{speaker, text}]`
    - Implement `_split_at_scene_breaks()` to split text at scene break markers (`***`, `---`, `===`), double newlines, or paragraph boundaries, respecting max_chars
    - Implement `_segment_chunked()` for long chapters: split text, process each chunk with 500-char context carryover, combine results
    - Implement `segment_chapter()` as the public method that tries single-pass first, falls back to chunked if text exceeds `max_single_pass_chars`
    - Handle invalid JSON responses with retry at temperature 0.2
    - _Requirements: 2.1, 2.2, 2.3, 2.4, 3.1, 3.2, 3.3, 3.4, 12.1, 12.2, 12.3, 12.4_

- [x] 5. Validation module
  - [x] 5.1 Implement `app/validation.py` with the SegmentationValidator class
    - Implement `normalize_whitespace()` to collapse all whitespace to single spaces and strip
    - Implement `check_completeness()` comparing normalized concatenated segment text to normalized original text, using fuzzy ratio with configurable threshold
    - Implement `check_speaker_consistency()` returning list of unknown speakers not in roster or "narrator"
    - Implement `check_structure()` verifying each segment has "speaker" and "text" fields
    - Implement `validate()` running all checks and returning a `ValidationResult` dataclass
    - _Requirements: 4.1, 4.2, 4.3, 4.5_

- [x] 6. Voice manager module
  - [x] 6.1 Implement `app/voice_manager.py` with the VoiceManager class
    - Define `VOICE_POOLS` dict with male and female voice ID lists
    - Define `FEMALE_INDICATORS` list for gender detection
    - Implement `suggest_voice()` that picks from the correct gender pool, preferring unused voices, falling back to first in pool when exhausted
    - Implement `get_or_assign_voices()` that looks up existing assignments and suggests voices for new characters
    - Implement `save_assignments()` and `get_narrator_voice()`
    - _Requirements: 5.1, 5.2, 5.3, 5.4, 5.5_

- [x] 7. TTS engine module
  - [x] 7.1 Implement `app/tts_engine.py` with the TTSEngine class
    - Implement `__init__()` to load Kokoro ONNX model and voices
    - Implement `generate_segment()` returning `(samples_float32, sample_rate)` tuple
    - Implement `generate_chapter()` iterating segments with progress callback, logging and skipping on per-segment errors
    - Implement `generate_preview()` for short voice preview clips
    - _Requirements: 7.1, 7.2, 7.3, 7.4_

- [x] 8. Audio stitcher module
  - [x] 8.1 Implement `app/audio_stitcher.py` with the AudioStitcher class
    - Implement `numpy_to_audiosegment()` converting float32 arrays to 16-bit PCM pydub AudioSegments
    - Implement `get_pause_duration()` with scene break detection (priority), speaker change, and same-speaker pause logic
    - Implement `stitch()` concatenating audio segments with pauses and exporting to MP3/WAV via pydub
    - _Requirements: 8.1, 8.2, 8.3, 8.4, 8.5, 8.6_

- [x] 9. Checkpoint — Verify core processing modules
  - Ensure all processing modules (speaker_identification, validation, voice_manager, tts_engine, audio_stitcher) are importable and have no syntax errors. Ask the user if questions arise.

- [x] 10. Flask routes — Core pipeline
  - [x] 10.1 Implement upload route (`/upload` GET/POST and `/series/new` POST)
    - GET: Render upload form with series dropdown and text area / file upload
    - POST: Strip HTML if needed (BeautifulSoup), extract .txt file contents, validate non-empty text, store chapter in DB, redirect to review
    - `/series/new`: Create series with name and defaults, redirect back to upload
    - _Requirements: 1.1, 1.2, 1.3, 1.4, 1.5_
  - [x] 10.2 Implement review route (`/review/<chapter_id>` GET/POST)
    - GET: Run speaker identification (Pass 1 + Pass 2), validate, resolve voices, render review page with segments and voice dropdowns
    - POST: Save updated segment attributions and voice assignments, redirect to generate
    - _Requirements: 6.1, 6.2, 6.3, 6.5_
  - [x] 10.3 Implement generation and playback routes
    - `/generate/<chapter_id>` POST: Trigger TTS generation for all segments, stitch audio, save audio path to DB, redirect to player
    - `/status/<chapter_id>` GET: Return JSON with current/total segment progress
    - `/player/<chapter_id>` GET: Render HTML5 audio player with download link, or "not generated" message
    - `/download/<chapter_id>` GET: Serve audio file as downloadable attachment
    - _Requirements: 7.1, 7.3, 8.1, 8.5, 9.1, 9.2, 9.3_
  - [x] 10.4 Implement home route (`/` GET)
    - List all series with links to voice management
    - List recent chapters with links to player/review
    - _Requirements: 10.2_

- [x] 11. HTML templates — Core UI
  - [x] 11.1 Create `app/templates/base.html` with shared layout (nav, content block, basic CSS)
  - [x] 11.2 Create `app/templates/upload.html` with text area, file upload input, series dropdown, new series form, chapter title/number fields
    - _Requirements: 1.1, 1.3, 1.5_
  - [x] 11.3 Create `app/templates/review.html` with segment list (speaker, text), voice dropdowns per character, preview button, confirm button
    - _Requirements: 6.1, 6.2, 6.3, 6.4_
  - [x] 11.4 Create `app/templates/generate.html` with progress indicator (polls `/status/<chapter_id>`)
    - _Requirements: 7.3_
  - [x] 11.5 Create `app/templates/player.html` with HTML5 audio player and download link
    - _Requirements: 9.1, 9.2, 9.3_

- [x] 12. Checkpoint — End-to-end core pipeline
  - Ensure the full pipeline works: upload text → speaker identification → review → generate audio → playback/download. Ask the user if questions arise.

- [x] 13. Voice management routes and UI
  - [x] 13.1 Implement `/series/<series_id>/voices` GET/POST route
    - GET: Display all voice assignments for the series with change dropdowns
    - POST: Update voice assignments and series settings (narrator voice, inner monologue mode)
    - _Requirements: 10.2, 10.3_
  - [x] 13.2 Implement `/preview-voice` POST route
    - Accept voice_id and sample text, generate preview audio via TTS_Engine, return audio data
    - _Requirements: 6.4_
  - [x] 13.3 Create `app/templates/voices.html` for series voice management page
    - Display character → voice mappings with dropdowns and preview buttons
    - Include narrator voice and inner monologue mode settings
    - _Requirements: 10.2, 10.3_

- [x] 14. Checkpoint — Voice management complete
  - Ensure voice assignments persist across chapters within a series, and the voice management page works correctly. Ask the user if questions arise.

- [x] 15. Polish and edge cases
  - [ ] 15.1 Add HTML stripping utility using BeautifulSoup
    - Strip all HTML tags except preserve italics markers (`<em>`, `<i>`) for inner monologue detection
    - Wire into the upload route for pasted content
    - _Requirements: 1.2_
  - [x] 15.2 Add progress indicator to generation page
    - JavaScript polling of `/status/<chapter_id>` endpoint
    - Display progress bar or segment counter
    - _Requirements: 7.3_
  - [x] 15.3 Add segment editing in review UI
    - Allow splitting and merging segments
    - Allow editing segment text
    - _Requirements: 6.2_

- [x] 16. Final checkpoint
  - Ensure all features work end-to-end, error handling is in place, and the application is ready for daily use. Ask the user if questions arise.

## Notes

- All tasks reference specific requirements for traceability
- Checkpoints ensure incremental validation at key milestones
- The build order follows the project outline's three phases: Core Pipeline → Voice Management → Polish
- No automated tests — testing is manual by running the app and acting as the user
