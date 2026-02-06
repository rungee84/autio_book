# Story Narrator — Project Outline

## Overview

**Story Narrator** is a personal-use, lightweight web application that converts web fiction chapters (primarily from Royal Road) into full audiobook-style audio files with distinct character voices. The user uploads chapter text, the system identifies speakers using a local LLM, assigns persistent per-series voices, generates audio via a local TTS engine, and stitches the result into a single downloadable audio file.

---

## Architecture Summary

| Component | Technology | Notes |
|---|---|---|
| Web UI | Flask | Simple upload/review/playback interface |
| Speaker Identification | Ollama (gpt-oss:20b) | Two-pass: roster then segmentation |
| TTS Engine | Kokoro ONNX (82M params) | 21 built-in voices, cross-platform via ONNX |
| Audio Stitching | pydub + ffmpeg | Concatenate segments with configurable pauses |
| Database | SQLite | Series, voice assignments, chapters, segments |
| Output | Single MP3/WAV file | Complete audio generated before playback |

### Cross-Platform GPU Support

This application must run on two machines:

- **NVIDIA RTX 3090** (24GB VRAM) — Kokoro ONNX with CUDA or DirectML
- **AMD RX 9070XT** (RDNA 4) — Kokoro ONNX with DirectML (`pip install onnxruntime-directml`)

Kokoro ONNX uses the ONNX Runtime, which supports DirectML on Windows for any DirectX 12 GPU. This is the key to cross-platform portability. The Ollama model (gpt-oss:20b) runs independently through Ollama's own runtime which handles both NVIDIA and AMD GPUs.

---

## Project Structure

```
story-narrator/
├── app/
│   ├── __init__.py                # Flask app factory
│   ├── config.py                  # Configuration (paths, model settings, defaults)
│   ├── routes.py                  # Flask routes (upload, review, generate, playback)
│   ├── models.py                  # SQLite models and DB helpers
│   ├── speaker_identification.py  # Ollama integration (Pass 1 + Pass 2)
│   ├── voice_manager.py           # Voice assignment, persistence, suggestions
│   ├── tts_engine.py              # Kokoro ONNX wrapper
│   ├── audio_stitcher.py          # Segment concatenation → final audio file
│   ├── validation.py              # Segmentation validation (completeness, ordering)
│   └── templates/
│       ├── base.html              # Shared layout
│       ├── upload.html            # Upload chapter text + select/create series
│       ├── review.html            # Review speakers, assign voices, preview
│       ├── generate.html          # Generation progress
│       └── player.html            # Playback + download final audio
├── output/                        # Generated audio files (per-chapter)
├── data/
│   └── stories.db                 # SQLite database
├── requirements.txt
└── run.py                         # Entry point
```

---

## Database Schema

```sql
-- Series (e.g., "Defiance of the Fall", "Primal Hunter")
CREATE TABLE series (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL UNIQUE,
    narrator_voice_id TEXT NOT NULL DEFAULT 'am_adam',
    inner_monologue_mode TEXT NOT NULL DEFAULT 'narrator',  -- 'narrator' or 'character'
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Voice assignments persist across chapters within a series
CREATE TABLE voice_assignments (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    series_id INTEGER NOT NULL,
    character_name TEXT NOT NULL,
    voice_id TEXT NOT NULL,           -- Kokoro voice ID (e.g., 'af_bella', 'bm_george')
    description TEXT,                 -- LLM-generated description for reference
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (series_id) REFERENCES series(id),
    UNIQUE(series_id, character_name)
);

-- Chapters store raw text and link to generated audio
CREATE TABLE chapters (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    series_id INTEGER NOT NULL,
    title TEXT,
    chapter_number INTEGER,
    raw_text TEXT NOT NULL,
    audio_path TEXT,                  -- Path to generated audio file
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (series_id) REFERENCES series(id)
);

-- Segments are the atomic units of audio generation
CREATE TABLE segments (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    chapter_id INTEGER NOT NULL,
    seq_order INTEGER NOT NULL,       -- Ordering within chapter
    speaker TEXT NOT NULL,            -- 'narrator' or character name
    text TEXT NOT NULL,
    voice_id TEXT NOT NULL,           -- Resolved Kokoro voice ID
    FOREIGN KEY (chapter_id) REFERENCES chapters(id)
);
```

---

## Available Kokoro Voices

Kokoro ONNX v1.0 ships with 21 voices. The voice ID naming convention:

- First letter: accent (`a` = American, `b` = British)
- Second letter: gender (`f` = female, `m` = male)
- Then: `_name`

### Voice Inventory

| Voice ID | Accent | Gender | Suggested Use |
|---|---|---|---|
| `af_bella` | American | Female | Young female characters |
| `af_nicole` | American | Female | Mature female characters |
| `af_sarah` | American | Female | Warm female characters |
| `af_sky` | American | Female | Light/ethereal female characters (elves) |
| `af_heart` | American | Female | Gentle/kind female characters |
| `am_adam` | American | Male | Default narrator, neutral male |
| `am_michael` | American | Male | Authoritative male characters |
| `bf_emma` | British | Female | Refined/noble female characters |
| `bf_isabella` | British | Female | Elegant female characters |
| `bm_george` | British | Male | Deep/gruff male characters (dwarves) |
| `bm_lewis` | British | Male | Scholarly/wise male characters |

> **Note:** The full list of 21 voices should be enumerated from the actual `voices-v1.0.bin` file at build time. The above are the most commonly referenced. The voice suggestion system (see Voice Manager section) will use all available voices.

---

## Core Pipeline

### Step 1: Text Upload (route: `/upload`)

**User flow:**
1. User pastes chapter text into a textarea (or uploads a .txt file)
2. User selects an existing series from a dropdown or creates a new one
3. Optionally enters a chapter title and number
4. Submits → redirected to review page

**Implementation notes:**
- Strip any HTML if the user pastes directly from Royal Road (Royal Road uses fairly clean HTML — a simple regex or `BeautifulSoup` pass to extract text content)
- Store the raw text in the `chapters` table immediately

---

### Step 2: Speaker Identification (module: `speaker_identification.py`)

This uses a **two-pass approach** via Ollama's API to `gpt-oss:20b`.

#### Pass 1 — Speaker Roster

Identify all speaking characters in the chapter. This creates a clean roster before segmentation to prevent hallucinated or inconsistent names.

**Prompt:**

```
You are a text analysis assistant. Read the following chapter and identify
every character who speaks dialogue. Return ONLY a JSON object with no
additional text.

Rules:
- Include only characters who actually speak quoted dialogue
- Use the character's most specific name used in the text
  (prefer "Kael" over "the elf" if both refer to the same character)
- If a character speaks but is never named, assign a descriptive label
  like "Unknown Guard" or "Mysterious Voice"
- Do NOT include the narrator
- If the text contains italicized inner monologue, identify the
  character whose thoughts they are

Return format:
{
  "speakers": [
    {"name": "Kael", "description": "young elven ranger, male"},
    {"name": "Elena", "description": "human mage, female, older"}
  ]
}

Chapter text:
---
{chapter_text}
---
```

**Ollama API call configuration:**
- Model: `gpt-oss:20b`
- Temperature: 0.1 (low creativity, high consistency)
- Format: JSON mode if supported, otherwise parse from response
- Set reasoning level to "low" via system prompt for speed

#### Pass 2 — Text Segmentation

Break the chapter into ordered segments attributed to narrator or a specific speaker.

**Prompt:**

```
You are a text segmentation assistant. Break the following chapter into
ordered segments, where each segment is either narration or a specific
character's dialogue.

Known speakers in this chapter: {speakers_json}

Rules:
- Every word of the original text must appear in exactly one segment.
  Do not skip, summarize, or paraphrase any text.
- Narration segments use speaker "narrator"
- Dialogue segments use the character's name exactly as listed above
- Dialogue tags (e.g., "he said angrily", "she whispered") belong in
  NARRATOR segments, not the dialogue segment
- Preserve the EXACT original text in each segment — do not modify wording
- When dialogue is unattributed, use surrounding context to determine
  the speaker. If truly ambiguous, use "narrator"
- Italicized inner monologue should use speaker "{inner_monologue_speaker}"
  (this will be set to either "narrator" or the POV character's name
  based on series settings)
- Group dialogue like "They all shouted" stays as narrator

Return a JSON array of segments in order:
[
  {"speaker": "narrator", "text": "The tavern fell silent as the door swung open."},
  {"speaker": "Kael", "text": "We need to leave. Now."},
  {"speaker": "narrator", "text": "he whispered, gripping the hilt of his sword."},
  {"speaker": "Elena", "text": "Not without the map."}
]

Chapter text:
---
{chapter_text}
---
```

**Important prompt design decisions:**
- Dialogue tags → narrator voice (mimics real audiobook narration)
- Exact text preservation is the most critical instruction (most likely to be violated)
- Inner monologue handling is configurable per series

#### Long Chapter Handling

Most Royal Road chapters are 2-5K words (~3-7K tokens). gpt-oss:20b has a 128K context window, so input length is rarely a problem. The output (a large JSON array) is more likely to hit limits.

**Strategy:**

```python
def segment_chapter(chapter_text, speakers, series_settings):
    """Attempt full chapter segmentation, fall back to chunking."""

    # Try full chapter in one shot
    result = call_ollama(
        segmentation_prompt(chapter_text, speakers, series_settings)
    )

    if validate_segments(result, chapter_text):
        return result

    # Fall back to chunking at natural break points
    chunks = split_at_scene_breaks(chapter_text, max_chars=8000)
    all_segments = []
    context_tail = ""

    for chunk in chunks:
        prompt = chunked_segmentation_prompt(
            chunk_text=chunk,
            speakers=speakers,
            series_settings=series_settings,
            context=context_tail  # Last ~500 chars of previous chunk
        )
        segments = call_ollama(prompt)
        all_segments.extend(segments)
        context_tail = chunk[-500:]

    return all_segments


def split_at_scene_breaks(text, max_chars=8000):
    """Split text at natural boundaries: scene breaks, double newlines,
    or paragraph boundaries. Prefer scene break markers (***,  ---,  ===)."""

    # Implementation: find all potential break points, prefer scene breaks,
    # then double newlines, then single newlines. Ensure no chunk exceeds
    # max_chars. Each chunk should be a complete narrative unit.
    ...
```

#### Validation (module: `validation.py`)

After segmentation, run programmatic checks:

```python
def validate_segments(segments, original_text):
    """Validate that segmentation is complete and correct."""

    # 1. Completeness — concatenated segment text matches original
    reconstructed = " ".join(seg["text"] for seg in segments)
    original_normalized = normalize_whitespace(original_text)
    reconstructed_normalized = normalize_whitespace(reconstructed)

    if original_normalized != reconstructed_normalized:
        # Try fuzzy match — allow minor whitespace differences
        similarity = fuzzy_ratio(original_normalized, reconstructed_normalized)
        if similarity < 0.95:
            return False

    # 2. Speaker consistency — all speakers are from the known roster + "narrator"
    known_speakers = {s["name"] for s in speakers} | {"narrator"}
    for seg in segments:
        if seg["speaker"] not in known_speakers:
            return False  # Hallucinated speaker name

    # 3. Valid JSON structure
    for seg in segments:
        if "speaker" not in seg or "text" not in seg:
            return False

    return True
```

If validation fails:
1. Retry once with slightly different temperature (0.2 instead of 0.1)
2. If still failing, present the best result in the review UI for manual correction

---

### Step 3: Review & Voice Assignment (route: `/review/<chapter_id>`)

**User flow:**
1. System displays the parsed segments in reading order
2. For each unique speaker:
   - **Existing characters** (already assigned in this series): Show locked voice with option to change
   - **New characters**: Show dropdown of all Kokoro voices with auto-suggestion and preview button
3. Narrator voice shown at top (series default, changeable)
4. User can:
   - Edit segment speaker attribution (fix LLM mistakes)
   - Split or merge segments manually
   - Preview any voice with a sample sentence
   - Adjust the segment list before generation
5. User confirms → voices saved → generation begins

**Voice auto-suggestion logic (module: `voice_manager.py`):**

```python
# Kokoro voice pools by gender
VOICE_POOLS = {
    "male": ["am_adam", "am_michael", "bm_george", "bm_lewis"],
    "female": ["af_bella", "af_nicole", "af_sarah", "af_sky",
               "af_heart", "bf_emma", "bf_isabella"],
}

def suggest_voice(description, already_used_voices):
    """Suggest a Kokoro voice based on the LLM's character description."""

    desc_lower = description.lower()

    # Determine gender from description
    female_indicators = ["she", "her", "woman", "girl", "queen", "princess",
                         "female", "lady", "maiden", "witch", "priestess"]
    if any(w in desc_lower for w in female_indicators):
        pool = VOICE_POOLS["female"]
    else:
        pool = VOICE_POOLS["male"]

    # Prefer voices not already assigned in this series
    available = [v for v in pool if v not in already_used_voices]
    return available[0] if available else pool[0]


def get_or_assign_voices(series_id, speakers):
    """Look up existing assignments, identify new characters."""

    assignments = {}   # {character_name: voice_id}
    new_characters = []

    for speaker in speakers:
        existing = db.query(
            "SELECT voice_id FROM voice_assignments "
            "WHERE series_id = ? AND character_name = ?",
            (series_id, speaker["name"])
        )
        if existing:
            assignments[speaker["name"]] = existing.voice_id
        else:
            new_characters.append(speaker)

    # Narrator always has an assignment (from series table)
    narrator_voice = db.query(
        "SELECT narrator_voice_id FROM series WHERE id = ?", (series_id,)
    )
    assignments["narrator"] = narrator_voice

    return assignments, new_characters
```

**Handling edge cases:**

- **Characters named later:** If chapter 3 has "the hooded stranger" and chapter 5 reveals them as "Marcus," the review UI should support merging: "The hooded stranger is actually Marcus — use Marcus's voice." This creates an alias in the database.
- **One-off characters:** Minor characters who speak once (e.g., "Unknown Merchant") get a voice assignment that persists in case they return, but these can use commonly recycled voices.
- **Group dialogue:** "They all shouted" or "The crowd roared" — these stay as narrator segments.

---

### Step 4: Audio Generation (module: `tts_engine.py`)

**Kokoro ONNX integration:**

```python
from kokoro_onnx import Kokoro
import soundfile as sf

class TTSEngine:
    def __init__(self, model_path="kokoro-v1.0.onnx", voices_path="voices-v1.0.bin"):
        self.kokoro = Kokoro(model_path, voices_path)

    def generate_segment(self, text, voice_id, speed=1.0):
        """Generate audio for a single text segment.
        Returns (samples, sample_rate) tuple."""

        samples, sample_rate = self.kokoro.create(
            text,
            voice=voice_id,
            speed=speed
        )
        return samples, sample_rate

    def generate_chapter(self, segments, progress_callback=None):
        """Generate audio for all segments in a chapter.
        Returns list of (samples, sample_rate) tuples."""

        results = []
        for i, segment in enumerate(segments):
            samples, sr = self.generate_segment(
                segment["text"],
                segment["voice_id"],
                speed=segment.get("speed", 1.0)
            )
            results.append((samples, sr))

            if progress_callback:
                progress_callback(i + 1, len(segments))

        return results
```

**Dependencies:**
```
pip install kokoro-onnx soundfile
```

For NVIDIA: `pip install onnxruntime-gpu`
For AMD (DirectML): `pip install onnxruntime-directml`
For CPU fallback: `pip install onnxruntime`

The `kokoro-onnx` package auto-detects the available ONNX Runtime provider.

---

### Step 5: Audio Stitching (module: `audio_stitcher.py`)

Concatenate all segment audio clips into a single file with appropriate pauses.

```python
from pydub import AudioSegment
import numpy as np
import io

class AudioStitcher:
    # Pause durations in milliseconds
    PAUSE_SAME_SPEAKER = 200       # Brief pause within same speaker
    PAUSE_SPEAKER_CHANGE = 500     # Longer pause on speaker change
    PAUSE_SCENE_BREAK = 1500       # Extended pause for scene breaks

    def stitch(self, segment_audio_list, segments, output_path, format="mp3"):
        """Stitch segment audio clips into a single file.

        Args:
            segment_audio_list: List of (samples_array, sample_rate) tuples
            segments: List of segment dicts with 'speaker' key (for pause logic)
            output_path: Where to save the final file
            format: Output format ('mp3' or 'wav')
        """

        combined = AudioSegment.empty()
        prev_speaker = None

        for i, ((samples, sr), segment) in enumerate(zip(segment_audio_list, segments)):
            # Convert numpy array to AudioSegment
            audio_segment = self._numpy_to_audiosegment(samples, sr)

            # Add appropriate pause
            if i > 0:
                pause_ms = self._get_pause_duration(
                    prev_speaker, segment["speaker"], segment["text"]
                )
                combined += AudioSegment.silent(duration=pause_ms)

            combined += audio_segment
            prev_speaker = segment["speaker"]

        # Export final file
        combined.export(output_path, format=format)
        return output_path

    def _get_pause_duration(self, prev_speaker, current_speaker, text):
        """Determine pause duration based on context."""

        # Scene break detection (common Royal Road markers)
        if text.strip().startswith(("***", "---", "===")):
            return self.PAUSE_SCENE_BREAK

        if prev_speaker != current_speaker:
            return self.PAUSE_SPEAKER_CHANGE

        return self.PAUSE_SAME_SPEAKER

    def _numpy_to_audiosegment(self, samples, sample_rate):
        """Convert numpy float32 array to pydub AudioSegment."""

        # Normalize to int16 range
        samples_int16 = (samples * 32767).astype(np.int16)
        byte_data = samples_int16.tobytes()

        return AudioSegment(
            data=byte_data,
            sample_width=2,       # 16-bit
            frame_rate=sample_rate,
            channels=1            # Mono
        )
```

**Dependencies:**
```
pip install pydub
# Also requires ffmpeg installed on the system for MP3 export
```

---

### Step 6: Playback & Download (route: `/player/<chapter_id>`)

Simple HTML5 audio player serving the generated file, plus a download button.

```html
<audio controls>
  <source src="{{ url_for('static', filename=audio_path) }}" type="audio/mpeg">
</audio>
<a href="{{ url_for('download', chapter_id=chapter.id) }}">Download MP3</a>
```

---

## Flask Routes Summary

| Route | Method | Purpose |
|---|---|---|
| `/` | GET | Home — list series, recent chapters |
| `/upload` | GET/POST | Upload chapter text, select series |
| `/series/new` | POST | Create a new series |
| `/review/<chapter_id>` | GET/POST | Review segments, assign voices |
| `/generate/<chapter_id>` | POST | Trigger audio generation |
| `/status/<chapter_id>` | GET | Poll generation progress (JSON) |
| `/player/<chapter_id>` | GET | Playback page with audio player |
| `/download/<chapter_id>` | GET | Download generated audio file |
| `/series/<series_id>/voices` | GET/POST | Manage voice assignments for a series |
| `/preview-voice` | POST | Generate short audio preview for voice selection |

---

## Configuration (module: `config.py`)

```python
import os

class Config:
    # Paths
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    DATABASE_PATH = os.path.join(BASE_DIR, "..", "data", "stories.db")
    OUTPUT_DIR = os.path.join(BASE_DIR, "..", "output")

    # Kokoro ONNX
    KOKORO_MODEL_PATH = "kokoro-v1.0.onnx"       # Downloaded separately
    KOKORO_VOICES_PATH = "voices-v1.0.bin"        # Downloaded separately
    DEFAULT_SPEECH_SPEED = 1.0

    # Ollama
    OLLAMA_BASE_URL = "http://localhost:11434"
    OLLAMA_MODEL = "gpt-oss:20b"
    OLLAMA_TEMPERATURE = 0.1
    OLLAMA_REASONING_LEVEL = "low"

    # Audio stitching
    PAUSE_SAME_SPEAKER_MS = 200
    PAUSE_SPEAKER_CHANGE_MS = 500
    PAUSE_SCENE_BREAK_MS = 1500
    OUTPUT_FORMAT = "mp3"                          # 'mp3' or 'wav'

    # Chapter processing
    MAX_CHAPTER_CHARS_SINGLE_PASS = 30000          # ~7500 tokens
    CHUNK_SIZE_CHARS = 8000                        # For chunked processing
    VALIDATION_SIMILARITY_THRESHOLD = 0.95
```

---

## Setup & Dependencies

### requirements.txt

```
flask
kokoro-onnx
soundfile
numpy
pydub
requests                  # For Ollama API calls
beautifulsoup4            # For HTML stripping (Royal Road paste)
python-Levenshtein        # For fuzzy text validation (optional)
```

### System Dependencies

```bash
# ffmpeg (required for MP3 export via pydub)
# Windows: download from ffmpeg.org and add to PATH
# Linux: sudo apt install ffmpeg

# Ollama (must be running separately)
# Install from https://ollama.com
ollama pull gpt-oss:20b

# Kokoro ONNX model files (download once)
# Place kokoro-v1.0.onnx and voices-v1.0.bin in project root
# Available from: https://github.com/thewh1teagle/kokoro-onnx

# ONNX Runtime (install ONE of these based on your GPU)
pip install onnxruntime-directml    # AMD GPU (DirectML) or NVIDIA on Windows
pip install onnxruntime-gpu         # NVIDIA GPU (CUDA) on Linux
pip install onnxruntime             # CPU fallback
```

---

## Build Order (Recommended)

### Phase 1: Core Pipeline (Get it working end-to-end)
1. Database setup and models (`models.py`)
2. Ollama speaker identification — Pass 1 only (`speaker_identification.py`)
3. Ollama segmentation — Pass 2 (`speaker_identification.py`)
4. Validation (`validation.py`)
5. Kokoro ONNX wrapper (`tts_engine.py`)
6. Audio stitcher (`audio_stitcher.py`)
7. Minimal Flask routes — upload, generate, playback (`routes.py`)
8. **Milestone: paste text → get audio file**

### Phase 2: Voice Management
9. Voice assignment persistence (`voice_manager.py`)
10. Review UI with voice dropdowns and preview (`review.html`)
11. Series management (create, list, manage voices)
12. **Milestone: consistent character voices across chapters**

### Phase 3: Polish
13. Progress indicator during generation
14. Manual segment editing in review UI (fix LLM mistakes)
15. Long chapter chunking with context carryover
16. HTML stripping for Royal Road paste
17. Character alias/merge support
18. Inner monologue mode toggle per series
19. Speed control per voice/character
20. **Milestone: smooth daily-use tool**

---

## Edge Cases & Known Challenges

### Speaker Identification
- **Unattributed dialogue:** The LLM must infer from context. When truly ambiguous, default to narrator.
- **Characters named later:** "The hooded stranger" in Ch.3 revealed as "Marcus" in Ch.5. Support alias merging in the review UI.
- **Inner monologue:** Often italicized, no quotes. Configurable per-series: read as narrator or as the POV character's voice.
- **Group dialogue:** "They all shouted" — stays as narrator.
- **Non-English names:** Royal Road fantasy uses invented names liberally. The LLM handles this well; Kokoro may mispronounce them but this is acceptable for personal use.
- **System/game messages:** LitRPG fiction has system messages like "[Level Up!]" or status screens. These should be narrator segments.

### Text Processing
- **Royal Road formatting:** Chapters may contain HTML (bold, italic, links). Strip to plain text but preserve italics as a signal for inner monologue detection.
- **Scene breaks:** Common markers (`***`, `---`, `===`, extra blank lines). Detect these for pause insertion during stitching.
- **Very short segments:** A segment like "Yes." should still generate cleanly. Kokoro handles short text well.

### Audio
- **Voice consistency:** Same voice ID + same text should produce similar (not identical) audio. This is fine — slight variation sounds natural.
- **Chapter length:** A typical 3000-word chapter with ~50-100 segments might take 30-90 seconds to generate on GPU. CPU will be significantly slower (5-10 minutes).
- **File size:** Expect ~1MB per minute of audio at reasonable MP3 bitrate. A 20-minute chapter ≈ 20MB.
