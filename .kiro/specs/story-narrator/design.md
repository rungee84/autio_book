# Design Document: Story Narrator

## Overview

Story Narrator is a locally-hosted Flask web application that transforms web fiction chapter text into multi-voice audiobook-style audio files. The system uses a pipeline architecture: text is uploaded, speakers are identified via a local LLM (Ollama), voices are assigned from a fixed set of Kokoro ONNX voices, audio is generated per-segment, and segments are stitched into a single downloadable file.

The design prioritizes simplicity (single-user, local-only), correctness (validated segmentation with round-trip guarantees), and cross-platform GPU support (NVIDIA CUDA and AMD DirectML via ONNX Runtime).

Reference: [story-narrator-project-outline.md](../../../story-narrator-project-outline.md)

## Architecture

The system follows a linear pipeline architecture with a Flask web layer orchestrating the flow:

```mermaid
flowchart LR
    A[Upload Text] --> B[Speaker ID\nPass 1: Roster]
    B --> C[Speaker ID\nPass 2: Segmentation]
    C --> D[Validation]
    D --> E[Review UI\n+ Voice Assignment]
    E --> F[TTS Generation\nKokoro ONNX]
    F --> G[Audio Stitching\npydub + ffmpeg]
    G --> H[Playback\n+ Download]
```

```mermaid
graph TB
    subgraph "Web Layer (Flask)"
        Routes[routes.py]
        Templates[HTML Templates]
    end

    subgraph "Processing Layer"
        SI[speaker_identification.py]
        VM[voice_manager.py]
        VAL[validation.py]
        TTS[tts_engine.py]
        AS[audio_stitcher.py]
    end

    subgraph "Data Layer"
        Models[models.py]
        DB[(SQLite)]
        Config[config.py]
    end

    subgraph "External"
        Ollama[Ollama API\ngpt-oss:20b]
        Kokoro[Kokoro ONNX\nv1.0]
        FFmpeg[ffmpeg]
    end

    Routes --> SI
    Routes --> VM
    Routes --> TTS
    Routes --> AS
    Routes --> Models
    SI --> Ollama
    TTS --> Kokoro
    AS --> FFmpeg
    Models --> DB
    Routes --> Templates
    VM --> Models
    VAL --> SI
```

### Key Design Decisions

1. **Two-pass speaker identification**: Pass 1 extracts a clean roster to anchor Pass 2's segmentation, preventing hallucinated or inconsistent character names.
2. **Validation before review**: Programmatic validation catches segmentation errors before the user sees them, reducing manual correction.
3. **Voice persistence at series level**: Voice assignments are scoped to a series, so the same character sounds consistent across chapters.
4. **Synchronous generation**: Audio generation runs synchronously per request. For a single-user local app, this is simpler than async task queues. Progress is tracked via a status endpoint polled by the client.
5. **pydub for stitching**: pydub provides a simple API for concatenation and format conversion, delegating to ffmpeg for encoding.

## Components and Interfaces

### 1. Flask Routes (`routes.py`)

The web layer exposes these endpoints:

| Route | Method | Description |
|---|---|---|
| `/` | GET | Home page — list series and recent chapters |
| `/upload` | GET/POST | Upload chapter text, select/create series |
| `/series/new` | POST | Create a new series |
| `/review/<chapter_id>` | GET/POST | Review segments, assign voices, edit attributions |
| `/generate/<chapter_id>` | POST | Trigger audio generation pipeline |
| `/status/<chapter_id>` | GET | JSON endpoint for generation progress |
| `/player/<chapter_id>` | GET | Audio playback page |
| `/download/<chapter_id>` | GET | Serve audio file as download |
| `/series/<series_id>/voices` | GET/POST | Manage voice assignments for a series |
| `/preview-voice` | POST | Generate short TTS preview clip |

The upload route handles HTML stripping (via BeautifulSoup) and .txt file extraction before storing raw text.

### 2. Speaker Identification (`speaker_identification.py`)

```python
class SpeakerIdentifier:
    def __init__(self, ollama_base_url: str, model: str, temperature: float):
        ...

    def extract_roster(self, chapter_text: str) -> list[dict]:
        """Pass 1: Extract speaker roster from chapter text.
        Returns list of {"name": str, "description": str} dicts."""
        ...

    def segment_chapter(self, chapter_text: str, roster: list[dict],
                        inner_monologue_mode: str,
                        max_single_pass_chars: int) -> list[dict]:
        """Pass 2: Segment chapter into ordered speaker-attributed segments.
        Returns list of {"speaker": str, "text": str} dicts.
        Falls back to chunked processing for long chapters."""
        ...

    def _segment_single_pass(self, chapter_text: str, roster: list[dict],
                              inner_monologue_mode: str) -> list[dict]:
        """Segment a chapter in a single Ollama call."""
        ...

    def _segment_chunked(self, chapter_text: str, roster: list[dict],
                          inner_monologue_mode: str,
                          chunk_size: int) -> list[dict]:
        """Segment a long chapter by splitting at natural breaks
        and processing chunks with context carryover."""
        ...

    def _split_at_scene_breaks(self, text: str, max_chars: int) -> list[str]:
        """Split text at scene breaks, double newlines, or paragraph
        boundaries. No chunk exceeds max_chars."""
        ...

    def _call_ollama(self, prompt: str, temperature: float) -> dict:
        """Send prompt to Ollama API and parse JSON response."""
        ...
```

### 3. Validation (`validation.py`)

```python
class SegmentationValidator:
    def __init__(self, similarity_threshold: float = 0.95):
        ...

    def validate(self, segments: list[dict], original_text: str,
                 roster: list[dict]) -> ValidationResult:
        """Run all validation checks. Returns a ValidationResult
        with pass/fail status and list of issues."""
        ...

    def check_completeness(self, segments: list[dict],
                           original_text: str) -> bool:
        """Verify concatenated segment text matches original
        after whitespace normalization."""
        ...

    def check_speaker_consistency(self, segments: list[dict],
                                   roster: list[dict]) -> list[str]:
        """Return list of unknown speakers found in segments."""
        ...

    def check_structure(self, segments: list[dict]) -> list[str]:
        """Verify each segment has 'speaker' and 'text' fields."""
        ...

    def normalize_whitespace(self, text: str) -> str:
        """Collapse all whitespace sequences to single spaces and strip."""
        ...
```

```python
@dataclass
class ValidationResult:
    is_valid: bool
    completeness_ok: bool
    unknown_speakers: list[str]
    structural_issues: list[str]
    similarity_score: float | None
```

### 4. Voice Manager (`voice_manager.py`)

```python
VOICE_POOLS = {
    "male": ["am_adam", "am_michael", "bm_george", "bm_lewis"],
    "female": ["af_bella", "af_nicole", "af_sarah", "af_sky",
               "af_heart", "bf_emma", "bf_isabella"],
}

FEMALE_INDICATORS = ["she", "her", "woman", "girl", "queen", "princess",
                     "female", "lady", "maiden", "witch", "priestess"]

class VoiceManager:
    def __init__(self, db):
        ...

    def get_or_assign_voices(self, series_id: int,
                              roster: list[dict]) -> tuple[dict, list[dict]]:
        """Look up existing assignments, suggest voices for new characters.
        Returns (assignments_dict, new_characters_list)."""
        ...

    def suggest_voice(self, description: str,
                      already_used: set[str]) -> str:
        """Suggest a voice ID based on gender indicators in description.
        Prefers voices not already assigned in the series."""
        ...

    def save_assignments(self, series_id: int,
                         assignments: dict[str, str]) -> None:
        """Persist voice assignments to database."""
        ...

    def get_narrator_voice(self, series_id: int) -> str:
        """Get the narrator voice ID for a series."""
        ...
```

### 5. TTS Engine (`tts_engine.py`)

```python
class TTSEngine:
    def __init__(self, model_path: str, voices_path: str):
        """Initialize Kokoro ONNX with model and voice files."""
        ...

    def generate_segment(self, text: str, voice_id: str,
                         speed: float = 1.0) -> tuple[np.ndarray, int]:
        """Generate audio for a single segment.
        Returns (samples_float32_array, sample_rate)."""
        ...

    def generate_chapter(self, segments: list[dict],
                         progress_callback=None) -> list[tuple[np.ndarray, int]]:
        """Generate audio for all segments in order.
        Calls progress_callback(current, total) after each segment."""
        ...

    def generate_preview(self, text: str, voice_id: str) -> tuple[np.ndarray, int]:
        """Generate a short preview clip for voice selection."""
        ...
```

### 6. Audio Stitcher (`audio_stitcher.py`)

```python
class AudioStitcher:
    def __init__(self, pause_same_speaker: int = 200,
                 pause_speaker_change: int = 500,
                 pause_scene_break: int = 1500):
        ...

    def stitch(self, segment_audio: list[tuple[np.ndarray, int]],
               segments: list[dict], output_path: str,
               format: str = "mp3") -> str:
        """Concatenate segment audio with appropriate pauses.
        Returns the output file path."""
        ...

    def get_pause_duration(self, prev_speaker: str | None,
                           current_speaker: str,
                           text: str) -> int:
        """Determine pause duration in ms based on speaker change
        and scene break detection."""
        ...

    def numpy_to_audiosegment(self, samples: np.ndarray,
                               sample_rate: int) -> AudioSegment:
        """Convert numpy float32 array to pydub AudioSegment
        (16-bit PCM mono)."""
        ...
```

### 7. Database Models (`models.py`)

```python
class Database:
    def __init__(self, db_path: str):
        ...

    def init_db(self) -> None:
        """Create tables if they don't exist."""
        ...

    def create_series(self, name: str, narrator_voice_id: str = "am_adam",
                      inner_monologue_mode: str = "narrator") -> int:
        """Create a new series. Returns series ID."""
        ...

    def get_series(self, series_id: int) -> dict | None: ...
    def list_series(self) -> list[dict]: ...

    def create_chapter(self, series_id: int, raw_text: str,
                       title: str = None, chapter_number: int = None) -> int:
        """Store chapter text. Returns chapter ID."""
        ...

    def get_chapter(self, chapter_id: int) -> dict | None: ...

    def save_segments(self, chapter_id: int, segments: list[dict]) -> None:
        """Store segments with sequence ordering."""
        ...

    def get_segments(self, chapter_id: int) -> list[dict]: ...

    def save_voice_assignment(self, series_id: int, character_name: str,
                               voice_id: str, description: str = None) -> None:
        """Upsert a voice assignment (INSERT OR REPLACE)."""
        ...

    def get_voice_assignments(self, series_id: int) -> dict[str, str]:
        """Return {character_name: voice_id} for a series."""
        ...

    def update_chapter_audio_path(self, chapter_id: int, audio_path: str) -> None: ...
    def update_series_settings(self, series_id: int, **kwargs) -> None: ...
```

### 8. Configuration (`config.py`)

```python
@dataclass
class Config:
    # Paths
    database_path: str = "data/stories.db"
    output_dir: str = "output"
    kokoro_model_path: str = "kokoro-v1.0.onnx"
    kokoro_voices_path: str = "voices-v1.0.bin"

    # Ollama
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "gpt-oss:20b"
    ollama_temperature: float = 0.1

    # TTS
    default_speech_speed: float = 1.0

    # Audio stitching
    pause_same_speaker_ms: int = 200
    pause_speaker_change_ms: int = 500
    pause_scene_break_ms: int = 1500
    output_format: str = "mp3"

    # Chapter processing
    max_single_pass_chars: int = 30000
    chunk_size_chars: int = 8000
    validation_similarity_threshold: float = 0.95
```

## Data Models

### Entity Relationship Diagram

```mermaid
erDiagram
    SERIES ||--o{ CHAPTER : contains
    SERIES ||--o{ VOICE_ASSIGNMENT : has
    CHAPTER ||--o{ SEGMENT : "broken into"

    SERIES {
        int id PK
        string name UK
        string narrator_voice_id
        string inner_monologue_mode
        timestamp created_at
    }

    VOICE_ASSIGNMENT {
        int id PK
        int series_id FK
        string character_name
        string voice_id
        string description
        timestamp created_at
    }

    CHAPTER {
        int id PK
        int series_id FK
        string title
        int chapter_number
        text raw_text
        string audio_path
        timestamp created_at
    }

    SEGMENT {
        int id PK
        int chapter_id FK
        int seq_order
        string speaker
        text text
        string voice_id
    }
```

### SQLite Schema

Four tables as defined in the project outline:

- **series**: Stores series metadata including narrator voice and inner monologue mode. Name is unique.
- **voice_assignments**: Maps (series_id, character_name) → voice_id. Unique constraint on the pair.
- **chapters**: Stores raw chapter text and a reference to the generated audio file path.
- **segments**: Stores the atomic text units with sequence ordering, speaker attribution, and resolved voice ID.

### Key Data Flows

1. **Upload**: Raw text → `chapters` table (with optional HTML stripping)
2. **Pass 1**: Chapter text → Ollama → Roster JSON (`[{name, description}]`)
3. **Pass 2**: Chapter text + Roster → Ollama → Segments JSON (`[{speaker, text}]`)
4. **Validation**: Segments + original text + roster → ValidationResult
5. **Voice Resolution**: Roster + existing assignments → resolved `{character: voice_id}` map
6. **TTS**: Segments with voice IDs → list of `(samples, sample_rate)` tuples
7. **Stitching**: Audio tuples + segments (for pause logic) → single MP3/WAV file
8. **Storage**: Audio file path → `chapters.audio_path`


## Correctness Properties

*A property is a characteristic or behavior that should hold true across all valid executions of a system — essentially, a formal statement about what the system should do. Properties serve as the bridge between human-readable specifications and machine-verifiable correctness guarantees.*

The following properties were derived from the acceptance criteria in the requirements document. Each property is universally quantified and suitable for property-based testing.

### Property 1: HTML stripping preserves plain text and italics markers

*For any* HTML string, stripping HTML tags should remove all tags except italics markers (`<em>`, `<i>`), and the resulting text should contain no other HTML tags while preserving all original text content.

**Validates: Requirements 1.2**

### Property 2: File upload and paste produce identical results

*For any* valid text content, processing it through the file upload path and the paste path should produce identical stored chapter text.

**Validates: Requirements 1.3**

### Property 3: Roster JSON parsing extracts name and description

*For any* valid JSON object containing a "speakers" array of objects with "name" and "description" fields, parsing the response should produce a list of speaker dicts with those exact fields preserved.

**Validates: Requirements 2.1**

### Property 4: Long chapter splitting produces valid chunks

*For any* text longer than the configured single-pass character limit, splitting at natural break points should produce chunks where each chunk is at most the configured chunk size, and concatenating all chunks reproduces the original text.

**Validates: Requirements 3.3**

### Property 5: Validation completeness check

*For any* list of segments and original text, if the concatenated (whitespace-normalized) segment texts equal the (whitespace-normalized) original text, the completeness check should pass. If the similarity is below the threshold, it should fail.

**Validates: Requirements 4.1**

### Property 6: Validation detects unknown speakers

*For any* roster and any segment whose speaker is not in the roster and is not "narrator", the validator should flag that segment as containing an unknown speaker.

**Validates: Requirements 4.2**

### Property 7: Validation detects missing fields

*For any* segment dict missing either the "speaker" or "text" field, the validator should report a structural issue.

**Validates: Requirements 4.3**

### Property 8: Whitespace normalization is idempotent

*For any* string, normalizing whitespace once should produce the same result as normalizing whitespace twice. Additionally, for any two strings that differ only in whitespace, normalization should make them equal.

**Validates: Requirements 4.5**

### Property 9: Voice suggestion respects gender and avoids duplicates

*For any* character description containing female indicators, the suggested voice should come from the female voice pool. For descriptions without female indicators, the suggestion should come from the male pool. In both cases, the suggested voice should not be in the already-used set unless all voices in the pool are exhausted.

**Validates: Requirements 5.1, 5.5**

### Property 10: Voice assignment round-trip persistence

*For any* series and character name, saving a voice assignment then retrieving voice assignments for that series should return the saved voice ID for that character. Saving the same (series_id, character_name) pair twice with different voice IDs should result in exactly one record with the latest voice ID.

**Validates: Requirements 5.2, 5.3, 11.3**

### Property 11: Progress callback invocation

*For any* chapter with N segments, generating audio for the chapter should invoke the progress callback exactly N times with values (1, N), (2, N), ..., (N, N) in order.

**Validates: Requirements 7.3**

### Property 12: Pause duration selection

*For any* pair of consecutive segments, the pause duration should be: (a) scene-break pause if the current segment text starts with a scene break marker ("***", "---", "==="), (b) speaker-change pause if the previous and current speakers differ, or (c) same-speaker pause if the speakers are the same. Scene break takes priority over speaker change.

**Validates: Requirements 8.2, 8.3, 8.4**

### Property 13: Float32 to int16 audio conversion

*For any* numpy float32 array with values in [-1.0, 1.0], converting to 16-bit PCM should produce int16 values in [-32768, 32767], and the conversion should preserve the relative ordering of samples.

**Validates: Requirements 8.6**

### Property 14: Audio stitching output duration

*For any* list of audio segments with known durations, the stitched output duration should equal the sum of all segment durations plus the sum of all inserted pauses (within a small tolerance for encoding).

**Validates: Requirements 8.1**

### Property 15: Series creation and retrieval round-trip

*For any* valid series name, narrator voice ID, and inner monologue mode, creating a series then retrieving it should return the same values.

**Validates: Requirements 10.1**

### Property 16: Series name uniqueness enforcement

*For any* series name that already exists in the database, attempting to create another series with the same name should raise an error or be rejected.

**Validates: Requirements 10.4**

### Property 17: Inner monologue mode update persistence

*For any* series and valid inner monologue mode ("narrator" or "character"), updating the mode then retrieving the series should reflect the updated value.

**Validates: Requirements 10.3**

### Property 18: Chapter storage round-trip

*For any* valid chapter text, series ID, title, and chapter number, creating a chapter then retrieving it should return the same raw text and metadata.

**Validates: Requirements 1.1**

### Property 19: Segment storage round-trip with ordering

*For any* list of segments saved for a chapter, retrieving segments for that chapter should return them in the same sequence order with all fields (speaker, text, voice_id) preserved.

**Validates: Requirements 11.2**

### Property 20: Segment serialization round-trip

*For any* valid list of segment objects (each with "speaker" and "text" string fields), serializing to JSON then deserializing should produce an equivalent list of segment objects.

**Validates: Requirements 12.3**

### Property 21: Roster serialization round-trip

*For any* valid roster object (a JSON object with a "speakers" array of objects containing "name" and "description" string fields), serializing to JSON then deserializing should produce an equivalent roster object.

**Validates: Requirements 12.4**

## Error Handling

### Ollama API Errors

- **Connection failure**: If Ollama is not running or unreachable, the Speaker_Identifier should raise a descriptive error indicating the Ollama service is unavailable, and the Web_UI should display this to the user.
- **Invalid JSON response**: Retry once with temperature 0.2 (up from 0.1). If the retry also fails, present the raw response in the review UI for manual handling.
- **Timeout**: Set a reasonable timeout (60s for roster, 120s for segmentation). On timeout, report failure and suggest the user retry.

### Validation Failures

- **Completeness failure**: If segment text doesn't match original after retry, present the best result in the review UI with a warning banner. The user can manually fix segments.
- **Unknown speakers**: Flag in the review UI with a highlight. The user can reassign to a known character or narrator.
- **Missing fields**: Reject the segmentation result entirely and retry.

### TTS Engine Errors

- **Segment generation failure**: Log the error with segment details (speaker, text, voice_id). Skip the failed segment and continue with remaining segments. The final audio will have a gap, which is preferable to a complete failure.
- **Model file not found**: Raise a startup error with instructions on where to download the Kokoro ONNX model files.

### Audio Stitching Errors

- **ffmpeg not found**: Raise a descriptive error on export indicating ffmpeg must be installed and on PATH.
- **Empty segment list**: Return an error rather than creating an empty audio file.

### Database Errors

- **Unique constraint violation (series name)**: Return a user-friendly error message indicating the series name already exists.
- **Unique constraint violation (voice assignment)**: Use INSERT OR REPLACE to handle upserts gracefully.
- **Missing foreign key**: Validate series_id and chapter_id existence before insert operations.

## Testing Strategy

Testing will be performed manually by launching the application and acting as the user. The correctness properties above serve as a reference for what behaviors to verify during manual testing, but no automated test suite is required.

**Manual testing focus areas**:
- Upload chapter text (paste and file upload), verify storage
- Run speaker identification on sample chapters, verify roster and segmentation
- Review and edit segments, assign voices, preview voices
- Generate audio and verify correct voice assignment and pause behavior
- Download and play back generated audio files
- Test series management (create, voice assignments, inner monologue toggle)
- Test error scenarios (empty input, Ollama down, invalid responses)
