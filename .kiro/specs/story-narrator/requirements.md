# Requirements Document

## Introduction

Story Narrator is a personal-use web application that converts web fiction chapters (primarily from Royal Road) into audiobook-style audio files with distinct character voices. The system accepts chapter text, identifies speakers via a local LLM (Ollama), assigns persistent per-series voices using a local TTS engine (Kokoro ONNX), and stitches the result into a single downloadable audio file. The application runs locally with cross-platform GPU support (NVIDIA CUDA / AMD DirectML).

Reference: [story-narrator-project-outline.md](../../../story-narrator-project-outline.md)

## Glossary

- **Web_UI**: The Flask-based web interface providing upload, review, generation, and playback pages
- **Speaker_Identifier**: The Ollama-based module that performs two-pass speaker identification (roster extraction then text segmentation)
- **Voice_Manager**: The module responsible for assigning, persisting, and suggesting Kokoro voice IDs for characters within a series
- **TTS_Engine**: The Kokoro ONNX wrapper that converts text segments into audio samples
- **Audio_Stitcher**: The pydub-based module that concatenates segment audio clips with configurable pauses into a single output file
- **Validator**: The module that checks segmentation completeness, speaker consistency, and structural correctness
- **Series**: A named collection of chapters sharing persistent voice assignments (e.g., a single web fiction title)
- **Chapter**: A single uploaded text belonging to a Series, processed into segments and ultimately into audio
- **Segment**: An atomic unit of text attributed to either the narrator or a specific character, used as input to TTS
- **Voice_Assignment**: A persistent mapping of a character name to a Kokoro voice ID within a Series
- **Roster**: The list of speaking characters identified in a chapter by Pass 1 of the Speaker_Identifier
- **Narrator**: The default voice used for non-dialogue text (narration, dialogue tags, scene descriptions)

## Requirements

### Requirement 1: Chapter Text Upload

**User Story:** As a user, I want to upload chapter text and associate it with a series, so that I can begin the audio generation pipeline.

#### Acceptance Criteria

1. WHEN a user submits chapter text via the upload form, THE Web_UI SHALL store the raw text in the chapters database table and associate it with the selected Series
2. WHEN a user pastes HTML content from Royal Road, THE Web_UI SHALL strip HTML tags while preserving italics markers for inner monologue detection
3. WHEN a user uploads a .txt file instead of pasting text, THE Web_UI SHALL extract the file contents and treat them identically to pasted text
4. WHEN a user submits the upload form without providing chapter text, THE Web_UI SHALL reject the submission and display a descriptive error message
5. WHEN no Series exists yet, THE Web_UI SHALL allow the user to create a new Series with a name and default narrator voice during upload

### Requirement 2: Speaker Roster Extraction (Pass 1)

**User Story:** As a user, I want the system to identify all speaking characters in a chapter, so that voices can be assigned before audio generation.

#### Acceptance Criteria

1. WHEN chapter text is submitted for processing, THE Speaker_Identifier SHALL send the text to Ollama with the roster extraction prompt and return a JSON list of speaker objects containing name and description fields
2. WHEN a character speaks dialogue but is never named in the text, THE Speaker_Identifier SHALL assign a descriptive label (e.g., "Unknown Guard", "Mysterious Voice") as the character name
3. WHEN the text contains italicized inner monologue, THE Speaker_Identifier SHALL identify the character whose thoughts are represented
4. IF the Ollama API returns an invalid JSON response, THEN THE Speaker_Identifier SHALL retry once with a slightly higher temperature and report failure if the retry also fails

### Requirement 3: Text Segmentation (Pass 2)

**User Story:** As a user, I want the chapter text broken into ordered segments attributed to narrator or specific speakers, so that each segment can be voiced appropriately.

#### Acceptance Criteria

1. WHEN the Speaker_Identifier performs segmentation, THE Speaker_Identifier SHALL break the chapter into ordered segments where each segment contains a speaker attribution and the exact original text
2. WHEN segmenting dialogue, THE Speaker_Identifier SHALL attribute dialogue tags (e.g., "he said angrily") to the Narrator rather than to the speaking character
3. WHEN the chapter text exceeds the configured single-pass character limit, THE Speaker_Identifier SHALL split the text at natural break points and process each chunk with context carryover from the previous chunk
4. WHEN dialogue is unattributed and context is ambiguous, THE Speaker_Identifier SHALL default the segment speaker to Narrator

### Requirement 4: Segmentation Validation

**User Story:** As a user, I want the system to verify that segmentation is complete and correct, so that no text is lost or misattributed before audio generation.

#### Acceptance Criteria

1. WHEN segmentation completes, THE Validator SHALL verify that the concatenated segment texts match the original chapter text with a configurable similarity threshold (default 0.95)
2. WHEN a segment references a speaker not present in the Roster or "narrator", THE Validator SHALL flag the segment as containing an unknown speaker
3. WHEN each segment is checked, THE Validator SHALL verify that the segment contains both a "speaker" field and a "text" field
4. IF validation fails on the first attempt, THEN THE Speaker_Identifier SHALL retry segmentation once with adjusted parameters before presenting the best result for manual review
5. THE Validator SHALL normalize whitespace in both the original text and reconstructed text before comparison

### Requirement 5: Voice Assignment and Persistence

**User Story:** As a user, I want character voices to persist across chapters within a series, so that the same character always sounds the same.

#### Acceptance Criteria

1. WHEN a new character is identified in a chapter, THE Voice_Manager SHALL suggest a Kokoro voice based on the character's gender description, preferring voices not already assigned in the Series
2. WHEN a character already has a Voice_Assignment in the current Series, THE Voice_Manager SHALL reuse the existing voice ID for that character
3. WHEN the user confirms voice assignments on the review page, THE Voice_Manager SHALL persist new assignments to the voice_assignments database table
4. THE Voice_Manager SHALL maintain a mapping of Kokoro voices organized by gender (male and female pools) for suggestion purposes
5. WHEN all voices in a gender pool are already assigned, THE Voice_Manager SHALL reuse the first voice in the pool rather than failing

### Requirement 6: Review and Editing Interface

**User Story:** As a user, I want to review and correct the segmentation and voice assignments before generating audio, so that I can fix any LLM mistakes.

#### Acceptance Criteria

1. WHEN the review page loads, THE Web_UI SHALL display all segments in reading order with their attributed speaker and assigned voice
2. WHEN a segment has an incorrect speaker attribution, THE Web_UI SHALL allow the user to change the speaker to any character in the Roster or to Narrator
3. WHEN the user selects a voice for a character, THE Web_UI SHALL provide a dropdown of all available Kokoro voices with the suggested voice pre-selected
4. WHEN the user requests a voice preview, THE TTS_Engine SHALL generate a short audio sample using the selected voice and return it for playback
5. WHEN the user confirms the review, THE Web_UI SHALL save all segment and voice assignment changes and proceed to audio generation

### Requirement 7: TTS Audio Generation

**User Story:** As a user, I want each text segment converted to audio using the assigned character voice, so that the chapter sounds like a multi-voice audiobook.

#### Acceptance Criteria

1. WHEN audio generation is triggered for a chapter, THE TTS_Engine SHALL generate audio for each segment using the segment's assigned Kokoro voice ID and configured speech speed
2. WHEN generating audio for a segment, THE TTS_Engine SHALL return a tuple of (samples_array, sample_rate) for downstream stitching
3. WHILE audio generation is in progress, THE Web_UI SHALL provide a progress status endpoint that reports the current segment number and total segment count
4. IF the TTS_Engine encounters an error generating a segment, THEN THE TTS_Engine SHALL log the error with the segment details and continue processing remaining segments

### Requirement 8: Audio Stitching and Output

**User Story:** As a user, I want all segment audio clips combined into a single downloadable audio file with natural pauses, so that I can listen to the chapter as a continuous audiobook.

#### Acceptance Criteria

1. WHEN all segment audio clips are ready, THE Audio_Stitcher SHALL concatenate them in segment order with configurable pause durations between segments
2. WHEN the speaker changes between consecutive segments, THE Audio_Stitcher SHALL insert a speaker-change pause (default 500ms) between them
3. WHEN consecutive segments have the same speaker, THE Audio_Stitcher SHALL insert a same-speaker pause (default 200ms) between them
4. WHEN a segment text begins with a scene break marker ("***", "---", "==="), THE Audio_Stitcher SHALL insert a scene-break pause (default 1500ms) before the segment
5. WHEN stitching is complete, THE Audio_Stitcher SHALL export the combined audio to the configured output format (MP3 or WAV) and store the file path in the chapters database table
6. THE Audio_Stitcher SHALL convert numpy float32 audio samples to 16-bit integer PCM format before creating audio segments

### Requirement 9: Playback and Download

**User Story:** As a user, I want to play back and download the generated audio file, so that I can listen to the chapter on any device.

#### Acceptance Criteria

1. WHEN a chapter has a generated audio file, THE Web_UI SHALL display an HTML5 audio player serving the file
2. WHEN the user requests a download, THE Web_UI SHALL serve the audio file as a downloadable attachment with an appropriate filename
3. WHEN a chapter does not have a generated audio file, THE Web_UI SHALL display a message indicating audio has not been generated and provide a link to trigger generation

### Requirement 10: Series Management

**User Story:** As a user, I want to manage series and their voice configurations, so that I can maintain consistent settings across chapters.

#### Acceptance Criteria

1. WHEN the user creates a new Series, THE Web_UI SHALL store the series name, default narrator voice, and inner monologue mode in the series database table
2. WHEN the user views a Series voice management page, THE Web_UI SHALL display all Voice_Assignments for that Series with options to change each assignment
3. WHEN the user changes the inner monologue mode for a Series, THE Web_UI SHALL update the setting to either "narrator" or "character" mode
4. THE Web_UI SHALL enforce unique series names to prevent duplicate entries

### Requirement 11: Database Persistence

**User Story:** As a user, I want all data persisted in a local SQLite database, so that my series, chapters, and voice assignments are retained across sessions.

#### Acceptance Criteria

1. THE Web_UI SHALL initialize the SQLite database with tables for series, voice_assignments, chapters, and segments on first run
2. WHEN a chapter is processed, THE Web_UI SHALL store all segments with their sequence order, speaker, text, and resolved voice ID in the segments table
3. WHEN a voice assignment is created or updated, THE Voice_Manager SHALL enforce the unique constraint on (series_id, character_name) to prevent duplicate assignments

### Requirement 12: Segmentation Serialization

**User Story:** As a developer, I want segmentation results to be serialized to and from JSON, so that they can be stored, transmitted, and validated reliably.

#### Acceptance Criteria

1. WHEN the Speaker_Identifier produces segmentation results, THE Speaker_Identifier SHALL serialize them as a JSON array of segment objects with "speaker" and "text" fields
2. THE Speaker_Identifier SHALL deserialize JSON segment arrays back into segment objects for validation and processing
3. FOR ALL valid segmentation results, serializing to JSON then deserializing SHALL produce an equivalent list of segment objects (round-trip property)
4. WHEN the Speaker_Identifier receives a roster response, THE Speaker_Identifier SHALL serialize and deserialize the roster as a JSON object with a "speakers" array of objects containing "name" and "description" fields
