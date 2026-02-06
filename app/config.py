from dataclasses import dataclass


@dataclass
class Config:
    # Paths
    database_path: str = "data/stories.db"
    output_dir: str = "output"
    kokoro_model_path: str = "kokoro-v1.0.onnx"
    kokoro_voices_path: str = "voices-v1.0.bin"

    # Ollama
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "qwen3:8b"
    ollama_temperature: float = 0.0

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
