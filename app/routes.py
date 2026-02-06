"""Flask routes for Story Narrator.

Provides a Blueprint with upload, series creation, and other web endpoints.
"""

import logging
import os
import re

from bs4 import BeautifulSoup
from flask import (
    Blueprint,
    Response,
    current_app,
    flash,
    jsonify,
    redirect,
    render_template,
    request,
    send_file,
    url_for,
)

from app.speaker_identification import SpeakerIdentifier, SpeakerIdentificationError
from app.tts_engine import TTSEngine
from app.audio_stitcher import AudioStitcher
from app.validation import SegmentationValidator
from app.voice_manager import VoiceManager, VOICE_POOLS

logger = logging.getLogger(__name__)

bp = Blueprint("main", __name__)


def _get_db():
    """Get the Database instance from the Flask app config."""
    return current_app.config["DATABASE"]


def _looks_like_html(text: str) -> bool:
    """Return True if the text appears to contain HTML tags."""
    return bool(re.search(r"<[a-zA-Z][^>]*>", text))


def _strip_html(text: str) -> str:
    """Strip HTML tags from text, preserving italics markers for inner monologue detection.

    Uses BeautifulSoup to remove all HTML tags except <em> and <i>, which are
    preserved so downstream speaker identification can detect inner monologue.

    Requirements: 1.2
    """
    soup = BeautifulSoup(text, "html.parser")

    # Unwrap every tag that is NOT <em> or <i>.
    # We iterate over a copy of the list because unwrap mutates the tree.
    PRESERVE_TAGS = {"em", "i"}
    for tag in list(soup.find_all(True)):  # True matches all tags
        if tag.name not in PRESERVE_TAGS:
            tag.unwrap()

    return str(soup).strip()



@bp.route("/", methods=["GET"])
def home():
    """Home page — list all series and recent chapters.

    Requirement: 10.2 (series voice management links)
    """
    db = _get_db()
    series_list = db.list_series()
    recent_chapters = db.list_chapters(limit=20)
    return render_template(
        "home.html",
        series_list=series_list,
        recent_chapters=recent_chapters,
    )


@bp.route("/upload", methods=["GET"])
def upload_get():
    """Render the upload form with series dropdown and text area / file upload."""
    db = _get_db()
    series_list = db.list_series()
    return render_template("upload.html", series_list=series_list)


@bp.route("/upload", methods=["POST"])
def upload_post():
    """Accept chapter text (from textarea or .txt file upload).

    - Strip HTML using BeautifulSoup if content looks like HTML
    - Validate non-empty text
    - Store chapter in DB
    - Redirect to /review/<chapter_id>
    """
    db = _get_db()

    # Get series_id from form
    series_id = request.form.get("series_id")
    if not series_id:
        flash("Please select a series.", "error")
        return redirect(url_for("main.upload_get"))

    try:
        series_id = int(series_id)
    except (ValueError, TypeError):
        flash("Invalid series selection.", "error")
        return redirect(url_for("main.upload_get"))

    # Verify the series exists
    series = db.get_series(series_id)
    if series is None:
        flash("Selected series does not exist.", "error")
        return redirect(url_for("main.upload_get"))

    # Get chapter text — from file upload or textarea
    chapter_text = ""
    uploaded_file = request.files.get("file")

    if uploaded_file and uploaded_file.filename:
        # Extract .txt file contents (Req 1.3)
        chapter_text = uploaded_file.read().decode("utf-8", errors="replace")
    else:
        # Get text from textarea
        chapter_text = request.form.get("chapter_text", "")

    # Strip HTML if content looks like HTML (Req 1.2)
    if _looks_like_html(chapter_text):
        chapter_text = _strip_html(chapter_text)

    # Validate non-empty text (Req 1.4)
    if not chapter_text.strip():
        flash("Chapter text cannot be empty. Please paste text or upload a .txt file.", "error")
        return redirect(url_for("main.upload_get"))

    # Get optional metadata
    title = request.form.get("title") or None
    chapter_number = request.form.get("chapter_number") or None
    if chapter_number is not None:
        try:
            chapter_number = int(chapter_number)
        except (ValueError, TypeError):
            chapter_number = None

    # Store chapter in DB (Req 1.1)
    chapter_id = db.create_chapter(
        series_id=series_id,
        raw_text=chapter_text,
        title=title,
        chapter_number=chapter_number,
    )

    return redirect(url_for("main.review", chapter_id=chapter_id))


@bp.route("/series/new", methods=["POST"])
def series_new():
    """Create a new series with name and defaults, redirect back to upload.

    Req 1.5: Allow creating new series during upload.
    """
    db = _get_db()

    name = request.form.get("series_name", "").strip()
    if not name:
        flash("Series name cannot be empty.", "error")
        return redirect(url_for("main.upload_get"))

    try:
        db.create_series(name=name)
        flash(f'Series "{name}" created successfully.', "success")
    except Exception:
        flash(f'A series named "{name}" already exists.', "error")

    return redirect(url_for("main.upload_get"))


def _get_config():
    """Get the Config instance from the Flask app config."""
    return current_app.config["NARRATOR_CONFIG"]


@bp.route("/review/<int:chapter_id>", methods=["GET"])
def review(chapter_id):
    """Review page: run speaker identification, validate, resolve voices.

    GET: Run Pass 1 (roster extraction) and Pass 2 (segmentation), validate
    the result, resolve voice assignments, and render the review page with
    segments and voice dropdowns.

    Requirements: 6.1, 6.2, 6.3
    """
    db = _get_db()
    config = _get_config()

    # 1. Get the chapter from DB
    chapter = db.get_chapter(chapter_id)
    if chapter is None:
        flash("Chapter not found.", "error")
        return redirect(url_for("main.upload_get"))

    # 2. Get the series from DB (for inner_monologue_mode)
    series = db.get_series(chapter["series_id"])
    if series is None:
        flash("Series not found.", "error")
        return redirect(url_for("main.upload_get"))

    # 3. Create a SpeakerIdentifier using config settings
    speaker_id = SpeakerIdentifier(
        ollama_base_url=config.ollama_base_url,
        model=config.ollama_model,
        temperature=config.ollama_temperature,
    )

    try:
        # 4. Extract roster (Pass 1)
        roster = speaker_id.extract_roster(chapter["raw_text"])

        # 5. Segment chapter (Pass 2)
        segments = speaker_id.segment_chapter(
            chapter["raw_text"],
            roster,
            series["inner_monologue_mode"],
            config.max_single_pass_chars,
        )
    except SpeakerIdentificationError as exc:
        logger.error("Speaker identification failed for chapter %d: %s", chapter_id, exc)
        flash(f"Speaker identification failed: {exc}", "error")
        return redirect(url_for("main.upload_get"))

    # 6. Validate the segmentation
    validator = SegmentationValidator(
        similarity_threshold=config.validation_similarity_threshold
    )
    validation_result = validator.validate(segments, chapter["raw_text"], roster)

    # 7. Resolve voice assignments
    voice_manager = VoiceManager(db)
    assignments, new_characters = voice_manager.get_or_assign_voices(
        series["id"], roster
    )

    # 8. Get narrator voice
    narrator_voice = voice_manager.get_narrator_voice(series["id"])

    # 9. Render review page
    # Req 6.1: Display all segments in reading order with speaker and assigned voice
    # Req 6.2: Allow changing speaker attribution to any character in roster or narrator
    # Req 6.3: Provide dropdown of all Kokoro voices with suggested voice pre-selected
    return render_template(
        "review.html",
        segments=segments,
        roster=roster,
        assignments=assignments,
        new_characters=new_characters,
        narrator_voice=narrator_voice,
        validation_result=validation_result,
        chapter=chapter,
        series=series,
        voice_pools=VOICE_POOLS,
    )


@bp.route("/review/<int:chapter_id>", methods=["POST"])
def review_post(chapter_id):
    """Save updated segment attributions and voice assignments.

    POST: Parse the submitted form data for segment attributions and voice
    assignments, save segments to DB (with voice_id resolved from assignments),
    save voice assignments to DB, and redirect to generate.

    Requirements: 6.5
    """
    db = _get_db()

    # 1. Get the chapter from DB
    chapter = db.get_chapter(chapter_id)
    if chapter is None:
        flash("Chapter not found.", "error")
        return redirect(url_for("main.upload_get"))

    series = db.get_series(chapter["series_id"])
    if series is None:
        flash("Series not found.", "error")
        return redirect(url_for("main.upload_get"))

    # 2. Parse submitted form data for voice assignments
    # Voice assignments come as form fields: voice_<character_name> = voice_id
    assignments: dict[str, str] = {}
    for key, value in request.form.items():
        if key.startswith("voice_") and value:
            character_name = key[len("voice_"):]
            assignments[character_name] = value

    # Parse narrator voice assignment
    narrator_voice = request.form.get("narrator_voice", series["narrator_voice_id"])

    # 3. Parse submitted form data for segment attributions
    # Segments come as indexed form fields:
    #   segment_speaker_<i> = speaker name
    #   segment_text_<i> = segment text
    segments: list[dict] = []
    i = 0
    while True:
        speaker_key = f"segment_speaker_{i}"
        text_key = f"segment_text_{i}"
        if speaker_key not in request.form:
            break
        speaker = request.form[speaker_key]
        text = request.form[text_key]
        segments.append({"speaker": speaker, "text": text})
        i += 1

    if not segments:
        flash("No segments to save.", "error")
        return redirect(url_for("main.review", chapter_id=chapter_id))

    # 4. Resolve voice_id for each segment from assignments
    for seg in segments:
        speaker = seg["speaker"]
        if speaker.lower() == "narrator":
            seg["voice_id"] = narrator_voice
        else:
            seg["voice_id"] = assignments.get(speaker, narrator_voice)

    # 5. Save segments to DB
    db.save_segments(chapter_id, segments)

    # 6. Save voice assignments to DB
    voice_manager = VoiceManager(db)
    voice_manager.save_assignments(series["id"], assignments)

    # Update narrator voice if changed
    if narrator_voice != series["narrator_voice_id"]:
        db.update_series_settings(series["id"], narrator_voice_id=narrator_voice)

    # 7. Redirect to generate page
    return redirect(url_for("main.generate_get", chapter_id=chapter_id))


@bp.route("/generate/<int:chapter_id>", methods=["GET"])
def generate_get(chapter_id):
    """Render the generation page with a Start button and progress indicator.

    GET: Show the generate page where the user can trigger audio generation.
    The page includes a form that POSTs to the generate route and JavaScript
    that polls /status/<chapter_id> for progress.

    Requirement: 7.3
    """
    db = _get_db()

    chapter = db.get_chapter(chapter_id)
    if chapter is None:
        flash("Chapter not found.", "error")
        return redirect(url_for("main.upload_get"))

    series = db.get_series(chapter["series_id"])
    if series is None:
        flash("Series not found.", "error")
        return redirect(url_for("main.upload_get"))

    segments = db.get_segments(chapter_id)
    segment_count = len(segments)

    return render_template(
        "generate.html",
        chapter=chapter,
        series=series,
        segment_count=segment_count,
    )


@bp.route("/generate/<int:chapter_id>", methods=["POST"])
def generate(chapter_id):
    """Trigger TTS generation for all segments, stitch audio, save to DB.

    POST: Get chapter and segments from DB, generate audio for all segments
    using TTSEngine, stitch with AudioStitcher, save audio path to DB,
    and redirect to the player page.

    Requirements: 7.1, 8.1, 8.5
    """
    db = _get_db()
    config = _get_config()

    # 1. Get chapter from DB
    chapter = db.get_chapter(chapter_id)
    if chapter is None:
        flash("Chapter not found.", "error")
        return redirect(url_for("main.upload_get"))

    # 2. Get segments from DB
    segments = db.get_segments(chapter_id)
    if not segments:
        flash("No segments found for this chapter. Please review first.", "error")
        return redirect(url_for("main.review", chapter_id=chapter_id))

    # 3. Initialize progress tracking
    if "GENERATION_PROGRESS" not in current_app.config:
        current_app.config["GENERATION_PROGRESS"] = {}

    current_app.config["GENERATION_PROGRESS"][chapter_id] = {
        "current": 0,
        "total": len(segments),
        "status": "generating",
    }

    # 4. Create TTSEngine with config paths
    try:
        tts = TTSEngine(config.kokoro_model_path, config.kokoro_voices_path)
    except Exception as exc:
        logger.error("Failed to initialize TTS engine: %s", exc)
        current_app.config["GENERATION_PROGRESS"][chapter_id]["status"] = "error"
        flash(f"TTS engine initialization failed: {exc}", "error")
        return redirect(url_for("main.player", chapter_id=chapter_id))

    # 5. Generate audio for all segments with progress tracking
    def progress_callback(current, total):
        current_app.config["GENERATION_PROGRESS"][chapter_id] = {
            "current": current,
            "total": total,
            "status": "generating",
        }

    segment_audio = tts.generate_chapter(segments, progress_callback=progress_callback)

    # 6. Create AudioStitcher with config pause settings
    stitcher = AudioStitcher(
        pause_same_speaker=config.pause_same_speaker_ms,
        pause_speaker_change=config.pause_speaker_change_ms,
        pause_scene_break=config.pause_scene_break_ms,
    )

    # 7. Stitch audio and save to output directory
    output_path = os.path.join(
        config.output_dir, f"chapter_{chapter_id}.{config.output_format}"
    )

    try:
        stitcher.stitch(segment_audio, segments, output_path, format=config.output_format)
    except ValueError as exc:
        logger.error("Audio stitching failed for chapter %d: %s", chapter_id, exc)
        current_app.config["GENERATION_PROGRESS"][chapter_id]["status"] = "error"
        flash(f"Audio stitching failed: {exc}", "error")
        return redirect(url_for("main.player", chapter_id=chapter_id))

    # 8. Update chapter audio_path in DB
    db.update_chapter_audio_path(chapter_id, output_path)

    # 9. Mark generation as complete
    current_app.config["GENERATION_PROGRESS"][chapter_id] = {
        "current": len(segments),
        "total": len(segments),
        "status": "complete",
    }

    # 10. Redirect to player page
    return redirect(url_for("main.player", chapter_id=chapter_id))


@bp.route("/status/<int:chapter_id>", methods=["GET"])
def status(chapter_id):
    """Return JSON with current/total segment generation progress.

    Returns JSON: {"current": N, "total": M, "status": "generating"|"complete"|"not_started"}

    Requirement: 7.3
    """
    progress_dict = current_app.config.get("GENERATION_PROGRESS", {})
    progress = progress_dict.get(chapter_id)

    if progress is None:
        return jsonify({"current": 0, "total": 0, "status": "not_started"})

    return jsonify(progress)


@bp.route("/player/<int:chapter_id>", methods=["GET"])
def player(chapter_id):
    """Render HTML5 audio player with download link, or 'not generated' message.

    If the chapter has an audio_path, render the player template with the
    audio player. If no audio has been generated, show a message with a
    link to trigger generation.

    Requirements: 9.1, 9.3
    """
    db = _get_db()

    chapter = db.get_chapter(chapter_id)
    if chapter is None:
        flash("Chapter not found.", "error")
        return redirect(url_for("main.upload_get"))

    series = db.get_series(chapter["series_id"])

    has_audio = chapter["audio_path"] is not None and os.path.exists(chapter["audio_path"])

    return render_template(
        "player.html",
        chapter=chapter,
        series=series,
        has_audio=has_audio,
    )


@bp.route("/download/<int:chapter_id>", methods=["GET"])
def download(chapter_id):
    """Serve the audio file as a downloadable attachment.

    Uses an appropriate filename: series_name_chapter_title.ext

    Requirement: 9.2
    """
    db = _get_db()

    chapter = db.get_chapter(chapter_id)
    if chapter is None:
        flash("Chapter not found.", "error")
        return redirect(url_for("main.upload_get"))

    if not chapter["audio_path"] or not os.path.exists(chapter["audio_path"]):
        flash("Audio has not been generated for this chapter.", "error")
        return redirect(url_for("main.player", chapter_id=chapter_id))

    # Build a descriptive download filename
    series = db.get_series(chapter["series_id"])
    series_name = series["name"] if series else "unknown"
    chapter_title = chapter["title"] or f"chapter_{chapter_id}"

    # Sanitize filename: replace non-alphanumeric chars with underscores
    safe_name = re.sub(r"[^\w\s-]", "", f"{series_name}_{chapter_title}")
    safe_name = re.sub(r"[\s]+", "_", safe_name.strip())

    ext = os.path.splitext(chapter["audio_path"])[1] or ".mp3"
    download_name = f"{safe_name}{ext}"

    return send_file(
        chapter["audio_path"],
        as_attachment=True,
        download_name=download_name,
    )

@bp.route("/series/<int:series_id>/voices", methods=["GET"])
def voices_get(series_id):
    """Display all voice assignments for a series with change dropdowns.

    GET: Show the voice management page with all character → voice mappings,
    narrator voice selection, and inner monologue mode toggle.

    Requirements: 10.2, 10.3
    """
    db = _get_db()

    series = db.get_series(series_id)
    if series is None:
        flash("Series not found.", "error")
        return redirect(url_for("main.home"))

    assignments = db.get_voice_assignments(series_id)

    # Flatten all voices for dropdown options
    all_voices = VOICE_POOLS["male"] + VOICE_POOLS["female"]

    return render_template(
        "voices.html",
        series=series,
        assignments=assignments,
        voice_pools=VOICE_POOLS,
        all_voices=all_voices,
    )


@bp.route("/series/<int:series_id>/voices", methods=["POST"])
def voices_post(series_id):
    """Update voice assignments and series settings.

    POST: Parse form data for voice assignments (voice_<character_name> = voice_id),
    narrator_voice, and inner_monologue_mode. Update DB and redirect back.

    Requirements: 10.2, 10.3
    """
    db = _get_db()

    series = db.get_series(series_id)
    if series is None:
        flash("Series not found.", "error")
        return redirect(url_for("main.home"))

    # Parse voice assignments from form: voice_<character_name> = voice_id
    voice_manager = VoiceManager(db)
    assignments: dict[str, str] = {}
    for key, value in request.form.items():
        if key.startswith("voice_") and value:
            character_name = key[len("voice_"):]
            assignments[character_name] = value

    # Save voice assignments
    if assignments:
        voice_manager.save_assignments(series_id, assignments)

    # Update narrator voice
    narrator_voice = request.form.get("narrator_voice")
    if narrator_voice and narrator_voice != series["narrator_voice_id"]:
        db.update_series_settings(series_id, narrator_voice_id=narrator_voice)

    # Update inner monologue mode (Req 10.3)
    inner_monologue_mode = request.form.get("inner_monologue_mode")
    if inner_monologue_mode in ("narrator", "character"):
        if inner_monologue_mode != series["inner_monologue_mode"]:
            db.update_series_settings(
                series_id, inner_monologue_mode=inner_monologue_mode
            )

    flash("Voice settings updated successfully.", "success")
    return redirect(url_for("main.voices_get", series_id=series_id))


@bp.route("/preview-voice", methods=["POST"])
def preview_voice():
    """Generate a short TTS preview clip for voice selection.

    Accepts JSON body with voice_id and text fields, generates preview
    audio via TTSEngine, and returns audio data as WAV.

    Requirement: 6.4
    """
    import io
    import wave

    config = _get_config()

    data = request.get_json(silent=True)
    if not data:
        return jsonify({"error": "Invalid JSON body"}), 400

    voice_id = data.get("voice_id", "").strip()
    text = data.get("text", "").strip()

    if not voice_id:
        return jsonify({"error": "voice_id is required"}), 400
    if not text:
        return jsonify({"error": "text is required"}), 400

    try:
        tts = TTSEngine(config.kokoro_model_path, config.kokoro_voices_path)
    except Exception as exc:
        logger.error("TTS engine unavailable for preview: %s", exc)
        return jsonify({"error": "TTS engine is not available. Ensure Kokoro ONNX model files are installed."}), 503

    try:
        samples, sample_rate = tts.generate_preview(text, voice_id)
    except Exception as exc:
        logger.error("Preview generation failed: %s", exc)
        return jsonify({"error": f"Preview generation failed: {exc}"}), 500

    # Convert float32 samples to 16-bit PCM WAV bytes
    import numpy as np
    pcm_data = (samples * 32767).clip(-32768, 32767).astype(np.int16)

    wav_buffer = io.BytesIO()
    with wave.open(wav_buffer, "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)  # 16-bit
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(pcm_data.tobytes())

    wav_buffer.seek(0)

    return Response(
        wav_buffer.read(),
        mimetype="audio/wav",
        headers={"Content-Type": "audio/wav"},
    )
