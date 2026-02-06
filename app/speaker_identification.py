"""Speaker identification module for Story Narrator.

Provides a two-pass approach to identify speakers and segment chapter text:
  Pass 1 — Extract a speaker roster from the chapter.
  Pass 2 — Segment the chapter into ordered speaker-attributed segments.

Uses the Ollama API with a local LLM (qwen3:8b) for both passes.
"""

import json
import logging
import re

import requests

logger = logging.getLogger(__name__)

# Timeout in seconds for Ollama API calls
_ROSTER_TIMEOUT = 60
_SEGMENTATION_TIMEOUT = 120

# Context carryover size in characters for chunked segmentation
_CONTEXT_CARRYOVER_CHARS = 500

# Retry temperature when initial JSON parsing fails
_RETRY_TEMPERATURE = 0.2

# Scene break patterns (in priority order)
_SCENE_BREAK_RE = re.compile(r"^(?:\*{3,}|-{3,}|={3,})\s*$", re.MULTILINE)

# JSON schemas for Ollama structured output (format parameter)
_ROSTER_SCHEMA = {
    "type": "object",
    "properties": {
        "speakers": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "description": {"type": "string"},
                },
                "required": ["name", "description"],
            },
        }
    },
    "required": ["speakers"],
}

_SEGMENTATION_SCHEMA = {
    "type": "object",
    "properties": {
        "segments": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "speaker": {"type": "string"},
                    "text": {"type": "string"},
                },
                "required": ["speaker", "text"],
            },
        }
    },
    "required": ["segments"],
}


class SpeakerIdentificationError(Exception):
    """Raised when speaker identification fails after retries."""


class SpeakerIdentifier:
    """Ollama-based speaker identification and text segmentation.

    Attributes:
        ollama_base_url: Base URL for the Ollama API (e.g. http://localhost:11434).
        model: Ollama model name (e.g. gpt-oss:20b).
        temperature: Default sampling temperature for LLM calls.
    """

    def __init__(self, ollama_base_url: str, model: str, temperature: float):
        self.ollama_base_url = ollama_base_url.rstrip("/")
        self.model = model
        self.temperature = temperature

    # ── Ollama API ─────────────────────────────────────────────────────

    def _call_ollama(
        self,
        system_prompt: str,
        user_content: str,
        schema: dict,
        temperature: float,
        timeout: int | None = None,
    ) -> dict:
        """Send a chat request to the Ollama ``/api/chat`` endpoint and return
        the parsed JSON from the response.

        Args:
            system_prompt: System message content (instructions).
            user_content: User message content (chapter text).
            schema: JSON schema dict for the ``format`` parameter.
            temperature: Sampling temperature.
            timeout: Request timeout in seconds.  Defaults to 120 s.

        Returns:
            Parsed JSON object (dict) from the model response.

        Raises:
            SpeakerIdentificationError: On connection errors, timeouts, or
                if the response cannot be parsed as JSON.
        """
        if timeout is None:
            timeout = _SEGMENTATION_TIMEOUT

        url = f"{self.ollama_base_url}/api/chat"
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content},
            ],
            "stream": False,
            "options": {"temperature": temperature},
            "format": schema,
            "think": False,
        }

        try:
            resp = requests.post(url, json=payload, timeout=timeout)
            resp.raise_for_status()
        except requests.ConnectionError as exc:
            raise SpeakerIdentificationError(
                f"Cannot connect to Ollama at {self.ollama_base_url}. "
                "Is the Ollama service running?"
            ) from exc
        except requests.Timeout as exc:
            raise SpeakerIdentificationError(
                f"Ollama request timed out after {timeout}s."
            ) from exc
        except requests.HTTPError as exc:
            raise SpeakerIdentificationError(
                f"Ollama returned HTTP {resp.status_code}: {resp.text[:200]}"
            ) from exc

        # The /api/chat response has a "message" field with "content" key.
        body = resp.json()
        raw_text = body.get("message", {}).get("content", "")

        try:
            return json.loads(raw_text)
        except json.JSONDecodeError as exc:
            raise SpeakerIdentificationError(
                f"Ollama returned invalid JSON: {raw_text[:300]}"
            ) from exc

    def _call_ollama_with_retry(
        self,
        system_prompt: str,
        user_content: str,
        schema: dict,
        temperature: float,
        timeout: int | None = None,
    ) -> dict:
        """Call Ollama, retrying once at a higher temperature on JSON failure.

        On the first attempt the provided *temperature* is used.  If the
        response is not valid JSON, a single retry is made at
        ``_RETRY_TEMPERATURE`` (0.2).
        """
        try:
            return self._call_ollama(
                system_prompt, user_content, schema, temperature, timeout=timeout
            )
        except SpeakerIdentificationError as first_err:
            if "invalid JSON" not in str(first_err):
                raise  # connection / timeout errors are not retryable here
            logger.warning(
                "First Ollama call returned invalid JSON; retrying at temperature %.1f\n"
                "  Raw response: %s",
                _RETRY_TEMPERATURE,
                first_err,
            )
            try:
                return self._call_ollama(
                    system_prompt, user_content, schema,
                    _RETRY_TEMPERATURE, timeout=timeout,
                )
            except SpeakerIdentificationError as second_err:
                logger.error(
                    "Second Ollama call also returned invalid JSON.\n"
                    "  Attempt 1: %s\n"
                    "  Attempt 2: %s",
                    first_err,
                    second_err,
                )
                raise SpeakerIdentificationError(
                    f"Ollama returned invalid JSON on both attempts.\n"
                    f"  Attempt 1: {first_err}\n"
                    f"  Attempt 2: {second_err}"
                ) from first_err

    # ── Pass 1: Roster extraction ──────────────────────────────────────

    def extract_roster(self, chapter_text: str) -> list[dict]:
        """Extract the speaker roster from *chapter_text* (Pass 1).

        Returns a list of ``{"name": str, "description": str}`` dicts.
        """
        system_prompt = (
            "/no_think\n"
            "You are a text analysis assistant. Read the following chapter and identify\n"
            "every character who speaks dialogue. Return ONLY a JSON object with no\n"
            "additional text.\n"
            "\n"
            "Rules:\n"
            "- Include only characters who actually speak quoted dialogue\n"
            "- Use the character's most specific name used in the text\n"
            '  (prefer "Kael" over "the elf" if both refer to the same character)\n'
            "- If a character speaks but is never named, assign a descriptive label\n"
            '  like "Unknown Guard" or "Mysterious Voice"\n'
            "- Do NOT include the narrator\n"
            "- If the text contains italicized inner monologue, identify the\n"
            "  character whose thoughts they are\n"
            "\n"
            "Return format:\n"
            "{\n"
            '  "speakers": [\n'
            '    {"name": "Kael", "description": "young elven ranger, male"},\n'
            '    {"name": "Elena", "description": "human mage, female, older"}\n'
            "  ]\n"
            "}\n"
        )

        user_content = f"Chapter text:\n---\n{chapter_text}\n---"

        data = self._call_ollama_with_retry(
            system_prompt, user_content, _ROSTER_SCHEMA,
            self.temperature, timeout=_ROSTER_TIMEOUT,
        )

        # Normalise: the model should return {"speakers": [...]}, but we
        # also accept a bare list for robustness.
        if isinstance(data, list):
            speakers = data
        else:
            speakers = data.get("speakers", [])

        # Ensure every entry has the required fields.
        result: list[dict] = []
        for entry in speakers:
            if isinstance(entry, dict) and "name" in entry:
                result.append(
                    {
                        "name": entry["name"],
                        "description": entry.get("description", ""),
                    }
                )
        return result

    # ── Pass 2: Segmentation ──────────────────────────────────────────

    def _build_segmentation_prompt(
        self,
        chapter_text: str,
        roster: list[dict],
        inner_monologue_mode: str,
        context: str | None = None,
    ) -> tuple[str, str]:
        """Build the segmentation prompts for Pass 2.

        Args:
            chapter_text: The text to segment.
            roster: Speaker roster from Pass 1.
            inner_monologue_mode: ``"narrator"`` or a character name.
            context: Optional trailing context from the previous chunk
                (used in chunked mode).

        Returns:
            A tuple of (system_prompt, user_content).
        """
        speakers_json = json.dumps(
            [{"name": s["name"], "description": s["description"]} for s in roster]
        )

        # Determine the inner monologue speaker label.
        if inner_monologue_mode == "narrator":
            im_speaker = "narrator"
        else:
            # "character" mode — use the first character in the roster as
            # the POV character (a reasonable default; the review UI lets
            # the user correct this).
            im_speaker = roster[0]["name"] if roster else "narrator"

        context_section = ""
        if context:
            context_section = (
                "\nFor context, here is the end of the preceding section "
                "(do NOT include this text in your output):\n"
                "---\n"
                f"{context}\n"
                "---\n"
            )

        system_prompt = (
            "/no_think\n"
            "You are a text segmentation assistant. Break the following chapter into\n"
            "ordered segments, where each segment is either narration or a specific\n"
            "character's dialogue.\n"
            "\n"
            f"Known speakers in this chapter: {speakers_json}\n"
            "\n"
            "Rules:\n"
            "- Every word of the original text must appear in exactly one segment.\n"
            "  Do not skip, summarize, or paraphrase any text.\n"
            '- Narration segments use speaker "narrator"\n'
            "- Dialogue segments use the character's name exactly as listed above\n"
            '- Dialogue tags (e.g., "he said angrily", "she whispered") belong in\n'
            "  NARRATOR segments, not the dialogue segment\n"
            "- Preserve the EXACT original text in each segment — do not modify wording\n"
            "- When dialogue is unattributed, use surrounding context to determine\n"
            '  the speaker. If truly ambiguous, use "narrator"\n'
            f'- Italicized inner monologue should use speaker "{im_speaker}"\n'
            "- Group dialogue like \"They all shouted\" stays as narrator\n"
            "\n"
            'Return a JSON object with a "segments" array:\n'
            "{\n"
            '  "segments": [\n'
            '    {"speaker": "narrator", "text": "The tavern fell silent as the door swung open."},\n'
            '    {"speaker": "Kael", "text": "We need to leave. Now."},\n'
            '    {"speaker": "narrator", "text": "he whispered, gripping the hilt of his sword."},\n'
            '    {"speaker": "Elena", "text": "Not without the map."}\n'
            "  ]\n"
            "}\n"
        )

        user_content = f"{context_section}\nChapter text:\n---\n{chapter_text}\n---"

        return system_prompt, user_content

    def _segment_single_pass(
        self,
        chapter_text: str,
        roster: list[dict],
        inner_monologue_mode: str,
    ) -> list[dict]:
        """Segment *chapter_text* in a single Ollama call (Pass 2).

        Returns a list of ``{"speaker": str, "text": str}`` dicts.
        """
        system_prompt, user_content = self._build_segmentation_prompt(
            chapter_text, roster, inner_monologue_mode
        )
        data = self._call_ollama_with_retry(
            system_prompt, user_content, _SEGMENTATION_SCHEMA,
            self.temperature, timeout=_SEGMENTATION_TIMEOUT,
        )

        return self._parse_segments(data)

    def _segment_chunked(
        self,
        chapter_text: str,
        roster: list[dict],
        inner_monologue_mode: str,
        chunk_size: int,
    ) -> list[dict]:
        """Segment a long chapter by splitting at natural breaks and
        processing each chunk with context carryover.

        Args:
            chapter_text: Full chapter text.
            roster: Speaker roster from Pass 1.
            inner_monologue_mode: ``"narrator"`` or ``"character"``.
            chunk_size: Maximum characters per chunk.

        Returns:
            Combined list of ``{"speaker": str, "text": str}`` dicts.
        """
        chunks = self._split_at_scene_breaks(chapter_text, max_chars=chunk_size)

        all_segments: list[dict] = []
        context_tail: str | None = None

        for chunk in chunks:
            system_prompt, user_content = self._build_segmentation_prompt(
                chunk, roster, inner_monologue_mode, context=context_tail
            )
            data = self._call_ollama_with_retry(
                system_prompt, user_content, _SEGMENTATION_SCHEMA,
                self.temperature, timeout=_SEGMENTATION_TIMEOUT,
            )
            segments = self._parse_segments(data)
            all_segments.extend(segments)

            # Keep the last N characters of this chunk as context for the
            # next chunk.
            context_tail = chunk[-_CONTEXT_CARRYOVER_CHARS:]

        return all_segments

    def segment_chapter(
        self,
        chapter_text: str,
        roster: list[dict],
        inner_monologue_mode: str,
        max_single_pass_chars: int,
    ) -> list[dict]:
        """Segment *chapter_text* into speaker-attributed segments (Pass 2).

        Tries a single-pass segmentation first.  If the text exceeds
        *max_single_pass_chars*, falls back to chunked processing.

        Returns a list of ``{"speaker": str, "text": str}`` dicts.
        """
        if len(chapter_text) <= max_single_pass_chars:
            return self._segment_single_pass(
                chapter_text, roster, inner_monologue_mode
            )
        else:
            logger.info(
                "Chapter text (%d chars) exceeds single-pass limit (%d); "
                "using chunked segmentation.",
                len(chapter_text),
                max_single_pass_chars,
            )
            # Use a chunk size that is a fraction of the single-pass limit
            # to leave room for the prompt overhead.
            chunk_size = max_single_pass_chars // 4 or 8000
            return self._segment_chunked(
                chapter_text, roster, inner_monologue_mode, chunk_size
            )

    # ── Text splitting ─────────────────────────────────────────────────

    def _split_at_scene_breaks(self, text: str, max_chars: int) -> list[str]:
        """Split *text* at natural boundaries, ensuring no chunk exceeds
        *max_chars*.

        Break-point priority (highest → lowest):
          1. Scene break markers (``***``, ``---``, ``===``)
          2. Double newlines (paragraph boundaries)
          3. Single newlines

        Each returned chunk is stripped of leading/trailing whitespace.
        Empty chunks are omitted.
        """
        if len(text) <= max_chars:
            stripped = text.strip()
            return [stripped] if stripped else []

        # Collect candidate break positions with priorities.
        # Each entry is (position, priority) where lower priority number
        # means the break is preferred.
        breaks: list[tuple[int, int]] = []

        # Priority 1: scene break markers
        for m in _SCENE_BREAK_RE.finditer(text):
            breaks.append((m.start(), 1))

        # Priority 2: double newlines
        for m in re.finditer(r"\n\s*\n", text):
            breaks.append((m.start(), 2))

        # Priority 3: single newlines
        for m in re.finditer(r"\n", text):
            breaks.append((m.start(), 3))

        # Sort by position, then by priority (prefer higher-priority at
        # the same position).
        breaks.sort(key=lambda bp: (bp[0], bp[1]))

        chunks: list[str] = []
        start = 0

        while start < len(text):
            # If the remaining text fits, take it all.
            if len(text) - start <= max_chars:
                chunk = text[start:].strip()
                if chunk:
                    chunks.append(chunk)
                break

            # Find the best break point within the allowed window.
            window_end = start + max_chars
            best_pos: int | None = None
            best_priority = 999

            for pos, priority in breaks:
                if pos <= start:
                    continue
                if pos > window_end:
                    break
                # Prefer higher-priority (lower number) breaks, and among
                # equal priorities prefer the one closest to the window end
                # (to make chunks as large as possible).
                if priority < best_priority or (
                    priority == best_priority
                    and (best_pos is None or pos > best_pos)
                ):
                    best_pos = pos
                    best_priority = priority

            if best_pos is not None:
                chunk = text[start:best_pos].strip()
                if chunk:
                    chunks.append(chunk)
                # Advance past the break (skip the break marker itself).
                # Find the end of the break marker / whitespace.
                next_start = best_pos
                while next_start < len(text) and text[next_start] in " \t\n\r":
                    next_start += 1
                # If we landed on a scene break marker, skip past it.
                scene_match = _SCENE_BREAK_RE.match(text[best_pos:])
                if scene_match:
                    next_start = best_pos + scene_match.end()
                    # Also skip any trailing whitespace after the marker.
                    while next_start < len(text) and text[next_start] in " \t\n\r":
                        next_start += 1
                start = next_start
            else:
                # No natural break found — hard-split at max_chars.
                chunk = text[start : start + max_chars].strip()
                if chunk:
                    chunks.append(chunk)
                start += max_chars

        return chunks

    # ── Helpers ────────────────────────────────────────────────────────

    @staticmethod
    def _parse_segments(data: dict | list) -> list[dict]:
        """Normalise the LLM response into a list of segment dicts.

        Accepts either a bare JSON array or an object with a
        ``"segments"`` key.
        """
        if isinstance(data, list):
            segments_raw = data
        elif isinstance(data, dict):
            # Try common wrapper keys.
            for key in ("segments", "result", "data"):
                if key in data and isinstance(data[key], list):
                    segments_raw = data[key]
                    break
            else:
                segments_raw = []
        else:
            segments_raw = []

        result: list[dict] = []
        for entry in segments_raw:
            if isinstance(entry, dict) and "speaker" in entry and "text" in entry:
                result.append(
                    {"speaker": entry["speaker"], "text": entry["text"]}
                )
        return result
