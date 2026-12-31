"""TTS provider adapters for Stage 4 (`FishAudioAdapter`, dev-only `EdgeTtsAdapter`)."""

from .base import (
    TtsError,
    TtsProvider,
    TtsRequest,
    TtsResult,
    build_chapter_tts_text,
    chapter_has_pron_overrides,
    validate_tts_endpoint_url,
)
from .edge_tts import EdgeTtsAdapter
from .fish_audio import DEFAULT_FISH_API_URL, DEFAULT_FISH_MODEL, FishAudioAdapter

__all__ = [
    "DEFAULT_FISH_API_URL",
    "DEFAULT_FISH_MODEL",
    "EdgeTtsAdapter",
    "FishAudioAdapter",
    "TtsError",
    "TtsProvider",
    "TtsRequest",
    "TtsResult",
    "build_chapter_tts_text",
    "chapter_has_pron_overrides",
    "validate_tts_endpoint_url",
]
