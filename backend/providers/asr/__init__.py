"""ASR / Forced-Alignment provider adapters for Stage 5 (`05_timeline_compiled.json`)."""

from .base import (
    AlignerToken,
    AsrAlignerProvider,
    AsrError,
    AsrNoRedirectHandler,
    scrub_asr_secret,
    validate_asr_endpoint_url,
)
from .qwen3_aligner import DEFAULT_QWEN_ALIGNER_API_URL, DEFAULT_QWEN_ALIGNER_MODEL, Qwen3ForcedAlignerAdapter
from .synthetic_aligner import SyntheticDevAlignerAdapter


from backend.providers.asr.transcribe import (
    AsrTranscriptionProvider,
    DevStubAsrProvider,
    OpenAICompatAsrProvider,
    Qwen3AsrLocalProvider,
    TranscriptResult,
    TranscriptSegment,
    create_asr_transcriber,
    is_qwen3_asr_installed,
)

__all__ = [
    "AlignerToken",
    "AsrAlignerProvider",
    "AsrError",
    "AsrNoRedirectHandler",
    "DEFAULT_QWEN_ALIGNER_API_URL",
    "DEFAULT_QWEN_ALIGNER_MODEL",
    "Qwen3ForcedAlignerAdapter",
    "SyntheticDevAlignerAdapter",
    "scrub_asr_secret",
    "validate_asr_endpoint_url",
    "AsrTranscriptionProvider",
    "DevStubAsrProvider",
    "OpenAICompatAsrProvider",
    "Qwen3AsrLocalProvider",
    "TranscriptResult",
    "TranscriptSegment",
    "create_asr_transcriber",
    "is_qwen3_asr_installed",
]
