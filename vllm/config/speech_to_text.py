# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from vllm.config.utils import config

if TYPE_CHECKING:
    import numpy as np

    from vllm.config.model import ModelConfig


@dataclass
class SpeechToTextParams:
    """All parameters consumed by `get_generation_prompt()`.

    `TranscriptionRequest.build_stt_params()` constructs this object,
    mapping API-level fields into typed attributes.  Models only receive
    this object, so new parameters can be added here without changing the
    `get_generation_prompt` signature.
    """

    audio: np.ndarray
    """Resampled audio waveform for a single chunk."""

    stt_config: SpeechToTextConfig
    """Server-level speech-to-text configuration."""

    model_config: ModelConfig
    """Model configuration."""

    language: str | None = None
    """ISO 639-1 language code (validated / auto-detected)."""

    hotwords: str | None = None
    """
    hotwords refers to a list of important words or phrases that the model
    should pay extra attention to during transcription.
    """

    task_type: str = "transcribe"
    """`"transcribe"` or `"translate"`."""

    request_prompt: str = ""
    """Optional text prompt to guide the model."""

    previous_text: str = ""
    """Transcript of the previous audio chunk, fed back as decoder context.

    Empty for the first chunk. Models opt in by setting
    ``supports_previous_chunk_context`` and consuming this field in
    ``get_generation_prompt()``.
    """

    to_language: str | None = None
    """Target language for translation (model-dependent)."""

    transcript_mode: str | None = None
    """Transcript style, e.g. `"verbatim"` or `"clean"` (model-dependent,
    validated by `SupportsTranscription.validate_transcript_mode`)."""

    extra_args: dict[str, str | int | float | list[str | int | float]] | None = None
    """Request extensions supplied through vllm_xargs."""


@config
class SpeechToTextConfig:
    """Configuration for speech-to-text models."""

    sample_rate: float = 16_000
    """Sample rate (Hz) to resample input audio to. Most speech models expect
    16kHz audio input. The input audio will be automatically resampled to this
    rate before processing."""

    audio_resample_method: Literal["pyav", "scipy", "soxr", "torchaudio"] | None = None
    """Optional resampler applied after decoding at the native sample rate.
    None preserves the audio decoder's default resampling behavior."""

    max_audio_clip_s: int | None = 30
    """Maximum duration in seconds for a single audio clip without chunking.
    Audio longer than this will be split into smaller chunks if
    `allow_audio_chunking` evaluates to True, otherwise it will be rejected. 
    `None` means audio duration can be unlimited and won't be chunked."""

    overlap_chunk_second: int = 1
    """Overlap duration in seconds between consecutive audio chunks when
    splitting long audio. This helps maintain context across chunk boundaries
    and improves transcription quality at split points."""

    min_energy_split_window_size: int | None = 1600
    """Window size in samples for finding low-energy (quiet) regions to split
    audio chunks. The algorithm looks for the quietest moment within this
    window to minimize cutting through speech. Default 1600 samples ≈ 100ms
    at 16kHz. If None, no chunking will be done."""

    enable_previous_chunk_context: bool = False
    """Feed each chunk's transcript into the next chunk's decoder prompt as
    previous context (Whisper-style ``<|startofprev|>``). Only takes effect
    for models that declare ``supports_previous_chunk_context``. Chunks must
    be generated serially when this is enabled, so it increases total latency
    but improves continuity on long audio. Off by default."""

    previous_context_max_tokens: int = 200
    """Maximum number of tokens kept from the previous chunk's transcript.
    Whisper's decoder prompt is bounded to 224 tokens; keeping this below that
    leaves room for language/task markers and the user-supplied prompt."""

    @property
    def allow_audio_chunking(self) -> bool:
        return (
            self.min_energy_split_window_size is not None
            and self.max_audio_clip_s is not None
        )
