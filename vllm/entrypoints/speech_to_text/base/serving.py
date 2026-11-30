# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import asyncio
import io
import math
import time
import zlib
from collections.abc import AsyncGenerator, Callable, Sequence, Set
from concurrent.futures import ThreadPoolExecutor
from functools import cached_property
from typing import Final, Literal, TypeAlias, TypeVar, cast

import numpy as np
from fastapi import Request
from transformers import PreTrainedTokenizerBase

import vllm.envs as envs
from vllm.engine.protocol import EngineClient
from vllm.entrypoints.generate.base.protocol import (
    DeltaMessage,
    RequestResponseMetadata,
)
from vllm.entrypoints.generate.base.serving import GenerateBaseServing
from vllm.entrypoints.openai.models.serving import OpenAIServingModels
from vllm.entrypoints.serve.engine.protocol import ErrorResponse, UsageInfo
from vllm.entrypoints.serve.engine.types import SpeechToTextRequest
from vllm.entrypoints.serve.utils.api_utils import get_max_tokens
from vllm.entrypoints.serve.utils.request_logger import RequestLogger
from vllm.exceptions import VLLMValidationError
from vllm.inputs import EncoderDecoderInput, EngineInput, PromptType
from vllm.logger import init_logger
from vllm.logprobs import FlatLogprobs, Logprob
from vllm.model_executor.models import SupportsTranscription
from vllm.multimodal.audio import AudioResampler, get_audio_duration, split_audio
from vllm.multimodal.media.audio import load_audio
from vllm.outputs import RequestOutput
from vllm.renderers.inputs import DictPrompt, EncoderDecoderDictPrompt
from vllm.renderers.inputs.preprocess import parse_enc_dec_prompt, parse_model_prompt
from vllm.sampling_params import BeamSearchParams, SamplingParams
from vllm.tokenizers import get_tokenizer
from vllm.utils.async_utils import make_async_with_semaphore, merge_async_iterators

from ..transcription.protocol import (
    TranscriptionResponse,
    TranscriptionResponseDiarized,
    TranscriptionResponseStreamChoice,
    TranscriptionResponseVerbose,
    TranscriptionSegment,
    TranscriptionStreamResponse,
    TranscriptionWord,
)
from ..translation.protocol import (
    TranslationResponse,
    TranslationResponseStreamChoice,
    TranslationResponseVerbose,
    TranslationSegment,
    TranslationStreamResponse,
)

SpeechToTextResponse: TypeAlias = (
    TranscriptionResponse | TranslationResponse | TranscriptionResponseDiarized
)
SpeechToTextResponseVerbose: TypeAlias = (
    TranscriptionResponseVerbose | TranslationResponseVerbose
)
SpeechToTextSegment: TypeAlias = TranscriptionSegment | TranslationSegment
T = TypeVar("T", bound=SpeechToTextResponse)
V = TypeVar("V", bound=SpeechToTextResponseVerbose)
S = TypeVar("S", bound=SpeechToTextSegment)


ResponseType: TypeAlias = (
    TranscriptionResponse
    | TranslationResponse
    | TranscriptionResponseVerbose
    | TranscriptionResponseDiarized
    | TranslationResponseVerbose
)

logger = init_logger(__name__)


def asr_inter_chunk_separator(
    language: str | None, no_space_languages: Set[str]
) -> str:
    """Space to insert between ASR text chunks for streaming and non-streaming join.

    Languages in `no_space_languages` (e.g. Chinese, Japanese) use an empty
    separator; others use a single ASCII space.
    """
    return "" if language and language.lower() in no_space_languages else " "


# Punctuation that faster-whisper merges onto the neighbouring word
# (``prepend_punctuations`` / ``append_punctuations``, transcribe.py v1.2.1).
# A token made only of these, at the start or end of a word, is left out of the
# word's ``probability``: the word's text keeps it, but a hesitant comma should
# not make a confidently recognized word look uncertain.
_LEADING_PUNCTUATION = frozenset("\"'“¿([{-")
_TRAILING_PUNCTUATION = frozenset("\"'.。,，!！?？:：”)]}、")


def _is_punctuation(piece: str, marks: frozenset[str]) -> bool:
    text = piece.strip()
    return bool(text) and all(ch in marks for ch in text)


def _word_probability(pieces: list[str], probs: list[float | None]) -> float | None:
    """Mean probability of a word's tokens, leaving out punctuation-only tokens
    at its edges (internal ones, like the apostrophe in "don't", stay in).

    A word that is nothing but punctuation keeps the mean over all its tokens,
    so it still gets a score. Tokens with no known probability are skipped;
    `None` if none is known.
    """
    lo, hi = 0, len(pieces)
    while lo < hi and _is_punctuation(pieces[lo], _LEADING_PUNCTUATION):
        lo += 1
    while hi > lo and _is_punctuation(pieces[hi - 1], _TRAILING_PUNCTUATION):
        hi -= 1
    core = probs[lo:hi] if hi > lo else probs
    known = [p for p in core if p is not None]
    return sum(known) / len(known) if known else None


def _token_probability(
    log_probs: "FlatLogprobs | list[dict[int, Logprob]] | None",
    j: int,
    tid: int,
) -> float | None:
    """Probability of output token `j` (sampled id `tid`), if known.

    `log_probs` is aligned with the output tokens, one entry per sampled
    token, as `_get_verbose_segments` also reads it.
    """
    if log_probs is None or j >= len(log_probs):
        return None
    position = log_probs[j]
    entry = position.get(tid) if position is not None else None
    return None if entry is None else math.exp(entry.logprob)


class SpeechToTextBaseServing(GenerateBaseServing):
    """Base class for speech-to-text operations like transcription and
    translation."""

    def __init__(
        self,
        engine_client: EngineClient,
        models: OpenAIServingModels,
        *,
        request_logger: RequestLogger | None,
        return_tokens_as_token_ids: bool = False,
        task_type: Literal["transcribe", "translate"] = "transcribe",
        enable_force_include_usage: bool = False,
    ):
        super().__init__(
            engine_client=engine_client,
            models=models,
            request_logger=request_logger,
            return_tokens_as_token_ids=return_tokens_as_token_ids,
        )

        self.default_sampling_params = self.model_config.get_diff_sampling_param()
        self.task_type: Final = task_type

        self.asr_config = self.model_cls.get_speech_to_text_config(
            self.model_config, task_type
        )
        self.streaming_post_processor_cls = (
            self.model_cls.get_streaming_post_processor_cls()
        )

        self.enable_force_include_usage = enable_force_include_usage

        # Outputs that asked for word timestamps and got none. Counted so the
        # report can be logged sparsely instead of once per request.
        self._words_missing = 0

        self.max_audio_decode_duration_s: int = envs.VLLM_MAX_AUDIO_DECODE_DURATION_S
        self.max_audio_decode_bytes: int = envs.VLLM_MAX_AUDIO_DECODE_BYTES
        if self.model_cls.supports_segment_timestamp:
            self.tokenizer = cast(
                PreTrainedTokenizerBase,
                get_tokenizer(
                    tokenizer_name=self.model_config.tokenizer,
                    tokenizer_mode=self.model_config.tokenizer_mode,
                ),
            )

        if self.default_sampling_params:
            logger.info(
                "Overwriting default completion sampling param with: %s",
                self.default_sampling_params,
            )

        # setup preprocess resources
        # we keep separate thread pool for frontend preprocessing instead
        # of reusing the one from Renderer which showed lower throughput
        # https://github.com/vllm-project/vllm/pull/44612#issuecomment-4662757781
        num_audio_preprocess_workers = envs.VLLM_MAX_AUDIO_PREPROCESS_WORKERS
        self._preprocess_executor = ThreadPoolExecutor(
            max_workers=num_audio_preprocess_workers,
            thread_name_prefix="stt-preprocess",
        )
        self._decode_and_chunk_speech_async = make_async_with_semaphore(
            self._decode_and_chunk_speech, executor=self._preprocess_executor
        )

    @cached_property
    def model_cls(self) -> type[SupportsTranscription]:
        from vllm.model_executor.model_loader import get_model_cls

        model_cls = get_model_cls(self.model_config)
        return cast(type[SupportsTranscription], model_cls)

    def shutdown(self) -> None:
        self._preprocess_executor.shutdown(wait=False)

    def _decode_and_chunk_speech(
        self,
        audio_data: bytes,
    ) -> tuple[list[np.ndarray], float]:
        # Decode audio bytes.  For container formats (MP4, M4A, WebM) that
        # soundfile cannot detect from a BytesIO stream, _load_audio_bytes
        # transparently falls back to ffmpeg via an in-memory fd.
        # NOTE resample to model SR here for efficiency. This is also a
        # pre-requisite for chunking, as it assumes Whisper SR.
        try:
            resample_method = self.asr_config.audio_resample_method
            with io.BytesIO(audio_data) as buf:
                y, sr = load_audio(
                    buf,
                    sr=None if resample_method else self.asr_config.sample_rate,
                    mono=True,
                    max_duration_s=self.max_audio_decode_duration_s,
                    max_decode_bytes=self.max_audio_decode_bytes,
                )
            if resample_method:
                y = AudioResampler(
                    target_sr=self.asr_config.sample_rate, method=resample_method
                ).resample(y, orig_sr=sr)
                sr = self.asr_config.sample_rate
        except ValueError:
            raise
        except Exception as exc:
            raise ValueError("Invalid or unsupported audio file.") from exc

        duration = get_audio_duration(y=y, sr=sr)
        do_split_audio = self.asr_config.allow_audio_chunking and (
            self.asr_config.max_audio_clip_s is not None
            and duration > self.asr_config.max_audio_clip_s
        )

        if not do_split_audio:
            chunks = [y]
        else:
            assert self.asr_config.max_audio_clip_s is not None
            assert self.asr_config.min_energy_split_window_size is not None
            chunks = split_audio(
                audio_data=y,
                sample_rate=int(sr),
                max_clip_duration_s=self.asr_config.max_audio_clip_s,
                overlap_duration_s=self.asr_config.overlap_chunk_second,
                min_energy_window_size=self.asr_config.min_energy_split_window_size,
            )

        return chunks, duration

    async def _detect_language(
        self,
        audio_chunk: np.ndarray,
        request_id: str,
        data_parallel_rank: int | None = None,
    ) -> str:
        """Auto-detect the spoken language from an audio chunk.

        Delegates prompt construction and output parsing to the model class
        via `get_language_detection_prompt` and
        `parse_language_detection_output`.
        """
        prompt = self.model_cls.get_language_detection_prompt(
            audio_chunk,
            self.asr_config,
        )
        allowed_token_ids = self.model_cls.get_language_token_ids(
            self.tokenizer,
        )
        sampling_params = SamplingParams(
            max_tokens=1,
            temperature=0.0,
            allowed_token_ids=allowed_token_ids,
            watermarking=False,
        )

        result_generator = self.engine_client.generate(
            prompt,
            sampling_params,
            request_id,
            data_parallel_rank=data_parallel_rank,
        )

        try:
            final_output: RequestOutput
            async for final_output in result_generator:
                if final_output.finished:
                    break
        except asyncio.CancelledError:
            await asyncio.gather(
                self.engine_client.abort(request_id),
                return_exceptions=True,
            )
            raise

        token_ids = list(final_output.outputs[0].token_ids)
        lang = self.model_cls.parse_language_detection_output(
            token_ids,
            self.tokenizer,
        )

        logger.info("Auto-detected language: '%s'", lang)
        return lang

    async def _preprocess_speech_to_text(
        self,
        request: SpeechToTextRequest,
        audio_data: bytes,
        request_id: str,
        data_parallel_rank: int | None = None,
    ) -> tuple[list[EngineInput], float, list[float]]:
        # Validate request
        request.language = self.model_cls.validate_language(request.language)
        request.to_language = (
            self.model_cls.validate_language(request.to_language)
            if request.to_language
            else None
        )

        # Run cpu intensive preprocess step in a separate thread pool executor.
        chunks, duration = await self._decode_and_chunk_speech_async(audio_data)

        chunk_start_offsets: list[float] = [0.0]

        for chunk in chunks[:-1]:
            chunk_start_offsets.append(
                chunk_start_offsets[-1] + chunk.shape[-1] / self.asr_config.sample_rate
            )

        if request.language is None and getattr(
            self.model_cls, "supports_explicit_language_detection", False
        ):
            # Auto-detect language from the first chunk.
            request.language = await self._detect_language(
                chunks[0],
                f"{request_id}-lang_detect",
                data_parallel_rank=data_parallel_rank,
            )

        parsed_prompts: list[DictPrompt] = []
        for chunk in chunks:
            stt_params = request.build_stt_params(
                audio=chunk,
                stt_config=self.asr_config,
                model_config=self.model_config,
                task_type=self.task_type,
            )
            prompt = self.model_cls.get_generation_prompt(stt_params)
            parsed_prompts.append(self._parse_generation_prompt(request, prompt))

        engine_inputs = await self.renderer.render_cmpl_async(parsed_prompts)

        return engine_inputs, duration, chunk_start_offsets

    def _preprocess_verbose_prompt(self, prompt: EncoderDecoderDictPrompt):
        dec_prompt = prompt["decoder_prompt"]

        if not (isinstance(dec_prompt, dict) and "prompt" in dec_prompt):
            raise VLLMValidationError(
                "Expected decoder_prompt to contain text",
                parameter="decoder_prompt",
                value=type(dec_prompt).__name__,
            )

        dec_prompt["prompt"] = dec_prompt["prompt"].replace(
            "<|notimestamps|>", "<|0.00|>"
        )

        return prompt

    @staticmethod
    def _get_decoder_prompt_len(engine_inputs: list[EngineInput]) -> int:
        """Get the length of the decoder prompt. Currently we need to offset
        by the decoder prompt length when running beam search because the mm
        encoder is not currently cached and runs on decode calls; because of
        this, we need to make sure the redundant encoder calls won't exceed
        the context :(

        FIXME (Alex) - this will be removed in the very near future once the
        encoder/decoder caching is implemented.
        """
        input_len = 0
        assert len(engine_inputs) > 0
        first_input = engine_inputs[0]

        if first_input.get("type") == "enc_dec":
            first_input = cast(EncoderDecoderInput, first_input)
            input_len = len(first_input["decoder_prompt"]["prompt_token_ids"])

        return input_len

    def _get_verbose_segments(
        self,
        tokens: tuple,
        log_probs: FlatLogprobs | list[dict[int, Logprob]],
        request: SpeechToTextRequest,
        segment_class: type[SpeechToTextSegment],
        start_time: float = 0,
    ) -> list[SpeechToTextSegment]:
        """Convert tokens to verbose segments.

        This method expects the model to produce
        timestamps as tokens (similar to Whisper).
        If the tokens do not include timestamp information,
        the segments may not be generated correctly.

        Note: No_speech_prob field is not supported
        in this implementation and will be None. See docs for details.
        """
        BASE_OFFSET = 0.02
        init_token = self.tokenizer.encode("<|0.00|>", add_special_tokens=False)[0]
        if tokens[-1] == self.tokenizer.eos_token_id:
            tokens = tokens[:-1]

        tokens_with_start = (init_token,) + tokens
        segments: list[SpeechToTextSegment] = []
        last_timestamp_start = 0

        if tokens_with_start[-2] < init_token and tokens_with_start[-1] >= init_token:
            tokens_with_start = tokens_with_start + (tokens_with_start[-1],)
        avg_logprob = 0.0
        for idx in range(1, len(tokens_with_start)):
            # Timestamp tokens (e.g., <|0.00|>) are assumed to be sorted.
            # If the ordering is violated, this slicing may produce incorrect results.
            token = tokens_with_start[idx]
            if token >= init_token and tokens_with_start[idx - 1] >= init_token:
                sliced_timestamp_tokens = tokens_with_start[last_timestamp_start:idx]
                start_timestamp = sliced_timestamp_tokens[0] - init_token
                end_timestamp = sliced_timestamp_tokens[-1] - init_token
                text = self.tokenizer.decode(sliced_timestamp_tokens[1:-1])
                text_bytes = text.encode("utf-8")

                casting_segment = cast(
                    SpeechToTextSegment,
                    segment_class(
                        id=len(segments),
                        seek=int(start_time),
                        start=start_time + BASE_OFFSET * start_timestamp,
                        end=start_time + BASE_OFFSET * end_timestamp,
                        temperature=request.temperature,
                        text=text,
                        # The compression ratio measures
                        # how compressible the generated text is.
                        # A higher ratio indicates more repetitive content,
                        # which is a strong sign of hallucination in outputs.
                        compression_ratio=len(text_bytes)
                        / len(zlib.compress(text_bytes)),
                        tokens=sliced_timestamp_tokens[1:-1],
                        avg_logprob=avg_logprob / (idx - last_timestamp_start),
                    ),
                )
                segments.append(casting_segment)
                last_timestamp_start = idx
                avg_logprob = 0
            else:
                avg_logprob += log_probs[idx - 1][token].logprob
        return segments

    def _wants_word_timestamps(self, request: SpeechToTextRequest) -> bool:
        """Whether this request asked for word-level timestamps.

        Decided once and used twice: to opt the request into cross-attention
        capture + DTW in the worker, and to emit the words in the response. The
        two must agree, or the worker either wastes the work or never does it.
        """
        return (
            self.task_type == "transcribe"
            and request.response_format == "verbose_json"
            and "word" in (getattr(request, "timestamp_granularities", None) or [])
            and getattr(self.model_cls, "supports_word_timestamp", False)
        )

    def _wants_word_probabilities(self, request: SpeechToTextRequest) -> bool:
        """Whether word timestamps should also carry `probability`.

        Opt-in per request (`include_word_probabilities`): reading the sampled
        token's logprob is not free, so plain word-timestamp requests skip it.
        """
        return self._wants_word_timestamps(request) and bool(
            getattr(request, "include_word_probabilities", False)
        )

    def _needs_segments(self, request: SpeechToTextRequest) -> bool:
        """Whether this response has to carry segment-level detail.

        Segments need `logprobs=1` for `avg_logprob` and are cut on timestamp
        tokens, which the decoder prompt has to ask the model for
        (`_preprocess_verbose_prompt`). Word onsets need neither, so a
        word-only request can skip all of it.

        Note the default: `timestamp_granularities` is `[]`, *not*
        `["segment"]`, and a plain `verbose_json` request must still return
        segments -- gating on `"segment" in granularities` would drop them.
        """
        if request.response_format != "verbose_json":
            return False
        granularities = getattr(request, "timestamp_granularities", None) or []
        if not granularities or "segment" in granularities:
            return True
        # Word-only. Skip segments only if the words will really be produced;
        # otherwise (translation, or a model without word support) fall back
        # rather than answer with nothing at all.
        return not self._wants_word_timestamps(request)

    def _apply_verbose_params(
        self, request: SpeechToTextRequest, sampling_params: SamplingParams
    ) -> None:
        """Turn on only the sampling machinery this response format consumes."""
        if self._needs_segments(request):
            # Segment ``avg_logprob`` reads the sampled token's logprob.
            sampling_params.logprobs = 1
        elif self._wants_word_probabilities(request):
            # Word ``probability`` needs only the sampled token's logprob.
            # ``logprobs=0`` returns exactly that; ``1`` would also run a top-k
            # over the vocabulary (``compute_topk_scores``) for nothing.
            sampling_params.logprobs = 0

        if self._wants_word_timestamps(request) and not isinstance(
            sampling_params, BeamSearchParams
        ):
            # Opt in per *request*, not just per server: the worker captures
            # cross-attention and runs the DTW only for requests carrying this
            # flag, so the rest never pay the readout.
            extra_args = dict(sampling_params.extra_args or {})
            extra_args["word_timestamps"] = True
            sampling_params.extra_args = extra_args

    def _parse_generation_prompt(
        self, request: SpeechToTextRequest, prompt: PromptType
    ) -> DictPrompt:
        """Parse the model's prompt, asking for timestamp tokens only if needed.

        `_preprocess_verbose_prompt` swaps `<|notimestamps|>` for
        `<|0.00|>`, asking the model to emit timestamp tokens, and only segment
        cutting reads those. A word-only request therefore keeps the prompt the
        model built -- byte for byte the one `json` uses -- which also keeps
        models never trained on timestamp tokens in their normal decode regime.
        """
        if self._needs_segments(request):
            return self._preprocess_verbose_prompt(parse_enc_dec_prompt(prompt))
        return parse_model_prompt(self.model_config, prompt)

    def _group_words(
        self,
        token_ids: "Sequence[int]",
        token_times: list[float],
        start_offset: float,
        log_probs: "FlatLogprobs | list[dict[int, Logprob]] | None" = None,
    ) -> "list[TranscriptionWord]":
        """Group generated tokens into words with (start, end) seconds from the
        per-position onset times computed by the worker's cross-attention DTW.

        With `log_probs`, each word also carries `probability`: the mean
        probability of its tokens as sampled, over the full vocabulary, leaving
        out punctuation-only tokens at the word's edges (`_word_probability`).
        Without `log_probs` it is `None`.
        """
        tok = self.tokenizer
        ts_begin = cast(int, tok.convert_tokens_to_ids("<|0.00|>"))
        specials = set(tok.all_special_ids)
        n_prompt = max(len(token_times) - len(token_ids), 0)
        raw: list[tuple[str, float, float, list[str], list[float | None]]] = []
        cur: str = ""
        cur_start: float | None = None
        cur_pieces: list[str] = []
        cur_probs: list[float | None] = []
        prev_end: float = 0.0
        for j, tid in enumerate(token_ids):
            pos = n_prompt + j
            if pos + 1 >= len(token_times):
                break
            tid = int(tid)
            if tid in specials or tid >= ts_begin:
                continue
            piece = str(tok.decode([tid]))
            s, e = float(token_times[pos]), float(token_times[pos + 1])
            if piece.startswith(" ") and cur:
                assert cur_start is not None
                raw.append((cur.strip(), cur_start, prev_end, cur_pieces, cur_probs))
                cur, cur_start, cur_pieces, cur_probs = "", None, [], []
            if cur_start is None:
                cur_start = s
            cur += piece
            prev_end = e
            cur_pieces.append(piece)
            cur_probs.append(_token_probability(log_probs, j, tid))
        if cur:
            assert cur_start is not None
            raw.append((cur.strip(), cur_start, prev_end, cur_pieces, cur_probs))

        words: list[TranscriptionWord] = []
        last = 0.0
        for word, s, e, pieces, probs in raw:
            s = max(s, last)
            e = max(e, s)
            words.append(
                TranscriptionWord(
                    word=word,
                    start=round(start_offset + s, 2),
                    end=round(start_offset + e, 2),
                    probability=(
                        None if log_probs is None else _word_probability(pieces, probs)
                    ),
                )
            )
            last = s
        return words

    def _collect_output_parts(
        self,
        output,
        *,
        request: SpeechToTextRequest,
        segment_class: type[SpeechToTextSegment],
        start_time: float,
        need_segments: bool,
        want_words: bool,
    ) -> "tuple[list[SpeechToTextSegment], list[str], list[TranscriptionWord]]":
        """Split one engine output into its segments, text parts and words."""
        segments: list[SpeechToTextSegment] = []
        words: list[TranscriptionWord] = []

        if need_segments:
            assert output.logprobs
            segments = self._get_verbose_segments(
                tokens=tuple(output.token_ids),
                segment_class=segment_class,
                request=request,
                start_time=start_time,
                log_probs=output.logprobs,
            )
            # verbose_json rebuilds ``text`` from the segments it just cut.
            text_parts = [segment.text for segment in segments]
        elif request.response_format == "diarized_json":
            text_parts = [output.text]
        else:
            # Nothing to rebuild ``text`` from, so take it where the ``json`` and
            # ``text`` formats take it. Skipping this returns word timestamps
            # alongside an empty ``text``, which every text consumer downstream
            # then silently drops.
            text_parts = [
                self.model_cls.post_process_output(output.text, self.model_config)
            ]

        if want_words:
            words = self._collect_words(
                output,
                start_time,
                with_probability=self._wants_word_probabilities(request),
            )

        return segments, text_parts, words

    def _collect_words(
        self, output, start_time: float, with_probability: bool = False
    ) -> "list[TranscriptionWord]":
        """Group one output's onsets into words, warning when none come out.

        `with_probability` hands the output's logprobs to the grouping. It is
        decided by the request, not by whether logprobs exist: a request that
        also asked for segments has them, but did not ask for word scores.

        `words: null` is indistinguishable from audio that had no speech, so
        the miss is only visible in the log. Outputs holding no word tokens are
        silence, not a failure, and the warning is logged on a power-of-two
        schedule to bound a systematic failure to a few lines.
        """
        words = (
            []
            if output.word_align is None
            else self._group_words(
                output.token_ids,
                output.word_align,
                start_time,
                output.logprobs if with_probability else None,
            )
        )
        num_word_tokens = self._count_word_tokens(output.token_ids)
        if words or not num_word_tokens:
            return words

        self._words_missing += 1
        if self._words_missing & (self._words_missing - 1) == 0:
            reason = (
                "the engine returned no word alignment (the request never got a "
                "capture slot, or did not finish in a way the readout recognises)"
                if output.word_align is None
                else f"{len(output.word_align)} onset(s) came back but no words "
                "could be grouped from them"
            )
            logger.warning(
                "Word timestamps were requested but not produced for an output "
                "holding %d word token(s): %s. %d output(s) affected so far.",
                num_word_tokens,
                reason,
                self._words_missing,
            )
        return words

    def _count_word_tokens(self, token_ids: "Sequence[int]") -> int:
        """How many generated tokens could have become words.

        Specials and timestamp tokens cannot, so an output made only of those is
        silence, not a failure.
        """
        ts_begin = cast(int, self.tokenizer.convert_tokens_to_ids("<|0.00|>"))
        specials = set(self.tokenizer.all_special_ids)
        return sum(
            1 for tid in token_ids if int(tid) not in specials and int(tid) < ts_begin
        )

    async def _create_speech_to_text(
        self,
        audio_data: bytes,
        request: SpeechToTextRequest,
        raw_request: Request,
        response_class: type[ResponseType],
        stream_generator_method: Callable[..., AsyncGenerator[str, None]],
    ) -> T | V | AsyncGenerator[str, None] | ErrorResponse:
        """Base method for speech-to-text operations like transcription and
        translation."""
        if request.stream and request.use_beam_search:
            return self.create_error_response(
                "Streaming is not currently supported with beam search"
            )

        error_check_ret = await self._check_model(request)
        if error_check_ret is not None:
            return error_check_ret

        if not request.model:
            request.model = self.models.model_name()

        self._preflight()

        if request.response_format not in [
            "text",
            "json",
            "verbose_json",
            "diarized_json",
        ]:
            return self.create_error_response(
                "Currently only support response_format: "
                "`text`, `json`, `verbose_json` or `diarized_json`"
            )

        if (
            request.response_format == "verbose_json"
            and not self.model_cls.supports_segment_timestamp
        ):
            return self.create_error_response(
                f"Currently do not support verbose_json for {request.model}"
            )

        if (
            request.response_format == "diarized_json"
            and not self.model_cls.supports_diarized_transcription
        ):
            return self.create_error_response(
                f"Currently do not support diarized_json for {request.model}"
            )

        if request.response_format == "verbose_json" and request.stream:
            return self.create_error_response(
                "verbose_json format doesn't support streaming case"
            )
        request_id = f"{self.task_type}-{self._base_request_id(raw_request)}"

        request_metadata = RequestResponseMetadata(request_id=request_id)
        if raw_request:
            raw_request.state.request_metadata = request_metadata

        lora_request = self._maybe_get_adapters(request)

        data_parallel_rank = self._get_data_parallel_rank(raw_request)

        (
            engine_inputs,
            duration_s,
            chunk_start_offsets,
        ) = await self._preprocess_speech_to_text(
            request=request,
            audio_data=audio_data,
            request_id=request_id,
            data_parallel_rank=data_parallel_rank,
        )

        # Schedule the request and get the result generator.
        max_model_len = self.model_config.max_model_len
        list_result_generator: list[AsyncGenerator[RequestOutput, None]] | None = None

        input_len = (
            SpeechToTextBaseServing._get_decoder_prompt_len(engine_inputs)
            if request.use_beam_search
            else 0
        )

        # Unlike most decoder-only models, whisper generation length is not
        # constrained by the size of the input audio, which is mapped to a
        # fixed-size log-mel-spectogram. Still, allow for fewer tokens to be
        # generated by respecting the extra completion tokens arg.
        # A checkpoint's default output limit is for a chunk, not a whole recording
        is_chunked = self.asr_config.max_audio_clip_s is not None
        max_tokens = get_max_tokens(
            max_model_len,
            request.max_completion_tokens,
            input_len,
            self.default_sampling_params if is_chunked else {},
        )

        if request.use_beam_search:
            sampling_params = request.to_beam_search_params(
                max_tokens, self.default_sampling_params
            )
        else:
            sampling_params = request.to_sampling_params(
                max_tokens,
                self.default_sampling_params,
            )

        self._apply_verbose_params(request, sampling_params)

        engine_request_ids = [
            request_id if len(engine_inputs) == 1 else f"{request_id}-{idx}"
            for idx in range(len(engine_inputs))
        ]
        list_result_generator = []
        try:
            for request_id_item, engine_input in zip(engine_request_ids, engine_inputs):
                self._log_inputs(
                    request_id_item,
                    engine_input,
                    params=sampling_params,
                    lora_request=lora_request,
                )

                trace_headers = (
                    None
                    if raw_request is None
                    else await self._get_trace_headers(raw_request.headers)
                )

                if isinstance(sampling_params, BeamSearchParams):
                    generator = self.beam_search(
                        prompt=engine_input,
                        params=sampling_params,
                        request_id=request_id_item,
                        lora_request=lora_request,
                        trace_headers=trace_headers,
                        data_parallel_rank=data_parallel_rank,
                    )
                else:
                    generator = self.engine_client.generate(
                        engine_input,
                        sampling_params,
                        request_id_item,
                        lora_request=lora_request,
                        trace_headers=trace_headers,
                        data_parallel_rank=data_parallel_rank,
                    )

                list_result_generator.append(generator)
        except asyncio.CancelledError:
            logger.info(
                "Request %s cancelled; aborting %d transcription engine request(s).",
                request_id,
                len(engine_request_ids),
            )
            await asyncio.gather(
                self.engine_client.abort(engine_request_ids),
                return_exceptions=True,
            )
            raise

        separator = asr_inter_chunk_separator(
            request.language, self.model_cls.no_space_languages
        )

        if request.stream:
            return stream_generator_method(
                request,
                list_result_generator,
                request_id,
                request_metadata,
                duration_s,
                separator,
            )
        # Non-streaming response.
        try:
            assert list_result_generator is not None
            chunk_segment_parts: list[list[SpeechToTextSegment]] = [
                [] for _ in list_result_generator
            ]
            chunk_text_parts: list[list[str]] = [[] for _ in list_result_generator]
            # Word-level timestamps (opt-in), grouped from the worker's onsets.
            want_words = self._wants_word_timestamps(request)
            need_segments = self._needs_segments(request)
            chunk_word_parts: list[list[TranscriptionWord]] = [
                [] for _ in list_result_generator
            ]
            segments_types: dict[str, type[SpeechToTextSegment]] = {
                "transcribe": TranscriptionSegment,
                "translate": TranslationSegment,
            }
            segment_class: type[SpeechToTextSegment] = segments_types[self.task_type]
            chunk_size_in_s = self.asr_config.max_audio_clip_s
            if chunk_size_in_s is None:
                assert len(list_result_generator) == 1, (
                    "`max_audio_clip_s` is set to None, audio cannot be chunked"
                )
            assert len(chunk_start_offsets) == len(list_result_generator)
            result_generator = merge_async_iterators(*list_result_generator)
            async for idx, op in result_generator:
                segments, text_parts, words = self._collect_output_parts(
                    op.outputs[0],
                    request=request,
                    segment_class=segment_class,
                    start_time=chunk_start_offsets[idx],
                    need_segments=need_segments,
                    want_words=want_words,
                )
                chunk_segment_parts[idx].extend(segments)
                chunk_text_parts[idx].extend(text_parts)
                chunk_word_parts[idx].extend(words)
            # ``None`` rather than ``[]`` when segments were not requested, so the
            # response says "not asked for" instead of "none found".
            total_segments = (
                [
                    segment
                    for segment_parts in chunk_segment_parts
                    for segment in segment_parts
                ]
                if need_segments
                else None
            )
            total_words = [
                word for word_parts in chunk_word_parts for word in word_parts
            ]
            text_parts = [text for text_part in chunk_text_parts for text in text_part]
            text = separator.join(text_parts)
            if self.task_type == "transcribe":
                final_response: ResponseType
                # add usage in TranscriptionResponse.
                usage = {
                    "type": "duration",
                    # rounded up as per openAI specs
                    "seconds": int(math.ceil(duration_s)),
                }
                if request.response_format == "diarized_json":
                    diarized_segments = self.model_cls.parse_diarized_transcript(
                        text, self.model_config
                    )
                    if not diarized_segments:
                        return self.create_error_response(
                            "Model output did not contain a valid diarized transcript"
                        )
                    final_response = cast(
                        T,
                        TranscriptionResponseDiarized(
                            duration=duration_s,
                            text=separator.join(
                                segment.text for segment in diarized_segments
                            ),
                            segments=[
                                {
                                    "id": f"seg_{index}",
                                    "start": segment.start,
                                    "end": segment.end,
                                    "text": segment.text,
                                    "speaker": segment.speaker,
                                }
                                for index, segment in enumerate(diarized_segments)
                            ],
                            usage=usage,
                        ),
                    )
                elif request.response_format != "verbose_json":
                    final_response = cast(
                        T, TranscriptionResponse(text=text, usage=usage)
                    )
                else:
                    final_response = cast(
                        V,
                        TranscriptionResponseVerbose(
                            text=text,
                            language=request.language,
                            duration=duration_s,
                            segments=total_segments,
                            words=total_words or None,
                        ),
                    )
            else:
                # no usage in response for translation task
                if request.response_format != "verbose_json":
                    final_response = cast(T, TranslationResponse(text=text))
                else:
                    final_response = cast(
                        V,
                        TranslationResponseVerbose(
                            text=text,
                            language=request.language,
                            duration=duration_s,
                            segments=total_segments,
                        ),
                    )
            return final_response
        except asyncio.CancelledError:
            logger.info(
                "Request %s cancelled; aborting %d transcription engine request(s).",
                request_id,
                len(engine_request_ids),
            )
            await asyncio.gather(
                self.engine_client.abort(engine_request_ids),
                return_exceptions=True,
            )
            raise

    async def _speech_to_text_stream_generator(
        self,
        request: SpeechToTextRequest,
        list_result_generator: list[AsyncGenerator[RequestOutput, None]],
        request_id: str,
        request_metadata: RequestResponseMetadata,
        audio_duration_s: float,
        chunk_object_type: Literal["translation.chunk", "transcription.chunk"],
        response_stream_choice_class: type[TranscriptionResponseStreamChoice]
        | type[TranslationResponseStreamChoice],
        stream_response_class: type[TranscriptionStreamResponse]
        | type[TranslationStreamResponse],
        separator: str,
    ) -> AsyncGenerator[str, None]:
        created_time = int(time.time())
        model_name = request.model

        completion_tokens = 0
        num_prompt_tokens = 0

        include_usage = self.enable_force_include_usage or request.stream_include_usage
        include_continuous_usage = (
            request.stream_continuous_usage_stats
            if include_usage and request.stream_continuous_usage_stats
            else False
        )

        try:
            for result_generator in list_result_generator:
                beginning_of_chunk = True
                post_processor = self.streaming_post_processor_cls()
                async for res in result_generator:
                    # On first result.
                    if res.prompt_token_ids is not None:
                        num_prompt_tokens = len(res.prompt_token_ids)
                        if audio_tokens := self.model_cls.get_num_audio_tokens(
                            audio_duration_s, self.asr_config, self.model_config
                        ):
                            num_prompt_tokens += audio_tokens

                    # We need to do it here, because if there are exceptions in
                    # the result_generator, it needs to be sent as the FIRST
                    # response (by the try...catch).

                    # Just one output (n=1) supported.
                    assert len(res.outputs) == 1
                    output = res.outputs[0]

                    output_text = post_processor.process_delta(
                        output.text, output.finish_reason is not None
                    )

                    # dont add separator to the first chunk
                    if (
                        result_generator is not list_result_generator[0]
                        and beginning_of_chunk
                        and output_text
                    ):
                        output_text = separator + output_text
                        beginning_of_chunk = False

                    if output.finish_reason is None and not output_text:
                        completion_tokens += len(output.token_ids)
                        continue

                    delta_message = DeltaMessage(content=output_text)
                    completion_tokens += len(output.token_ids)

                    if output.finish_reason is None:
                        # Still generating, send delta update.
                        choice_data = response_stream_choice_class(delta=delta_message)
                    else:
                        # Model is finished generating.
                        choice_data = response_stream_choice_class(
                            delta=delta_message,
                            finish_reason=output.finish_reason,
                            stop_reason=output.stop_reason,
                        )

                    chunk = stream_response_class(
                        id=request_id,
                        object=chunk_object_type,
                        created=created_time,
                        choices=[choice_data],
                        model=model_name,
                    )

                    # handle usage stats if requested & if continuous
                    if include_continuous_usage:
                        chunk.usage = UsageInfo(
                            prompt_tokens=num_prompt_tokens,
                            completion_tokens=completion_tokens,
                            total_tokens=num_prompt_tokens + completion_tokens,
                        )

                    data = chunk.model_dump_json(exclude_unset=True)
                    yield f"data: {data}\n\n"

            # Once the final token is handled, if stream_options.include_usage
            # is sent, send the usage.
            if include_usage:
                final_usage = UsageInfo(
                    prompt_tokens=num_prompt_tokens,
                    completion_tokens=completion_tokens,
                    total_tokens=num_prompt_tokens + completion_tokens,
                )

                final_usage_chunk = stream_response_class(
                    id=request_id,
                    object=chunk_object_type,
                    created=created_time,
                    choices=[],
                    model=model_name,
                    usage=final_usage,
                )
                final_usage_data = final_usage_chunk.model_dump_json(
                    exclude_unset=True, exclude_none=True
                )
                yield f"data: {final_usage_data}\n\n"

            # report to FastAPI middleware aggregate usage across all choices
            request_metadata.final_usage_info = UsageInfo(
                prompt_tokens=num_prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=num_prompt_tokens + completion_tokens,
            )

        except Exception as e:
            logger.exception("Error in %s stream generator.", self.task_type)
            data = self.create_streaming_error_response(e)
            yield f"data: {data}\n\n"
        # Send the final done message after all response.n are finished
        yield "data: [DONE]\n\n"
