# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
from io import BytesIO

import httpx
import numpy as np
import pytest
import soundfile as sf
import transformers
from packaging.version import Version
from prometheus_client.parser import text_string_to_metric_families

from tests.utils import ROCM_EXTRA_ARGS, RemoteOpenAIServer
from vllm.assets.audio import AudioAsset
from vllm.multimodal.audio import AudioResampler
from vllm.multimodal.utils import encode_audio_url

MISTRAL_FORMAT_ARGS = [
    "--tokenizer_mode",
    "mistral",
    "--config_format",
    "mistral",
    "--load_format",
    "mistral",
]
MING_ASR_ARGS = [
    "--trust-remote-code",
    "--max-model-len",
    "8192",
    *(ROCM_EXTRA_ARGS or ["--max-num-seqs", "4"]),
    "--max-num-batched-tokens",
    "1024",
    "--logits-processors",
    "vllm.model_executor.models.ming_v3_asr_logits_processor:NoRepeatNGramLogitsProcessor",
]


@pytest.fixture
def ming_server(model_name, request):
    args = ["--enforce-eager", *MING_ASR_ARGS]
    options = getattr(request, "param", {})
    if options.get("enable_prefix_caching", False):
        args = [arg for arg in args if arg != "--no-enable-prefix-caching"]
        args.append("--enable-prefix-caching")
    with RemoteOpenAIServer(model_name, args) as remote:
        yield remote


@pytest.fixture(scope="module")
def ming_audio():
    base_url = (
        "https://raw.githubusercontent.com/inclusionAI/Ming-3.0-asr/"
        "6141e8c552815db724d8df0f72c9d865c547a1ea/examples/cases/audio/"
    )
    with httpx.Client() as client:
        clips = {}
        for name in (
            "chinese_common_voice.wav",
            "context_same_sentence_pcm16.wav",
        ):
            response = client.get(base_url + name)
            response.raise_for_status()
            clips[name] = response.content
        return clips


async def transcribe_and_check(
    client,
    model_name: str,
    file,
    *,
    language: str | None,
    expected_text: str,
    expected_seconds: int | None = None,
    case_sensitive: bool = False,
    response_format: str = "text",
    extra_body: dict | None = None,
):
    """Run a transcription request and assert the output contains
    *expected_text* and optionally that usage reports *expected_seconds*.

    Provides detailed failure messages with the actual transcription output.
    """
    transcription = await client.audio.transcriptions.create(
        model=model_name,
        file=file,
        language=language,
        response_format=response_format,
        temperature=0.0,
        extra_body=extra_body,
    )
    out = (
        json.loads(transcription)
        if isinstance(transcription, str)
        else transcription.model_dump()
    )
    out_text = out["text"]

    if case_sensitive:
        assert expected_text in out_text, (
            f"Expected {expected_text!r} in transcription output, got: {out_text!r}"
        )
    else:
        assert expected_text.lower() in out_text.lower(), (
            f"Expected {expected_text!r} (case-insensitive) in transcription "
            f"output, got: {out_text!r}"
        )

    if expected_seconds is not None:
        out_usage = out["usage"]
        assert out_usage["seconds"] == expected_seconds, (
            f"Expected {expected_seconds}s of audio, "
            f"got {out_usage['seconds']}s. Full usage: {out_usage!r}"
        )

    return out_text


async def transcription_token_usage(remote_server):
    async with httpx.AsyncClient() as client:
        response = await client.get(remote_server.url_for("metrics"))
        response.raise_for_status()
    names = ("vllm:request_prompt_tokens_sum", "vllm:request_generation_tokens_sum")
    samples = [
        sample
        for family in text_string_to_metric_families(response.text)
        for sample in family.samples
    ]
    return tuple(sum(s.value for s in samples if s.name == name) for name in names)


def check_diarized_stream_events(events, expected, usage_before, usage_after):
    """Delta-only clients must receive the same text as the completed transcript."""
    assert expected.segments
    assert [event.type for event in events] == [
        event_type
        for _ in expected.segments
        for event_type in ("transcript.text.delta", "transcript.text.segment")
    ] + ["transcript.text.done"]
    deltas = events[:-1:2]
    segments = events[1:-1:2]
    done = events[-1]
    assert [delta.segment_id for delta in deltas] == [s.id for s in segments]
    assert [delta.delta for delta in deltas] == [
        (" " if index else "") + segment.text for index, segment in enumerate(segments)
    ]
    assert [segment.model_dump() for segment in segments] == [
        segment.model_dump() for segment in expected.segments
    ]
    assert "".join(delta.delta for delta in deltas) == done.text == expected.text
    assert done.usage.type == "tokens"
    assert done.usage.input_tokens > 0
    assert done.usage.output_tokens > 0
    assert (done.usage.input_tokens, done.usage.output_tokens) == tuple(
        after - before for before, after in zip(usage_before, usage_after)
    )
    assert done.usage.total_tokens == (
        done.usage.input_tokens + done.usage.output_tokens
    )


@pytest.mark.asyncio
@pytest.mark.skipif(
    Version(transformers.__version__) < Version("5.23.0.dev0"),
    reason="Requires `tokenize` on `apply_transcription_request`",
)
async def test_transformers_backend_audio(mary_had_lamb):
    """Serve transcription and diarization for a Transformers backend model."""
    model_name = "microsoft/VibeVoice-ASR-HF"
    server_args = [
        "--enforce-eager",
        "--max-model-len",
        "2048",
        "--max-num-batched-tokens",
        "2048",
        "--no-enable-prefix-caching",
        "--gpu-memory-utilization",
        "0.85",
        *ROCM_EXTRA_ARGS,
    ]
    with RemoteOpenAIServer(model_name, server_args) as remote_server:
        client = remote_server.get_async_client()
        await transcribe_and_check(
            client,
            model_name,
            mary_had_lamb,
            language="en",
            expected_text="Mary had a little lamb",
            expected_seconds=16,
        )

        mary_had_lamb.seek(0)
        response = await client.audio.transcriptions.create(
            model=model_name,
            file=mary_had_lamb,
            response_format="diarized_json",
            temperature=0.0,
        )
        assert "Mary had a little lamb" in response.text
        assert response.segments
        assert all(segment.end >= segment.start for segment in response.segments)

        mary_had_lamb.seek(0)
        usage_before = await transcription_token_usage(remote_server)
        stream = await client.audio.transcriptions.create(
            model=model_name,
            file=mary_had_lamb,
            response_format="diarized_json",
            temperature=0.0,
            stream=True,
        )
        events = [event async for event in stream]
        check_diarized_stream_events(
            events,
            response,
            usage_before,
            await transcription_token_usage(remote_server),
        )


@pytest.mark.asyncio
@pytest.mark.skipif(
    Version(transformers.__version__) < Version("5.23.0.dev0"),
    reason="Requires `tokenize` on `apply_transcription_request`",
)
async def test_transformers_backend_diarization_spans_audio_windows():
    """Speaker labels hold past 30 s, which is where chunking the audio would start
    a new transcript. `winning_call` follows `mary_had_lamb` and is one speaker."""
    model_name = "hf-audio/MOSS-Transcribe-Diarize-HF"
    target_sr = 16000
    resampler = AudioResampler(target_sr=target_sr)
    assets = [AudioAsset("mary_had_lamb"), AudioAsset("winning_call")]
    audios = [
        resampler.resample(audio, orig_sr=sr)
        for audio, sr in (asset.audio_and_sample_rate for asset in assets)
    ]
    file = BytesIO()
    sf.write(file, np.concatenate(audios), target_sr, format="WAV")
    file.seek(0)
    file.name = "conversation.wav"
    server_args = [
        "--model-impl",
        "transformers",
        "--enforce-eager",
        "--max-model-len",
        "4096",
        "--gpu-memory-utilization",
        "0.85",
        *ROCM_EXTRA_ARGS,
    ]

    with RemoteOpenAIServer(model_name, server_args) as remote_server:
        client = remote_server.get_async_client()
        response = await client.audio.transcriptions.create(
            model=model_name, file=file, response_format="diarized_json"
        )

    first_audio_s = len(audios[0]) / target_sr
    first = [s for s in response.segments if s.start < first_audio_s]
    second = [s for s in response.segments if s.start >= first_audio_s]
    assert second[-1].end > 30
    assert len({s.speaker for s in second}) == 1
    assert {s.speaker for s in first}.isdisjoint(s.speaker for s in second)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "model_name",
    [
        "mistralai/Voxtral-Mini-3B-2507",
        "Qwen/Qwen3-ASR-0.6B",
        "inclusionAI/Ming-3.0-asr-tiny",
    ],
)
async def test_basic_audio(mary_had_lamb, model_name):
    server_args = ["--enforce-eager", *ROCM_EXTRA_ARGS]
    extra_body = None
    if model_name.startswith("mistralai"):
        server_args += MISTRAL_FORMAT_ARGS
    elif model_name == "inclusionAI/Ming-3.0-asr-tiny":
        server_args = ["--enforce-eager", *MING_ASR_ARGS]
        extra_body = {
            "max_completion_tokens": 256,
            "vllm_xargs": json.dumps({"no_repeat_ngram_size": 10}),
        }

    # Based on https://github.com/openai/openai-cookbook/blob/main/examples/Whisper_prompting_guide.ipynb.
    with RemoteOpenAIServer(model_name, server_args) as remote_server:
        client = remote_server.get_async_client()
        await transcribe_and_check(
            client,
            model_name,
            mary_had_lamb,
            language="en",
            expected_text="Mary had a little lamb",
            expected_seconds=16,
            extra_body=extra_body,
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("use_dummy_weights", [True, False], ids=["dummy", "real"])
async def test_fireredasr2_short_audio(use_dummy_weights):
    model_name = "vllm/FireRedASR2-LLM-vllm"
    server_args = [
        "--enforce-eager",
        "--dtype",
        "float32" if use_dummy_weights else "half",
        "--max-model-len",
        "1024",
        "--max-num-batched-tokens",
        "1024",
        "--max-num-seqs",
        "1",
        "--no-enable-prefix-caching",
    ]
    overrides = {
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_hidden_layers": 1,
        "num_attention_heads": 1,
        "num_key_value_heads": 1,
        "audio_encoder_conf": {
            "idim": 80,
            "n_layers_enc": 1,
            "n_head": 1,
            "d_model": 32,
            "kernel_size": 3,
            "pe_maxlen": 5000,
        },
    }
    if use_dummy_weights:
        server_args += ["--load-format", "dummy"]
    with RemoteOpenAIServer(
        model_name,
        server_args,
        override_hf_configs=overrides if use_dummy_weights else None,
    ) as remote_server:
        async with remote_server.get_async_client() as client:
            # Send each clip separately so batch padding cannot hide short inputs.
            for samples in (16000, 800, 160, 1039, 1040, 16000):
                clip = BytesIO()
                sf.write(clip, np.zeros(samples), 16000, format="WAV")
                clip.seek(0)
                response = await client.audio.transcriptions.create(
                    model=model_name,
                    file=("audio.wav", clip),
                    language="en",
                    temperature=0.0,
                    extra_body={"max_completion_tokens": 1},
                )
                assert isinstance(response.text, str)
                assert response.usage.type == "duration"
                assert response.usage.seconds == 1

            if not use_dummy_weights:
                audio_path = AudioAsset("mary_had_lamb").get_local_path()
                with audio_path.open("rb") as clip:
                    response = await client.audio.transcriptions.create(
                        model=model_name,
                        file=clip,
                        language="en",
                        temperature=0.0,
                        extra_body={"max_completion_tokens": 64},
                    )
                assert "maryhadalittlelamb" in "".join(response.text.lower().split())


def test_chat_rejects_audio_preprocessing_over_budget():
    model_name = "Qwen/Qwen3-ASR-0.6B"
    audio_url = encode_audio_url(np.zeros(16000, dtype=np.float32), 16000)
    content = [{"type": "audio_url", "audio_url": {"url": audio_url}} for _ in range(4)]
    with RemoteOpenAIServer(
        model_name,
        ["--enforce-eager", "--load-format", "dummy", *ROCM_EXTRA_ARGS],
        env_dict={"VLLM_MAX_MEDIA_PREPROCESSING_BYTES": "1000000"},
    ) as remote_server:
        response = httpx.post(
            remote_server.url_for("v1/chat/completions"),
            json={
                "model": model_name,
                "messages": [{"role": "user", "content": content}],
                "max_tokens": 1,
            },
            timeout=60,
        )

    assert response.status_code == 400, response.text[:300]
    assert "Qwen3-ASR audio preprocessing exceeds" in response.text


@pytest.mark.asyncio
async def test_basic_audio_with_lora(mary_had_lamb):
    """Ensure STT (transcribe) requests can pass LoRA through to generate."""
    # ROCm SPECIFIC CONFIGURATION:
    # To ensure the test passes on ROCm, we modify the max model length to 512.
    # We DO NOT apply this to other platforms to maintain strict upstream parity.
    from vllm.platforms import current_platform

    model_name = "ibm-granite/granite-speech-3.3-2b"
    lora_model_name = "speech"
    server_args = [
        "--enforce-eager",
        "--enable-lora",
        "--max-lora-rank",
        "64",
        "--lora-modules",
        f"{lora_model_name}={model_name}",
        "--max-model-len",
        "512" if current_platform.is_rocm() else "2048",
        "--max-num-seqs",
        "1",
    ]

    # Based on https://github.com/openai/openai-cookbook/blob/main/examples/Whisper_prompting_guide.ipynb.
    with RemoteOpenAIServer(model_name, server_args) as remote_server:
        client = remote_server.get_async_client()
        await transcribe_and_check(
            client,
            lora_model_name,
            mary_had_lamb,
            language="en",
            expected_text="mary had a little lamb",
            expected_seconds=16,
        )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "model_name", ["google/gemma-3n-E2B-it", "Qwen/Qwen3-ASR-0.6B"]
)
async def test_basic_audio_foscolo(foscolo, model_name):
    # Gemma accuracy on some of the audio samples we use is particularly bad,
    # hence we use a different one here. WER is evaluated separately.
    server_args = ["--enforce-eager", *ROCM_EXTRA_ARGS]

    with RemoteOpenAIServer(
        model_name,
        server_args,
        max_wait_seconds=480,
    ) as remote_server:
        client = remote_server.get_async_client()
        await transcribe_and_check(
            client,
            model_name,
            foscolo,
            language="it",
            expected_text="ove il mio corpo fanciulletto",
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("model_name", ["inclusionAI/Ming-3.0-asr-tiny"])
async def test_ming_context(model_name, ming_server, ming_audio):
    """Topic and hotword hints must reach the native ASR prompt over HTTP."""
    async with ming_server.get_async_client() as client:
        text = await transcribe_and_check(
            client,
            model_name,
            ("context.wav", ming_audio["context_same_sentence_pcm16.wav"], "audio/wav"),
            language=None,
            expected_text="同囚",
            response_format="json",
            extra_body={
                "max_completion_tokens": 256,
                "vllm_xargs": json.dumps({"no_repeat_ngram_size": 10}),
                "prompt": "This is an audio about 同囚.",
                "hotwords": (
                    "同囚,黄国权,游学修,关楚耀,赵永洪,赵咏瑶,狱警,长镜头,"
                    "吞玻璃戏,糖化玻璃,真实案例数据."
                ),
            },
        )
    assert "\t" not in text


@pytest.mark.asyncio
@pytest.mark.parametrize("model_name", ["inclusionAI/Ming-3.0-asr-tiny"])
@pytest.mark.parametrize(
    "ming_server", [{"enable_prefix_caching": True}], indirect=True
)
async def test_ming_chunk_policy_prefix_cache(model_name, ming_server, ming_audio):
    """Restoring a long request's chunk policy must reuse its cached prefix."""
    waveform, rate = sf.read(
        BytesIO(ming_audio["chinese_common_voice.wav"]), dtype="float32"
    )
    waveform = AudioResampler(16000).resample(waveform, orig_sr=rate)
    waveform = np.pad(waveform, (0, 64 * 16000 - len(waveform)))
    clip = BytesIO()
    sf.write(clip, waveform, 16000, format="WAV", subtype="PCM_16")
    async with httpx.AsyncClient() as metrics, ming_server.get_async_client() as client:

        async def prefix_hits():
            response = await metrics.get(ming_server.url_for("metrics"))
            response.raise_for_status()
            return sum(
                float(line.rsplit(" ", 1)[1])
                for line in response.text.splitlines()
                if line.startswith("vllm:prefix_cache_hits_total{")
            )

        for frames in (3000, 6000, 3000):
            before = await prefix_hits()
            text = await transcribe_and_check(
                client,
                model_name,
                ("audio.wav", clip.getvalue(), "audio/wav"),
                language="zh",
                expected_text="漓江和湘江有秦代开凿的灵渠沟通",
                response_format="json",
                extra_body={
                    "max_completion_tokens": 256,
                    "vllm_xargs": json.dumps(
                        {"audio_chunk_frames": frames, "no_repeat_ngram_size": 10}
                    ),
                },
            )
            assert "\t" not in text
        after = await prefix_hits()
        assert after > before, (
            f"Restoring the chunk policy added no prefix hits: {before=} {after=}"
        )


@pytest.mark.asyncio
async def test_diarized_json_stream_matches_non_stream(mary_had_lamb):
    model_name = "OpenMOSS-Team/MOSS-Transcribe-Diarize"
    server_args = [
        "--enforce-eager",
        "--trust-remote-code",
        "--max-model-len",
        "4096",
        # Keep the second request from reusing the first one's KV cache.
        "--no-enable-prefix-caching",
        *ROCM_EXTRA_ARGS,
    ]
    with RemoteOpenAIServer(model_name, server_args) as remote_server:
        client = remote_server.get_async_client()
        expected = await client.audio.transcriptions.create(
            model=model_name,
            file=mary_had_lamb,
            response_format="diarized_json",
            temperature=0.0,
        )
        mary_had_lamb.seek(0)
        usage_before = await transcription_token_usage(remote_server)
        stream = await client.audio.transcriptions.create(
            model=model_name,
            file=mary_had_lamb,
            response_format="diarized_json",
            temperature=0.0,
            stream=True,
        )
        events = [event async for event in stream]
        check_diarized_stream_events(
            events,
            expected,
            usage_before,
            await transcription_token_usage(remote_server),
        )
