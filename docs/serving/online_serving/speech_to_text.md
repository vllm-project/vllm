# Speech to Text APIs

## Transcriptions API

Our Transcriptions API is compatible with [OpenAI's Transcriptions API](https://platform.openai.com/docs/api-reference/audio/createTranscription);
you can use the [official OpenAI Python client](https://github.com/openai/openai-python) to interact with it.

!!! note
    To use the Transcriptions API, please install with extra audio dependencies using `pip install vllm[audio]`.

Code example: [examples/speech_to_text/openai/openai_transcription_client.py](../../../examples/speech_to_text/openai/openai_transcription_client.py)

NOTE: beam search is currently supported in the transcriptions endpoint for encoder-decoder multimodal models, e.g., whisper, but highly inefficient as work for handling the encoder/decoder cache is actively ongoing. This is an active point of ongoing optimization and will be handled properly in the very near future.

### API Enforced Limits

Set the maximum audio file size (in MB) that VLLM will accept, via the
`VLLM_MAX_AUDIO_CLIP_FILESIZE_MB` environment variable. Default is 25 MB.

Models that transcribe long-form audio in a single pass, such as
`microsoft/VibeVoice-ASR-HF`, take the whole recording at once, so `--max-model-len`
must fit the audio and its transcript. Audio longer than 600 seconds also needs
`VLLM_MAX_AUDIO_DECODE_DURATION_S` raised, and `VLLM_MAX_AUDIO_DECODE_BYTES` too past
about 45 minutes at 24 kHz. Uncompressed files reach the 25 MB upload limit first.
vLLM sizes these models for the longest audio those two decode limits and
`--max-model-len` allow. `--limit-mm-per-prompt '{"audio": {"length": <samples>}}'`
changes that size, but not the audio the API accepts.

The Transformers modeling backend needs Transformers 5.23 or later for transcription.

### Failed Generations

These rules apply to both the Transcriptions and Translations APIs. When generation
ends with an error, a non-streaming request returns HTTP 500 instead of a partial
transcript. When the server aborts the request, for example during shutdown, it
returns HTTP 503, which is safe to retry. A streaming request has already returned
HTTP 200, so on an error it sends an error event with code 500 followed by
`data: [DONE]`. In an aborted streaming request, the last transcription chunk
has `finish_reason` `abort` (a usage chunk may follow); when long audio is split into chunks, the remaining
chunks are not transcribed.

A request that sets `max_completion_tokens` may end with `finish_reason` `length`
and a truncated transcript; it still returns HTTP 200. When a server limit ends
generation first, such as `--max-model-len` or the model's default output length,
a non-streaming request returns HTTP 422 instead of a truncated transcript, and a
streaming request sends an error event with code 422 followed by `data: [DONE]`.
The limit applies to each chunk of long audio. Shorter audio avoids the error.

A model may reject a request option it cannot honor, such as `use_beam_search`;
the request then returns HTTP 400 before generation starts.

### Uploading Audio Files

The Transcriptions API supports uploading audio files in various formats including FLAC, MP3, MP4, MPEG, MPGA, M4A, OGG, WAV, and WEBM.

**Using OpenAI Python Client:**

??? code

    ```python
    from openai import OpenAI

    client = OpenAI(
        base_url="http://localhost:8000/v1",
        api_key="token-abc123",
    )

    # Upload audio file from disk
    with open("audio.mp3", "rb") as audio_file:
        transcription = client.audio.transcriptions.create(
            model="openai/whisper-large-v3-turbo",
            file=audio_file,
            language="en",
            response_format="verbose_json",
        )

    print(transcription.text)
    ```

**Using curl with multipart/form-data:**

??? code

    ```bash
    curl -X POST "http://localhost:8000/v1/audio/transcriptions" \
      -H "Authorization: Bearer token-abc123" \
      -F "file=@audio.mp3" \
      -F "model=openai/whisper-large-v3-turbo" \
      -F "language=en" \
      -F "response_format=verbose_json"
    ```

**Supported Parameters:**

- `file`: The audio file to transcribe (required)
- `model`: The model to use for transcription (required)
- `language`: The language code (e.g., "en", "zh") (optional; required by
  `nvidia/canary-1b-v2`, which cannot detect the language)
- `prompt`: Optional text to guide the transcription style (optional)
- `transcript_mode`: The transcript style, for models that support it (optional):
  `verbatim` keeps disfluencies such as fillers and repetitions, `clean` removes
  them. Cohere ASR v2 checkpoints support it, with `verbatim` as the default.
- `response_format`: Format of the response ("json", "text", "verbose_json", or
  "diarized_json") (optional)
- `temperature`: Sampling temperature between 0 and 1 (optional)

For the complete list of supported parameters including sampling parameters and vLLM extensions, see the [protocol definitions](https://github.com/vllm-project/vllm/blob/main/vllm/entrypoints/speech_to_text/transcription/protocol.py).

**Response Format:**

For `verbose_json` response format:

??? code

    ```json
    {
      "text": "Hello, this is a transcription of the audio file.",
      "language": "en",
      "duration": 5.42,
      "segments": [
        {
          "id": 0,
          "seek": 0,
          "start": 0.0,
          "end": 2.5,
          "text": "Hello, this is a transcription",
          "tokens": [50364, 938, 428, 307, 275, 28347],
          "temperature": 0.0,
          "avg_logprob": -0.245,
          "compression_ratio": 1.235,
          "no_speech_prob": 0.012
        }
      ]
    }
    ```
Currently “verbose_json” response format doesn’t support no_speech_prob.

For models with hotword support, `hotwords` takes a comma-separated list of terms
(names, jargon) to bias recognition toward. Currently, this is supported by
`FunAudioLLM/Fun-ASR-Nano-2512-vllm`, `OpenMOSS-Team/MOSS-Transcribe-Diarize`, `microsoft/VibeVoice-ASR-HF` and `hf-audio/MOSS-Transcribe-Diarize-HF` (with `--model-impl transformers`).
Speaker labels are passed through as generated by the model.
Keep the list short and relevant to the audio: long or unrelated lists can
degrade accuracy.

For models with diarization support, `diarized_json` returns OpenAI-compatible
speaker segments. Supported models include
`OpenMOSS-Team/MOSS-Transcribe-Diarize`, `microsoft/VibeVoice-ASR-HF`, and
`hf-audio/MOSS-Transcribe-Diarize-HF` with `--model-impl transformers`.

```json
{
  "task": "transcribe",
  "duration": 6.1,
  "text": "Hello. Hi, how are you?",
  "segments": [
    {
      "type": "transcript.text.segment",
      "id": "seg_0",
      "start": 0.0,
      "end": 2.8,
      "text": "Hello.",
      "speaker": "S01"
    }
  ],
  "usage": {"type": "duration", "seconds": 7}
}
```

With `stream=true`, `diarized_json` returns server-sent events. Each finalized
segment produces a `transcript.text.delta` event with a `segment_id`, followed
by a `transcript.text.segment` event with the same `id` and speaker information.
Concatenating the deltas, including their language-dependent separators, gives
the full text in the final `transcript.text.done` event, which also includes
token usage.
These deltas are emitted per segment, not per token.
`OpenMOSS-Team/MOSS-Transcribe-Diarize` sends each segment once the model starts
the next one, and the last segment when generation ends. The Transformers
backend sends the segments once generation completes. If the model produces
an invalid diarized transcript, the stream
sends an error after any completed segments.

```text
data: {"type":"transcript.text.delta","delta":"Hello.","segment_id":"seg_0"}

data: {"type":"transcript.text.segment","id":"seg_0","start":0.0,"end":2.8,"text":"Hello.","speaker":"S01"}

data: {"type":"transcript.text.delta","delta":" Hi, how are you?","segment_id":"seg_1"}

data: {"type":"transcript.text.segment","id":"seg_1","start":3.1,"end":5.9,"text":"Hi, how are you?","speaker":"S02"}

data: {"type":"transcript.text.done","text":"Hello. Hi, how are you?","usage":{"type":"tokens","input_tokens":96,"output_tokens":31,"total_tokens":127}}

data: [DONE]
```

### Extra Parameters

The following [sampling parameters](../../api/README.md#inference-parameters) are supported.

??? code

    ```python
    --8<-- "vllm/entrypoints/speech_to_text/transcription/protocol.py:transcription-sampling-params"
    ```

The following extra parameters are supported:

??? code

    ```python
    --8<-- "vllm/entrypoints/speech_to_text/transcription/protocol.py:transcription-extra-params"
    ```

## Translations API

Our Translation API is compatible with [OpenAI's Translations API](https://platform.openai.com/docs/api-reference/audio/createTranslation);
you can use the [official OpenAI Python client](https://github.com/openai/openai-python) to interact with it.
Whisper models can translate audio from one of the 55 non-English supported languages into English.
Please mind that the popular `openai/whisper-large-v3-turbo` model does not support translating.
`nvidia/canary-1b-v2` translates to or from English only and needs both `language` and `to_language`.
Models that cannot translate, such as Voxtral and GLM-ASR, return a 400 error.
Failed generations are reported as described in [Failed Generations](#failed-generations).

!!! note
    To use the Translation API, please install with extra audio dependencies using `pip install vllm[audio]`.

Code example: [examples/speech_to_text/openai/openai_translation_client.py](../../../examples/speech_to_text/openai/openai_translation_client.py)

### Extra Parameters

The following [sampling parameters](../../api/README.md#inference-parameters) are supported.

```python
--8<-- "vllm/entrypoints/speech_to_text/translation/protocol.py:translation-sampling-params"
```

The following extra parameters are supported:

```python
--8<-- "vllm/entrypoints/speech_to_text/translation/protocol.py:translation-extra-params"
```

## Realtime API

The Realtime API provides WebSocket-based streaming audio transcription, allowing real-time speech-to-text as audio is being recorded.

!!! note
    To use the Realtime API, please install with extra audio dependencies using `uv pip install vllm[audio]`.

### Audio Format

Audio must be sent as base64-encoded PCM16 audio at 16kHz sample rate, mono channel.

### Protocol Overview

1. Client connects to `ws://host/v1/realtime`
2. Server sends `session.created` event
3. Client optionally sends `session.update` with model/params
4. Client sends `input_audio_buffer.commit` when ready
5. Client sends `input_audio_buffer.append` events with base64 PCM16 chunks
6. Server sends `transcription.delta` events with incremental text
7. Server sends `transcription.done` with final text + usage
8. Repeat from step 5 for next utterance
9. Optionally, client sends input_audio_buffer.commit with final=True
    to signal audio input is finished. Useful when streaming audio files

After the server receives SIGINT or SIGTERM, it accepts each new connection and closes it at once with WebSocket close code 1001 (Going Away) and reason `Server shutting down`, without sending `session.created`. Sessions opened before the signal stay connected, but the engine fails requests that reach it after its shutdown begins, and any still running at the `--shutdown-timeout` deadline.

### Client → Server Events

| Event | Description |
| ----- | ----------- |
| `input_audio_buffer.append` | Send base64-encoded audio chunk: `{"type": "input_audio_buffer.append", "audio": "<base64>"}` |
| `input_audio_buffer.commit` | Trigger transcription processing or end: `{"type": "input_audio_buffer.commit", "final": bool}` |
| `session.update` | Configure session: `{"type": "session.update", "model": "model-name", "language": "en", "prompt": "..."}`. `language` and `prompt` are optional and work as in the Transcriptions API for Qwen3-ASR; Voxtral Realtime accepts them but does not use them. Each `session.update` replaces both, and they apply from the next `input_audio_buffer.commit`. |

### Server → Client Events

| Event | Description |
| ----- | ----------- |
| `session.created` | Connection established with session ID and timestamp |
| `transcription.delta` | Incremental transcription text: `{"type": "transcription.delta", "delta": "text"}` |
| `transcription.done` | Final transcription with usage stats |
| `error` | Error notification with message and optional code |

#### Example Clients

- [openai_realtime_client.py](https://github.com/vllm-project/vllm/tree/main/examples/speech_to_text/realtime/openai_realtime_client.py) - Upload and transcribe an audio file
- [openai_realtime_microphone_client.py](https://github.com/vllm-project/vllm/tree/main/examples/speech_to_text/realtime/openai_realtime_microphone_client.py) - Gradio demo for live microphone transcription
