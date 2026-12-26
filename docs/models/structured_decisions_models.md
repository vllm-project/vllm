# Structured Decisions Models

Structured Decisions Models (aka JEV Models) map inputs directly to predefined
options or categories and return probabilities and confidence scores, commonly
used for classification and routing.

## Supported Models

### Text-only Models

| Architecture              | ReadStrategy               | Task             | Head              | Example HF Models                          |
|---------------------------|----------------------------|------------------|-------------------|--------------------------------------------|
| `Gemma4ForCausalLM`       | `NextTokenStrategy`        | `generate`       | N/A               | `google/gemma-4-E2B-it`                    |
| `Gemma4ForSlotDecision`   | `SlotLMStrategy`           | `generate`       | LM head (fp32)    | `baselabs/bison-1`, `baselabs/groundhog-1` |
| `NemotronForDecision`     | `NemotronDecisionStrategy` | `generate`       | LM head           |                                            |
| `Qwen3ForCausalLM`        | `NextTokenStrategy`        | `generate`       | N/A               | `Qwen/Qwen3-0.6B`, etc.                    |
| `Qwen3_5ForSlotDecision`  | `SlotLMStrategy`           | `generate`       | LM head (fp32)    | `baselabs/mammoth-1`                       |

### Multimodal Models

!!! note
    For more information about multimodal models inputs, see [this page](./supported_models.md#list-of-multimodal-language-models).

| Architecture                            | Inputs                                | ReadStrategy                   | Task             | Head              | Example HF Models                        |
|-----------------------------------------|---------------------------------------|--------------------------------|------------------|-------------------|------------------------------------------|
| `Clef2ForJointSchema`                   | T + I + V                             | `ClefFlashStrategy`            | `token_classify` | `JointSchemaHead` | `Cloudflare/clef-2`                      |
| `ClefFlashForJointSchema`               | T + I + V                             | `ClefFlashStrategy`            | `token_classify` | `JointSchemaHead` | `Cloudflare/clef-flash`                  |
| `ClefOmniForJointSchema`                | T + I + V                             | `JointSchemaStrategy`          | `token_classify` | `JointSchemaHead` | `Cloudflare/clef-omni`                   |
| `D3ForSequenceClassification`           | T + I + V                             | `D3Strategy`                   | `classify`       | Linear (`score`)  | `vllm-sr/d3`, `vllm-sr/d3-mini`, etc.    |
| `Gemma4ForConditionalGeneration`        | T + I<sup>+</sup> + V + A<sup>*</sup> | `NextTokenStrategy`            | `generate`       | N/A               | `google/gemma-4-E2B-it`, etc.            |
| `Gemma4UnifiedForConditionalGeneration` | T + I<sup>+</sup> + V + A             | `NextTokenStrategy`            | `generate`       | N/A               | `google/gemma-4-12B-it`, etc.            |
| `JevForAudioDecision`                   | A<sup>+</sup>                         | `JevAudioStrategy`             | `classify`       | Linear (`score`)  | `FunAudioLLM/Qwen-Audio-3.1-Jev`, etc.   |
| `KananaVDecideModel`                    | T + I<sup>+</sup>                     | `KananaVDecideStrategy`        | `embed`          | N/A               | `kakaocorp/kanana-2-v-decide-3b-2611`    |
| `Lfm2VlForConditionalGeneration`        | T + I<sup>+</sup>                     | `LiquidStrategy`               | `generate`       | N/A               | `LiquidAI/d1-3B`                         |
| `Qwen3_5ForConditionalGeneration`       | T + I<sup>E+</sup> + V<sup>E+</sup>   | `NextTokenStrategy`            | `generate`       | N/A               | `Qwen/Qwen3.5-0.8B`, etc.                |
| `Qwen3_5MoeForConditionalGeneration`    | T + I<sup>E+</sup> + V<sup>E+</sup>   | `NextTokenStrategy`            | `generate`       | N/A               | `Qwen/Qwen3.5-35B-A3B`, etc.             |
| `DiffusionGemmaForBlockDiffusion`       | T + I<sup>+</sup> + V<sup>+</sup>     | `DiffusionGemmaCanvasStrategy` | `generate`       | N/A               | `google/diffusiongemma-26B-A4B-it`, etc. |

## Online Serving

### TypeSafe System One Endpoint

The `/v1/systemone` endpoint answers a set of typed questions about a state and
returns a probability for every allowed answer.

The endpoint is available by default on generation models. Models without a
supported read strategy return 501. Supported architectures require
`--logprobs-mode raw_logprobs` or `processed_logprobs`, since `label_mass` needs
log probabilities.

#### How it works

1. Each question is one read. The user message is the state, followed by the
   question and its options with the type's labels, and an instruction to
   answer with one label.
2. The read is the reply's first token. Each label must be one token there,
   or the request returns 400.
3. The read returns the logprobs of that question's label tokens. Softmax over
   the labels gives the answer's probabilities.

Thinking is off unless `chat_template_kwargs` turns it on.

Probabilities can differ between identical requests. They depend on which
requests share a batch and on whether a read hits the prefix cache. Set
`VLLM_BATCH_INVARIANT=1` for reads that repeat exactly, at a cost in
throughput.

Every read of a request starts with the state, so with
`--enable-prefix-caching` the state is prefilled once and each further
question prefills only its own text, then reads one token.

#### Question types

| type | criteria | answer |
| --- | --- | --- |
| `choice` | map of option name to a description or `null` | `choice`, `probabilities` by option name, `confidence` |
| `noul` | `null`, or an object with optional `true` and `false` descriptions | `noul` (probability of yes), `probabilities`, `confidence` |
| `score` | ordered list of level names | `score` (expected 0-indexed level), `legend`, `probabilities` by level index, `confidence` |

A choice has at least one option, a score at least two levels. A question id
is a non-empty string.

#### Example

```bash
curl -s http://localhost:8000/v1/systemone \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen/Qwen3-0.6B",
    "state": {"ticket": "My card was charged twice for one order."},
    "questions": {
      "team": {
        "type": "choice",
        "instructions": "Which team should handle this ticket?",
        "criteria": {
          "billing": "payments and refunds",
          "shipping": "deliveries",
          "security": "account access"
        }
      },
      "urgent": {
        "type": "noul",
        "instructions": "Does the customer need a reply within the hour?",
        "criteria": {"true": "the account is locked or money is moving"}
      },
      "tone": {
        "type": "score",
        "instructions": "How upset is the customer?",
        "criteria": ["calm", "annoyed", "furious"]
      }
    },
    "chat_template_kwargs": {"enable_thinking": false}
  }'
```

Response, with probabilities that depend on the model:

```json
{
  "id": "decision-...",
  "object": "structured_decision",
  "created": 1790000000,
  "model": "Qwen/Qwen3-0.6B",
  "answers": {
    "team": {
      "type": "choice",
      "choice": "billing",
      "probabilities": {"billing": 0.97, "shipping": 0.01, "security": 0.02},
      "confidence": 0.90
    },
    "urgent": {
      "type": "noul",
      "noul": 0.02,
      "probabilities": {"yes": 0.02, "no": 0.98},
      "confidence": 0.95
    },
    "tone": {
      "type": "score",
      "score": 0.6,
      "legend": {"0": "calm", "1": "annoyed", "2": "furious"},
      "probabilities": {"0": 0.7, "1": 0.2, "2": 0.1},
      "confidence": 0.65
    }
  },
  "usage": {"input_tokens": 142, "output_tokens": 3},
  "diagnostics": {
    "team": {"label_mass": 0.93, "argmax_is_label": true},
    "urgent": {"label_mass": 0.98, "argmax_is_label": true},
    "tone": {"label_mass": 0.91, "argmax_is_label": true}
  }
}
```

`diagnostics.label_mass` is the probability the model put on the labels across
its whole vocabulary. A low value means most of the probability went to tokens
that are not labels. `confidence` is the chosen option's probability over the
whole vocabulary: its share of the labels times `label_mass`.

#### Labels

Labels follow the type: a `choice` labels its options `A` to `Z` in the order
the request lists them, a `noul` labels its options `yes` and `no`, and a
`score` labels its levels `0` to `9`, so a level's label is its score.

#### Limits

| limit | value |
| --- | --- |
| questions per request | 64 |
| options per `choice` | 26 by default (model limits below) |
| levels per `score` | 10 by default |

| model | maximum choices on `/v1/systemone` |
| --- | --- |
| [Liquid d1-3B](#liquid-d1) | 100 |
| [Decision 3.0](#decision-30), [Mammoth-1 and Elephant-1](#mammoth-1-and-elephant-1), [Bison-1 and Groundhog-1](#bison-1-and-groundhog-1) | 255 |
| [NemotronForDecision](#nemotronfordecision) | 256 |
| [Kanana-2-v-decide](#kanana-2-v-decide) | 1024 by default, configurable via `decision_max_options` |

`/v1/decisions` also enforces its schema limit of 255 choices.

#### Joint reads

With `"joint": true`, a diffusion model reads several questions from one canvas in
one denoising step: the prompt numbers the questions, and each answer is read at
its slot in a `number: answer` line. A one-question request is read per
question, as without `joint`.

Questions that do not fit the served canvas (`--diffusion-config
'{"canvas_length": N}'`) are split, in order, into the fewest even runs that
fit. Each run is one engine request and counts once for admission.

The response adds a `joint` object, `null` when each question was read on its own:

```json
"joint": {"canvases": [{"questions": ["urgent", "bucket", "tone"], "width": 16, "slots": [2, 6, 11]}]}
```

- Answers can differ from per-question reads, since the slots see each other
  and the question order.
- `usage.output_tokens` counts each canvas once, up to its last slot.
- Joint reads take the same limits as per-question reads: 64 questions per
  request, no thinking, and each prompt plus its canvas within `max_model_len`.
- `/v1/decisions` takes the same `joint` field as a vLLM extension.

#### Request fields

| field | meaning |
| --- | --- |
| `state` | what the questions are about: a string, or JSON that is sent as its JSON text |
| `questions` | question id to `{type, instructions, criteria}`, asked in this order |
| `instructions` | optional context placed ahead of the questions |
| `chat_template_kwargs` | passed to the chat template, for example `{"enable_thinking": false}` |
| `cache_salt` | optional [prefix-cache salt](../usage/security.md#cache-salting) applied to every question |
| `joint` | optional boolean, default `false`; see [Joint reads](#joint-reads). DiffusionGemma only, other models return 400 |
| `read_kwargs` | optional options of the model's read strategy, also on `/v1/decisions`. [NemotronForDecision](#attention-layout) only, other models return 400 |
| `images`, `audio`, `videos` | optional media URLs or data URLs, for models that take them ([Clef-2](#clef-2), images/video; [Clef-Flash](#clef-flash), images/video; [Clef-Omni](#clef-omni); [Decision 3.0](#decision-30), images/video; DiffusionGemma, images only, with or without `joint`; [Kanana-2-v-decide](#kanana-2-v-decide), images only; [Liquid d1](#liquid-d1), images only; multimodal `NextTokenStrategy` models such as Qwen3.5, images only) |

By default, `/v1/systemone` rejects `chat_template_kwargs.chat_template` with
HTTP 400. Start the server with `--trust-request-chat-template` to allow
request-provided chat templates. Other template kwargs, such as
`enable_thinking`, do not require this flag.

Unknown top-level fields, and question fields other than `type`,
`instructions` and `criteria`, are rejected with a 400.

When [tracing](../../examples/observability/opentelemetry/README.md) is enabled
with `--otlp-traces-endpoint`, the HTTP `traceparent` and `tracestate` headers are
forwarded to every question's generation request.

### OpenAI Decisions API

vLLM provides a text-only implementation of OpenAI's
[`POST /v1/decisions`](https://developers.openai.com/api/docs/guides/decisions)
API. Start a supported model:

```bash
vllm serve Qwen/Qwen3-0.6B
```

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="EMPTY")
decision = client.decisions.create(
    model="Qwen/Qwen3-0.6B",
    input="The package arrived with a broken screen.",
    questions=[
        {
            "type": "predicate",
            "name": "damaged",
            "instructions": "Does the customer report a damaged item?",
        },
        {
            "type": "choice",
            "name": "department",
            "instructions": "Which department should handle this complaint?",
            "choices": [{"value": "returns"}, {"value": "billing"}],
        },
        {
            "type": "score",
            "instructions": "How severe is the damage?",
            "levels": [{"label": "cosmetic"}, {"label": "broken"}],
        },
    ],
)
print(decision.answers)
```

Use OpenAI Python SDK 3.26.0 or newer for `client.decisions.create`.
`input` accepts a string or an array of user messages with string content or
`input_text` parts. Answers retain question order and echo `name`, including
`null` for unnamed questions. Choice values preserve strings and booleans.
Score questions use the model's native score prompt, as on `/v1/systemone`.
Each level is rendered in request order as its label or `label - description`
when a description is supplied. The returned score is the probability-weighted
average of the zero-based level indices.

The request contract follows the OpenAI OpenAPI schemas retrieved on
October 7, 2026. This MVP supports 1–64 questions and 2–10 score levels.
Choice questions require at least 2 options. Labeled read strategies allow up
to `min(DecisionLimits.max_options, 26)` choices; unlabeled read strategies
(`DecisionLimits.labeled=False`) allow up to `DecisionLimits.max_options`.
The request schema caps questions at 200 and choices at 255; requests that
exceed either the schema or model limits return 400.
The optional `safety_identifier` is caller metadata, available in request
body logging with `--enable-log-requests` and DEBUG logging; it does not
authenticate callers.

#### Implementation and limits

This MVP uses the same label-reading backend as
[structured decisions](structured_decisions_models.md). It supports generation
architectures with a registered read strategy, including Qwen, DiffusionGemma,
and Liquid d1; unsupported models return 501. Each question reads a model's
label tokens. Usage reports the actual prompt and output tokens across these
reads, including prefix-cache counters.

Probabilities are normalized over the supplied options. `confidence` is the
winning label's probability over the full vocabulary; it is not calibrated
to OpenAI's models. Thinking is disabled for these reads.

Image inputs, other message roles, tools, streaming, and per-question refusal
scoring are outside this MVP. Unsupported request fields and input types are
rejected. The `/v1/systemone` endpoint retains its existing request format and
is available by default.

## Examples

### Clef-Flash

[Clef-Flash](https://huggingface.co/Cloudflare/clef-flash) uses a Qwen3.5-9B
backbone and a joint schema head to score all questions in one forward pass.
vLLM detects the head and serves the checkpoint as a pooling model.

```bash
vllm serve Cloudflare/clef-flash --max-model-len 16384
```

Send requests to `/v1/systemone` using `state` and `questions`, as in the
examples above. `choice`, `noul` and `score` questions are supported.

- Text and JSON states use the checkpoint's fixed prompt. JSON is compact
  with sorted keys. `instructions` returns 400; `chat_template_kwargs`
  has no effect.
- The state is truncated to fit 16,384 tokens, or `max_model_len` if smaller.
  A schema that exceeds this bound returns 400.
- `images` and `videos` are placed before the state. Videos are sampled at
  2 fps and processed by the Qwen3.5 vision processor. Audio inputs return
  400, and video soundtracks are ignored.
- Each request performs one pooling read. `usage.input_tokens` counts the
  prompt once, `output_tokens` is 0, and `label_mass` is 1.

### Clef-2

[Clef-2](https://huggingface.co/Cloudflare/clef-2) puts the same joint schema
head on a Qwen4-35B-A3B backbone. vLLM detects the head and serves the
checkpoint as a pooling model; requests are read as for
[Clef-Flash](#clef-flash), including `images` and `videos`.

```bash
vllm serve Cloudflare/clef-2 --trust-remote-code --max-model-len 16384 \
    --engram-config '{"disk_offload": true}'
```

`disk_offload` keeps the n-gram table in the checkpoint files instead of
memory; see [Engram](../features/engram.md#disk-offload-qwen4exp).

### Clef-Omni

[Clef-Omni](https://huggingface.co/Cloudflare/clef-omni) is a decision model:
a joint schema head on the Qwen3-Omni thinker scores every option of every
question in one forward pass. vLLM serves it as a pooling model.

```bash
vllm serve Cloudflare/clef-omni
```

- A request is one read. The prompt is the one the checkpoint's
  `joint_schema_model.py` builds: the state, then every question with its
  options. A JSON state is written as compact JSON with sorted keys.
- A state too long for the model is truncated to fit, as the reference does.
  A request whose questions alone exceed 64,000 tokens, or `max_model_len`,
  returns 400.
- `instructions` returns 400, since the prompt is fixed. `chat_template_kwargs`
  has no effect.
- There are no labels, so `label_mass` is 1 and `confidence` is the chosen
  option's probability. `usage.input_tokens` counts the prompt once, and
  `output_tokens` is 0.
- `images`, `audio` and `videos` are read as the reference does: placed
  before the state, videos sampled at 2 fps, and a video's soundtrack heard
  with it when every video has one. Audio clips cannot be sent together with
  videos that have soundtracks.

### Decision 3.0

The Decision 3.0 models are a Qwen3.5 backbone with an answer-code readout:
one forward pass per question, and the readout scores the question's options
at the last token. vLLM detects the checkpoint's `decision_config.json` and
serves it as a classification model. All six sizes take the same command:
[`vllm-sr/d3`](https://huggingface.co/vllm-sr/d3) (27B),
[`vllm-sr/d3-flash`](https://huggingface.co/vllm-sr/d3-flash) (9B),
[`vllm-sr/d3-mini`](https://huggingface.co/vllm-sr/d3-mini) (4B),
[`vllm-sr/d3-nano`](https://huggingface.co/vllm-sr/d3-nano) (2B),
[`vllm-sr/d3-lite`](https://huggingface.co/vllm-sr/d3-lite) (0.8B) and
[`vllm-sr/d3-edge`](https://huggingface.co/vllm-sr/d3-edge) (0.6B).

```bash
vllm serve vllm-sr/d3
```

- Each question is one read of the prompt the checkpoint's `d3_format.py`
  writes: the state, the question and one line per option under an answer
  code. A question's probabilities are the softmax of its options' code
  logits at the checkpoint's temperature, so picks and probabilities match
  `model.system_one()`. `confidence` and `usage` follow the definitions on
  this page instead.
- A choice can have up to 255 options. A JSON state is written as JSON text,
  and an empty state as `(empty)`.
- The full attention layers read the whole prompt in both directions, as the
  checkpoint declares, so chunked prefill and prefix caching are off.
- `instructions` returns 400, since the prompt is fixed.
  `chat_template_kwargs` has no effect.
- `images` and `videos` are placed before the text, images read at up to
  1.6 megapixels and videos at 2 fps, at most 32 frames of up to
  0.2 megapixels each, as the checkpoint's runtime does. The media are read
  once and shared by every question of the request.
- `/classify` and `/pooling` return the raw logits of all 255 codes; only the
  first codes, one per option, belong to a question.

### Kanana-2-v-decide

[`kakaocorp/kanana-2-v-decide-3b-2611`](https://huggingface.co/kakaocorp/kanana-2-v-decide-3b-2611)
is a multimodal decision model built on Kanana-2-v-3b, which pairs the
Kanana-2-3b language model with the Kanana vision encoder. It answers a
question by comparing an embedding of the state and the question with an
embedding of each option. vLLM serves it as an embedding model, with
`--trust-remote-code` for the checkpoint's config class.

```bash
vllm serve kakaocorp/kanana-2-v-decide-3b-2611 --trust-remote-code
```

- Each question is one embedding of the prompt the checkpoint's
  `decision_kanana_v_decide.py` writes: the images, the state, the task, the
  question and the options. Each distinct option text is embedded once per
  request. A question's probabilities are the softmax of the cosine
  similarities at the checkpoint's `decision_temperature`, so picks and
  probabilities match `model.system_one()`. `confidence` and `usage` follow
  the definitions on this page instead.
- There are no labels, so `label_mass` is 1 and `confidence` is the chosen
  option's probability. `usage.input_tokens` counts each question's prompt
  and each distinct option once, and `output_tokens` is 0.
- A JSON state is written as compact JSON. Images go in `images`; a state
  with image parts, or text spelling `<|image_pad|>`, returns 400.
- `images` are placed before the state, at most 10, resized to between
  65,536 and 1,638,400 pixels as the checkpoint's processor does, with an
  aspect ratio of at most 200 after resizing. The images
  are read once and shared by every question of the request. Videos return
  400. Unlike the reference, images are turned upright by their EXIF
  orientation, so a rotated photo can read differently.
- A state longer than the checkpoint's `max_length` (or `--max-model-len`,
  if smaller) loses its middle, as the reference does. If the images, task,
  question and options alone exceed it, a question whose `instructions` is an
  object with a `candidate` string has that string shortened in its middle
  instead, with the whole state, as the reference's
  `truncate_question_candidates` does. Any other such question, or one that
  is still too long, returns 400.
- A choice can have up to 1024 options, or as many as
  `--hf-overrides.decision_max_options` sets (at least 1024); one with more
  than 255 is scored
  without listing them in the prompt.
- `instructions` returns 400, since the prompt is fixed.
  `chat_template_kwargs` has no effect.
- `/v1/embeddings` returns the model's embeddings, without the image resizing
  above. To embed chat messages as the checkpoint does, send the system
  instruction as the first message and set `add_generation_prompt: true` and
  `add_special_tokens: true`; the defaults leave out the `<|begin_of_text|>`
  token and the assistant turn, and silently give different embeddings.
- `max_model_len` defaults to the checkpoint's `max_length` (20,480) rather
  than `max_position_embeddings`.

### Liquid d1

[`LiquidAI/d1-3B`](https://huggingface.co/LiquidAI/d1-3B) is LFM2.5-VL-3B
post-trained to answer decisions as the first token of its reply. vLLM serves
it as a generative model.

```bash
vllm serve LiquidAI/d1-3B
```

- The server writes the prompt and reads the label tokens the way the
  `prompt.py` shipped with the checkpoint does, so picks and probabilities
  match `model.system_one()`. `confidence` and `usage` follow the definitions
  on this page instead.
- A JSON state is written as indented JSON. A `null` state leaves the images,
  or the question alone, as the prompt.
- `images` are placed before the state and shrunk to at most 1024 x 1024
  pixels, as the reference does.
- On d1-3B, a `choice` takes up to 100 options. On `/v1/systemone`, if all
  option names are single letters, those letters are their own codes.
  Otherwise, d1-3B uses `A`–`Z` for up to 26 options and `00`–`99` for
  27–100 options.
- When each request carries one question over a state that changes from
  request to request, `--disable-prefix-caching` lowers latency.

### KnowLine

KnowLine checkpoints share the Qwen3.5 architecture and opt in to the trained
decision prompt with a `knowline_config` object in the model config. To serve a
checkpoint that omits the marker, pass it on the command line.

```bash
vllm serve PelaAI/KnowLine-35B-A3B-Gen1.5 \
    --hf-overrides '{"knowline_config": {}}'
```

The model reads chat states as turns and other JSON states as indented text.
Each question supplies its own instructions. Missing or null instructions use
the checkpoint's default question. Explicit empty values (`""`, `[]`, or
`{}`) leave the question heading empty. The model accepts text inputs only and
rejects top-level instructions and requests that enable thinking.

At startup the server finds 255 labels that each add one token after
`Answer:`. A tokenizer with fewer valid labels disables the decisions
endpoints and the server logs the reason.

Gen1.5 reads the state and question twice when the single-pass request fits
`twice_max_tokens` (default 3000), including a request exactly at the bound.
The cutoff counts the shared state once. Usage counts both copies in each
doubled prompt. To use one pass for every request, set
`--hf-overrides '{"knowline_config": {"twice_max_tokens": 0}}'`. Include any
other checkpoint marker fields you need because the override replaces the
whole object.

The reference server uses FP8 weights with an FP32 LM head. To match those
settings, pass `--quantization fp8_per_tensor` and include
`"head_dtype": "float32"` alongside the marker in `--hf-overrides`.
Lower precision can tie closely scored options.

- `/v1/systemone` supports up to 255 choices or score levels. A `noul`
  returns the probability of true. Choices and scores report one minus the
  normalized entropy as confidence. A score echoes the criteria in its legend.
- `/v1/decisions` keeps the OpenAI-style response shapes and confidence,
  with up to 26 choices, 10 score levels, and a probability for predicates.

### Qwen-Audio-Jev

[`FunAudioLLM/Qwen-Audio-3.1-Jev`](https://huggingface.co/FunAudioLLM/Qwen-Audio-3.1-Jev)
and [`FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny`](https://huggingface.co/FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny)
answer questions about one or two audios. They need `vllm[audio]`.

```bash
vllm serve FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny
```

```bash
curl http://localhost:8000/v1/systemone \
  -H "Content-Type: application/json" \
  -d '{
    "state": null,
    "audio": ["https://example.com/clip.wav"],
    "questions": {
      "emotion": {
        "type": "choice",
        "instructions": "Which emotion does the speaker express?",
        "criteria": {"anger": null, "joy": null, "neutral": null}
      }
    }
  }'
```

- Each question is one prompt holding the audios and that question. The
  model's own `choice`, `noul` and `score` heads answer it, so `label_mass`
  is 1.
- `state` is `null`, or names each attached audio in order as
  `{"audio": [{"id": "audio_0", "role": "input"}]}`. A role is `input`,
  `reference` or `comparison`.
- An audio is at most 600 seconds long. A choice has 2 to 64 options and a
  score 2 to 10 levels. Every question needs text `instructions`.
- Request-level `instructions` returns 400, since the prompt is fixed.
  `chat_template_kwargs` has no effect.
- The streaming decisions of the Tiny reference are not supported.

### Mammoth-1 and Elephant-1

Base Labs [`baselabs/mammoth-1`](https://huggingface.co/baselabs/mammoth-1)
and [`baselabs/elephant-1`](https://huggingface.co/baselabs/elephant-1) are
Qwen3.5 checkpoints whose `modeling_overrides` select `Qwen3_5ForSlotDecision`.

```bash
vllm serve baselabs/mammoth-1
```

- The full attention layers read the shared prefix and the question as two
  bidirectional blocks, and each prompt is prefilled in one step. Chunked
  prefill is therefore off for every request on the server, a
  `--max-num-batched-tokens` below `--max-model-len` is raised to it, and a
  smaller `--max-num-scheduled-tokens` is refused. `--max-model-len` defaults
  to the trained 16,384 tokens.
- Prefix caching (on by default) prefills the shared prefix once per decision
  request instead of once per question. It needs FlashInfer's GatedDeltaNet
  prefill (Hopper, or Blackwell with CUDA 13) and is turned off with other
  backends.
- A `choice` can have up to 255 options, labeled `A` to `Z` and then with
  two-letter labels in the prompt. Media inputs return 400.
- Only the `TRITON_ATTN` attention backend is supported, and it is selected
  automatically. KV transfer connectors, `--kv-offloading-size`, speculative
  decoding, context parallelism, micro-batching, `--prefix-match-unit` and
  `--scheduler-cls` are refused.
- `instructions` returns 400, as does any `chat_template_kwargs` other than
  `{"enable_thinking": false}`. On these models, `/v1/decisions` accepts score
  levels with the same label when their descriptions distinguish them. Duplicate
  level text returns 400.

### Bison-1 and Groundhog-1

Base Labs [`baselabs/bison-1`](https://huggingface.co/baselabs/bison-1)
(31B dense) and
[`baselabs/groundhog-1`](https://huggingface.co/baselabs/groundhog-1) (26B
mixture of experts, about 4B active) are Gemma 4 checkpoints whose
`baseten_modeling_overrides` select `Gemma4ForSlotDecision`.

```bash
vllm serve baselabs/groundhog-1
vllm serve baselabs/bison-1 --tensor-parallel-size 2
```

- `--max-model-len` defaults to the trained 131,072 tokens. At that length
  bison-1's KV cache does not fit on one H200, so serve it on two GPUs or set a
  lower `--max-model-len`. groundhog-1 fits on one H200.
- The full attention layers read the prompt as for Mammoth-1, with chunked
  prefill off. Sliding-window layers stay causal for text and keep stock Gemma 4
  image attention. All supported full-attention backends allow prefix caching.
- On `/v1/systemone` and `/v1/decisions`, media inputs return 400.
  `/v1/chat/completions` takes images as stock Gemma 4 does.
- With an fp16 or bf16 model dtype and `--kv-cache-dtype auto`, full attention
  defaults to FlashAttention 4 on Hopper or FlashInfer with TRT-LLM context
  kernels on SM100 and SM103 when available. Other configurations use Triton,
  including SM120 and batch-invariant mode. Triton must support the requested
  cache format. The same serving flags are restricted as for Mammoth-1.
  Gemma also requires the hybrid KV cache manager.
- The `choice`, `instructions` and `chat_template_kwargs` limits are those of
  Mammoth-1.

### NemotronForDecision

`NemotronForDecision` runs the checkpoint's bidirectional Ministral 3
backbone using vLLM's Mistral attention. It reads each question's full prompt
in one forward pass and scores the option tokens at the final mask. A request
can ask for a [packed read](#attention-layout) instead, which reads its
questions in one forward pass. Serving such a checkpoint requires Transformers
5.23.0 or newer and works without `--trust-remote-code`. `<model>` is the
checkpoint's local directory or Hugging Face repository, and `<tokens>` the
longest prompt to serve:

```bash
vllm serve <model> --max-num-batched-tokens <tokens>
```

- The model runs without chunked prefill, so a step has to hold the longest
  prompt the context length admits: with `<tokens>` below the checkpoint's
  context length minus one, also set `--max-model-len` to at most `<tokens>`
  plus one.
- The checkpoint owns the prompt: `decision_template.jinja` wraps a JSON object
  with the state, the question and its options, and `decision.json` names the
  option codes. Options stay in the request's order, and JSON values on
  `/v1/systemone` reach the prompt as JSON. `instructions` and
  `chat_template_kwargs` return 400.
- A question's prompt is at most a step (`--max-num-batched-tokens`, or a
  smaller `--max-num-scheduled-tokens`), `--max-model-len` minus one and the
  checkpoint's `max_input_tokens`. A request has up to the checkpoint's
  `max_questions` questions and a question up to 256 options. More of any
  returns 400. `/v1/decisions` keeps its own limits.
- The option codes are a question's whole answer space, so `label_mass` is 1
  and `confidence` is the chosen option's probability.
- `/v1/decisions` gives the model the prompt `/v1/systemone` gives it for the
  same question: its text input is the state, read as a JSON string, a
  `predicate` is a `noul` question with the default meanings, a choice without
  a description has a null meaning, and a score level is read as
  `label: description`.
- A raw text generation request supplies the complete prompt, which has to fit
  a step, and sets `max_tokens=1`: only the first token reads the prompt.

#### Attention layout

A request to `/v1/systemone` or `/v1/decisions` names how the state attends in
`read_kwargs`, as in
`{"read_kwargs": {"decision_attention_layout": "state_sees_no_questions"}}`:

| `decision_attention_layout` | Read |
| --- | --- |
| `state_sees_own_question` | One read per question: a forward pass over the question's own prompt, in which the state and the question attend to each other. |
| `state_sees_no_questions` | A packed read: the questions of a request share one forward pass. The tokens through the state-end token attend to each other, and each question to them and to itself. |

The two layouts give different answers, because in a packed read the state
does not attend to the question. A request without the key is read with the
layout the checkpoint's `config.json` names under the same key, which
`--hf-overrides.decision_attention_layout` sets for a server, and with
`state_sees_own_question` when it names none. Another key or value in
`read_kwargs` returns 400.

- A server runs packed reads when the checkpoint's `config.json` has
  `state_end_token_id`, the id of the token the prompt writes right after the
  state value, and no `sliding_window`, FlashAttention is available in a
  version the platform runs, `--dtype` is float16 or bfloat16, and the
  attention backend of the encoder-only layers is not set to another one. Any
  other server reads one question at a time: its startup log says why, a
  request for a packed read returns 400, and it does not start when
  `state_sees_no_questions` is the layout of a request that names none.
- The state-end token has to be an added token other than the mask token, and
  `decision_template.jinja` must not write it. Otherwise the server starts
  with `/v1/systemone` and `/v1/decisions` off, and its log says why.
- A request with one question has the same layout, so an answer does not
  depend on how many questions a request asks. A request that does not fit a
  step, or gathers more than 1,048,576 key rows, is split into several reads,
  and `usage` counts each read once. Only the last question of a read can have
  more options than `--max-logprobs`.
- A raw generation request is read packed when its `vllm_xargs` have
  `segment_lengths`: the number of shared tokens, then of each question's
  tokens. Lengths that are not two or more positive integers return 400, as
  does any `segment_lengths` on a server that does not run packed reads.
  Lengths that do not sum to the prompt length are read as a plain prompt.

#### Block-causal reads

A NemotronForDecision checkpoint with a state-end token can read its state
block-causally. `decision_attention_layout` still says what the state sees,
and a block-causal read takes `state_sees_no_questions`;
`decision_block_causal` says how the state's tokens see each other. Both are
set with `--hf-overrides` or in `config.json`; no other weights are needed:

```json
{
  "decision_attention_layout": "state_sees_no_questions",
  "decision_block_causal": {"min_block_len": 4096, "max_block_len": 8192, "max_blocks": 64}
}
```

The state, the prompt through its `state_end_token_id`, is cut into closed
blocks: a block ends after a token whose text holds a newline or ends in `,`
`}` `]` `.` or `;` once it has `min_block_len` tokens, or at `max_block_len`
tokens, and the last block ends at the state-end token, for at most
`max_blocks` blocks. Once `max_blocks - 1` blocks are closed, the last block
runs to the state-end token, so it can hold more than `max_block_len` tokens;
it is still computed in one step and has to fit the scheduling budget. A
closed block attends to itself and to the blocks before it; the question and
its mask token attend to the whole prompt.
`delimiter_token_ids` (a list of token ids) replaces the delimiters taken from
the tokenizer. A server refuses `decision_block_causal` with another layout,
and a request that names another layout returns 400.

- A block-causal read is not equivalent to the default bidirectional read of
  the same checkpoint: a closed block does not attend to the tokens after it,
  so answers can differ.
- `"max_blocks": 1` makes the whole state one block, so the state attends
  bidirectionally and the read is the `state_sees_no_questions` read, one
  question a request, with the state's KV shared across its questions through
  the prefix cache. The state is computed in one step, so it has to fit
  `--max-num-batched-tokens`.
- Without `decision_block_causal`, prefix caching is off by default and the
  server runs its packed or plain reads. `--enable-prefix-caching` with
  `state_sees_no_questions` turns on the `"max_blocks": 1` read above, and
  raises `--max-num-batched-tokens` to `--max-model-len` so a whole state fits
  a step. With another layout the state sees the question, so there is no KV
  to share and prefix caching stays off.
- Reads run over the KV cache, so prefix caching and chunked prefill stay on.
  The state does not depend on the question, so the questions of a state, and
  prompts that start with the same closed blocks, share its KV, and a cache
  hit gives the answer of a fresh read. A prefill chunk ends on a block end,
  so `--max-num-batched-tokens` has to hold `max_block_len` tokens, and a
  request whose final block does not fit a step returns an error.
- Block-causal reads read one question a request; a server does not pack the
  questions of a request for them. They need the FLASH_ATTN or TRITON_ATTN
  attention backend, and do not support speculative decoding, KV transfer
  connectors, context parallelism, micro-batching, prompt embeddings, streamed
  inputs or a sliding window.
