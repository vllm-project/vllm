# Specific Model Examples

## ColBERT Late Interaction Models

[ColBERT](https://arxiv.org/abs/2004.12832) (Contextualized Late Interaction over BERT) is a retrieval model that uses per-token embeddings and MaxSim scoring for document ranking. Unlike single-vector embedding models, ColBERT retains token-level representations and computes relevance scores through late interaction, providing better accuracy while being more efficient than cross-encoders.

vLLM supports ColBERT models with multiple encoder backbones:

| Architecture | Backbone | Example HF Models |
| - | - | - |
| `HF_ColBERT` | BERT | `answerdotai/answerai-colbert-small-v1`, `colbert-ir/colbertv2.0` |
| `ColBERTModernBertModel` | ModernBERT | `lightonai/GTE-ModernColBERT-v1` |
| `ColBERTJinaRobertaModel` | Jina XLM-RoBERTa | `jinaai/jina-colbert-v2` |
| `ColBERTLfm2Model` | LFM2 | `LiquidAI/LFM2-ColBERT-350M` |

**BERT-based ColBERT** models work out of the box:

```shell
vllm serve answerdotai/answerai-colbert-small-v1
```

For **non-BERT backbones**, use `--hf-overrides` to set the correct architecture:

```shell
# ModernBERT backbone
vllm serve lightonai/GTE-ModernColBERT-v1 \
    --hf-overrides '{"architectures": ["ColBERTModernBertModel"]}'

# Jina XLM-RoBERTa backbone
vllm serve jinaai/jina-colbert-v2 \
    --hf-overrides '{"architectures": ["ColBERTJinaRobertaModel"]}' \
    --trust-remote-code

# LFM2 backbone
vllm serve LiquidAI/LFM2-ColBERT-350M \
    --hf-overrides '{"architectures": ["ColBERTLfm2Model"]}'
```

Then you can use the rerank API:

```shell
curl -s http://localhost:8000/rerank -H "Content-Type: application/json" -d '{
    "model": "answerdotai/answerai-colbert-small-v1",
    "query": "What is machine learning?",
    "documents": [
        "Machine learning is a subset of artificial intelligence.",
        "Python is a programming language.",
        "Deep learning uses neural networks."
    ]
}'
```

Or the score API:

```shell
curl -s http://localhost:8000/score -H "Content-Type: application/json" -d '{
    "model": "answerdotai/answerai-colbert-small-v1",
    "text_1": "What is machine learning?",
    "text_2": ["Machine learning is a subset of AI.", "The weather is sunny."]
}'
```

You can also get the raw token embeddings using the Pooling API with `token_embed` task:

```shell
curl -s http://localhost:8000/pooling -H "Content-Type: application/json" -d '{
    "model": "answerdotai/answerai-colbert-small-v1",
    "input": "What is machine learning?",
    "task": "token_embed"
}'
```

An example can be found here: [examples/pooling/score/colbert_rerank_online.py](../../../examples/pooling/score/colbert_rerank_online.py)

## ColQwen2 Multi-Modal Late Interaction Models

ColQwen2 is based on [ColPali](https://arxiv.org/abs/2407.01449) and uses Qwen2-VL or Qwen2.5-VL as its vision-language backbone. Checkpoints in the Transformers `ColQwen2ForRetrieval` format run on the [Transformers modeling backend](../supported_models.md#transformers) for both backbones, and return per-token L2-normalized vectors for MaxSim scoring.

```shell
vllm serve vidore/colqwen2-v1.0-hf --max-model-len 4096
```

The `/pooling` (`token_embed`), `/score` and `/rerank` APIs accept text and images in the same way as for [ColQwen3](#colqwen3-multi-modal-late-interaction-models).

vLLM uses the processor of the backbone, so to reproduce the embeddings of `ColQwen2Processor` send the prompts it writes:

- A page is its image with the prompt `<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>Describe the image.<|im_end|><|endoftext|>`.
- A query is `Query:` followed by a space, its text, ten `<|endoftext|>` tokens and a newline.

## ColQwen3 Multi-Modal Late Interaction Models

ColQwen3 is based on [ColPali](https://arxiv.org/abs/2407.01449), which extends ColBERT's late interaction approach to **multi-modal** inputs. While ColBERT operates on text-only token embeddings, ColPali/ColQwen3 can embed both **text and images** (e.g. PDF pages, screenshots, diagrams) into per-token L2-normalized vectors and compute relevance via MaxSim scoring. ColQwen3 specifically uses Qwen3-VL as its vision-language backbone.

| Architecture | Backbone | Example HF Models |
| - | - | - |
| `ColQwen3` | Qwen3-VL | `TomoroAI/tomoro-colqwen3-embed-4b`, `TomoroAI/tomoro-colqwen3-embed-8b` |
| `OpsColQwen3Model` | Qwen3-VL | `OpenSearch-AI/Ops-Colqwen3-4B`, `OpenSearch-AI/Ops-Colqwen3-8B` |
| `Qwen3VLNemotronEmbedModel` | Qwen3-VL | `nvidia/nemotron-colembed-vl-4b-v2`, `nvidia/nemotron-colembed-vl-8b-v2` |

Start the server:

```shell
vllm serve TomoroAI/tomoro-colqwen3-embed-4b --max-model-len 4096
```

### Text-only scoring and reranking

Use the `/rerank` API:

```shell
curl -s http://localhost:8000/rerank -H "Content-Type: application/json" -d '{
    "model": "TomoroAI/tomoro-colqwen3-embed-4b",
    "query": "What is machine learning?",
    "documents": [
        "Machine learning is a subset of artificial intelligence.",
        "Python is a programming language.",
        "Deep learning uses neural networks."
    ]
}'
```

Or the `/score` API:

```shell
curl -s http://localhost:8000/score -H "Content-Type: application/json" -d '{
    "model": "TomoroAI/tomoro-colqwen3-embed-4b",
    "text_1": "What is the capital of France?",
    "text_2": ["The capital of France is Paris.", "Python is a programming language."]
}'
```

### Multi-modal scoring and reranking (text query × image documents)

The `/score` and `/rerank` APIs also accept multi-modal inputs directly.
Pass image documents using the `data_1`/`data_2` (for `/score`) or `documents` (for `/rerank`) fields
with a `content` list containing `image_url` and `text` parts — the same format used by the
OpenAI chat completion API:

Score a text query against image documents:

```shell
curl -s http://localhost:8000/score -H "Content-Type: application/json" -d '{
    "model": "TomoroAI/tomoro-colqwen3-embed-4b",
    "data_1": "Retrieve the city of Beijing",
    "data_2": [
        {
            "content": [
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,<BASE64>"}},
                {"type": "text", "text": "Describe the image."}
            ]
        }
    ]
}'
```

Rerank image documents by a text query:

```shell
curl -s http://localhost:8000/rerank -H "Content-Type: application/json" -d '{
    "model": "TomoroAI/tomoro-colqwen3-embed-4b",
    "query": "Retrieve the city of Beijing",
    "documents": [
        {
            "content": [
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,<BASE64_1>"}},
                {"type": "text", "text": "Describe the image."}
            ]
        },
        {
            "content": [
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,<BASE64_2>"}},
                {"type": "text", "text": "Describe the image."}
            ]
        }
    ],
    "top_n": 2
}'
```

### Raw token embeddings

You can also get the raw token embeddings using the `/pooling` API with `token_embed` task:

```shell
curl -s http://localhost:8000/pooling -H "Content-Type: application/json" -d '{
    "model": "TomoroAI/tomoro-colqwen3-embed-4b",
    "input": "What is machine learning?",
    "task": "token_embed"
}'
```

For **image inputs** via the Pooling API, use the chat-style `messages` field:

```shell
curl -s http://localhost:8000/pooling -H "Content-Type: application/json" -d '{
    "model": "TomoroAI/tomoro-colqwen3-embed-4b",
    "messages": [
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,<BASE64>"}},
                {"type": "text", "text": "Describe the image."}
            ]
        }
    ]
}'
```

### Examples

- Multi-vector retrieval: [examples/pooling/token_embed/colqwen3_token_embed_online.py](../../../examples/pooling/token_embed/colqwen3_token_embed_online.py)
- Reranking (text + multi-modal): [examples/pooling/score/colqwen3_rerank_online.py](../../../examples/pooling/score/colqwen3_rerank_online.py)

## ColQwen3.5 Multi-Modal Late Interaction Models

ColQwen3.5 is based on [ColPali](https://arxiv.org/abs/2407.01449), extending ColBERT's late interaction approach to **multi-modal** inputs. It uses the Qwen3.5 hybrid backbone (linear + full attention) and produces per-token L2-normalized vectors for MaxSim scoring.

| Architecture | Backbone | Example HF Models |
| - | - | - |
| `ColQwen3_5` | Qwen3.5 | `athrael-soju/colqwen3.5-4.5B` |

Start the server:

```shell
vllm serve athrael-soju/colqwen3.5-4.5B --max-model-len 4096
```

Then you can use the rerank endpoint:

```shell
curl -s http://localhost:8000/rerank -H "Content-Type: application/json" -d '{
    "model": "athrael-soju/colqwen3.5-4.5B",
    "query": "What is machine learning?",
    "documents": [
        "Machine learning is a subset of artificial intelligence.",
        "Python is a programming language.",
        "Deep learning uses neural networks."
    ]
}'
```

Or the score endpoint:

```shell
curl -s http://localhost:8000/score -H "Content-Type: application/json" -d '{
    "model": "athrael-soju/colqwen3.5-4.5B",
    "text_1": "What is the capital of France?",
    "text_2": ["The capital of France is Paris.", "Python is a programming language."]
}'
```

An example can be found here: [examples/pooling/score/colqwen3_5_rerank_online.py](../../../examples/pooling/score/colqwen3_5_rerank_online.py)

## OmniEVIE

[OmniEVIE-4B](https://huggingface.co/tencent/OmniEVIE-4B) is a multi-vector
retrieval model based on Qwen3.5-VL. Its vision encoder and patch merger turn
images and video into visual tokens. The language backbone processes text and
visual tokens, and a Prefix-MRL projection head produces the retrieval vectors.

A text, image, or video input produces a sequence of L2-normalized vectors, one
per token. Each vector is 2048 dimensions by default. For shorter vectors,
set `PoolingParams.dimensions` to 64, 128, 256, 512, or 1024 in offline requests.

MaxSim scores the relevance of a candidate to a query. For each query vector, it
finds the highest dot product with any candidate vector, then sums those scores.
For the same query, a higher score ranks the candidate higher.

### Text-to-image retrieval

This example ranks two COCO images against one text query. The checkpoint's
chat template uses `task="query"` for the query and `task="document"` for each
image document. The template accepts at most one image or video per input.
Visual queries can include text, and visual documents contain only the media.

```python
import torch

from vllm import LLM
from vllm.multimodal.utils import fetch_image


def main() -> None:
    image_base_url = "https://s3.us-east-1.amazonaws.com/images.cocodataset.org/val2014"
    image_names = [
        "COCO_val2014_000000483108.jpg",  # A cyclist next to a train.
        "COCO_val2014_000000060623.jpg",  # A girl blowing out a candle.
    ]

    llm = LLM("tencent/OmniEVIE-4B", runner="pooling", max_model_len=4096)
    tokenizer = llm.get_tokenizer()
    query_prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": "A man on a bicycle riding next to a train."}],
        task="query",
        tokenize=False,
    )
    document_prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": [{"type": "image"}]}],
        task="document",
        tokenize=False,
    )
    documents = [
        {
            "prompt": document_prompt,
            "multi_modal_data": {"image": fetch_image(f"{image_base_url}/{name}")},
        }
        for name in image_names
    ]

    query_output, *image_outputs = llm.encode(
        [query_prompt, *documents], pooling_task="token_embed"
    )
    query_vectors = query_output.outputs.data.float()
    image_token_id = tokenizer.convert_tokens_to_ids("<|image_pad|>")
    scores = {}
    for name, output in zip(image_names, image_outputs, strict=True):
        # Keep only the image-token vectors for this candidate.
        image_mask = torch.tensor(output.prompt_token_ids) == image_token_id
        image_vectors = output.outputs.data[image_mask].float()
        scores[name] = (query_vectors @ image_vectors.T).amax(dim=1).sum().item()

    for name, score in sorted(scores.items(), key=lambda item: item[1], reverse=True):
        print(f"{name}  {score:.2f}")


if __name__ == "__main__":
    main()
```

The example scores each image using its visual-token rows. The image showing a
cyclist next to a train ranks first.

```text
COCO_val2014_000000483108.jpg  15.60
COCO_val2014_000000060623.jpg  2.76
```

For video documents, use a `video` content item in the chat template and pass
the frames with their metadata in `multi_modal_data`. Select the `<|video_pad|>`
rows to score the visual tokens.

Use the [Tencent OmniEVIE package](https://github.com/Tencent/OmniEVIE) for
ST-HAC compression, query saliency gating, and indexing.

Vision attention uses `TORCH_SDPA`. Vision FP8 attention, `compile_mm_encoder`,
and `cudagraph_mm_encoder` are unsupported. Language model compilation is
supported.

For online use, request `token_embed` from the [Pooling API](README.md#pooling-api).

## ColUltraVBERT Multi-Modal Late Interaction Models

ColUltraVBERT pairs the UltraBERT text encoder with a SigLIP vision encoder and returns per-token vectors for MaxSim scoring.

| Architecture | Backbone | Example HF Models |
| - | - | - |
| `UltraVBertModel`, `ColUltraVBertForRetrieval` | UltraVBERT | `athrael-soju/ColUltraVBERT` |

Clients send the prompts the model was trained with: a page goes in as `User:<image>Describe the image.<end_of_utterance>\nAssistant:` with its image, and a query as its text followed by ten `<end_of_utterance>` tokens.

```python
from PIL import Image

from vllm import LLM

llm = LLM(model="athrael-soju/ColUltraVBERT", runner="pooling")
page = {
    "prompt": "User:<image>Describe the image.<end_of_utterance>\nAssistant:",
    "multi_modal_data": {"image": Image.open("page.png").convert("RGB")},
}
query = "What was the total revenue in 2023?" + "<end_of_utterance>" * 10
page_output, query_output = llm.encode([page, query], pooling_task="token_embed")
page_vectors, query_vectors = page_output.outputs.data, query_output.outputs.data
```

## Llama Nemotron Multimodal

### Embedding Model

Llama Nemotron VL Embedding models combine the bidirectional Llama embedding backbone
(from `nvidia/llama-nemotron-embed-1b-v2`) with SigLIP as the vision encoder to produce
single-vector embeddings from text and/or images.

| Architecture | Backbone | Example HF Models |
| - | - | - |
| `LlamaNemotronVLModel` | Bidirectional Llama + SigLIP | `nvidia/llama-nemotron-embed-vl-1b-v2` |

Start the server:

```shell
vllm serve nvidia/llama-nemotron-embed-vl-1b-v2 \
    --trust-remote-code \
    --chat-template examples/pooling/embed/template/nemotron_embed_vl.jinja
```

!!! note
    The chat template bundled with this model's tokenizer is not suitable for
    the embeddings API. Use the provided override template above when serving
    with the `messages`-based (chat-style) embeddings API.

    The override template uses the message `role` to automatically prepend the
    appropriate prefix: set `role` to `"query"` for queries (prepends `query: `)
    or `"document"` for passages (prepends `passage: `). Any other role omits
    the prefix.

Embed text queries:

```shell
curl -s http://localhost:8000/v1/embeddings -H "Content-Type: application/json" -d '{
    "model": "nvidia/llama-nemotron-embed-vl-1b-v2",
    "messages": [
        {
            "role": "query",
            "content": [
                {"type": "text", "text": "What is machine learning?"}
            ]
        }
    ]
}'
```

Embed images via the chat-style `messages` field:

```shell
curl -s http://localhost:8000/v1/embeddings -H "Content-Type: application/json" -d '{
    "model": "nvidia/llama-nemotron-embed-vl-1b-v2",
    "messages": [
        {
            "role": "document",
            "content": [
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,<BASE64>"}},
                {"type": "text", "text": "Describe the image."}
            ]
        }
    ]
}'
```

### Reranker Model

Llama Nemotron VL reranker models combine the same bidirectional Llama + SigLIP
backbone with a sequence-classification head for cross-encoder scoring and reranking.

| Architecture | Backbone | Example HF Models |
| - | - | - |
| `LlamaNemotronVLForSequenceClassification` | Bidirectional Llama + SigLIP | `nvidia/llama-nemotron-rerank-vl-1b-v2` |

Start the server:

```shell
vllm serve nvidia/llama-nemotron-rerank-vl-1b-v2 \
    --runner pooling \
    --trust-remote-code
```

!!! note
    The checkpoint declares its score template in its Sentence Transformers config, so vLLM applies it automatically (see [Templates declared by Sentence Transformers checkpoints](scoring.md#templates-declared-by-sentence-transformers-checkpoints)).
    Revisions older than October 2026 need `--chat-template examples/pooling/score/template/nemotron-vl-rerank.jinja`.

Score a text query against an image document:

```shell
curl -s http://localhost:8000/score -H "Content-Type: application/json" -d '{
    "model": "nvidia/llama-nemotron-rerank-vl-1b-v2",
    "data_1": "Find diagrams about autonomous robots",
    "data_2": [
        {
            "content": [
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,<BASE64>"}},
                {"type": "text", "text": "Robotics workflow diagram."}
            ]
        }
    ]
}'
```

Rerank image documents by a text query:

```shell
curl -s http://localhost:8000/rerank -H "Content-Type: application/json" -d '{
    "model": "nvidia/llama-nemotron-rerank-vl-1b-v2",
    "query": "Find diagrams about autonomous robots",
    "documents": [
        {
            "content": [
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,<BASE64_1>"}},
                {"type": "text", "text": "Robotics workflow diagram."}
            ]
        },
        {
            "content": [
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,<BASE64_2>"}},
                {"type": "text", "text": "General skyline photo."}
            ]
        }
    ],
    "top_n": 2
}'
```

## BAAI/bge-m3

`BAAI/bge-m3` supports dense retrieval, lexical matching, and ColBERT-style
multi-vector retrieval. Its `config.json` declares `XLMRobertaModel`, so vLLM
otherwise loads it as a vanilla RoBERTa model without the extra sparse and
ColBERT weights. The examples below therefore override the architecture with
`BgeM3EmbeddingModel`.

The three retrieval modes map to concrete pooling tasks as follows:

| Retrieval mode | Pooling task | Output |
| -------------- | ------------ | ------ |
| Dense | `embed` | One embedding vector per input |
| Lexical/sparse | `token_classify` | One scalar weight per non-special token |
| ColBERT multi-vector | `token_embed` | One embedding vector per non-special token |

Serve one concrete mode by selecting its task at load time:

```shell
vllm serve BAAI/bge-m3 \
  --runner pooling \
  --hf-overrides '{"architectures": ["BgeM3EmbeddingModel"]}' \
  --pooler-config.task <task>
```

For dense embeddings, replace `<task>` with `embed` and use the Embeddings API:

```shell
curl -s http://localhost:8000/v1/embeddings \
  -H "Content-Type: application/json" -d '{
    "model": "BAAI/bge-m3",
    "input": ["What is BGE M3?", "Definition of BM25"]
  }'
```

For lexical weights, replace `<task>` with `token_classify` and use the
Pooling API:

```shell
curl -s http://localhost:8000/pooling -H "Content-Type: application/json" -d '{
  "model": "BAAI/bge-m3",
  "task": "token_classify",
  "input": ["What is BGE M3?", "Definition of BM25"]
}'
```

Due to limitations in the output schema, the output consists of a list of
token scores for each input. Call `/tokenize` as well to pair token IDs with
their scores. See
[`test_bge_m3.py`](../../../tests/models/language/pooling/test_bge_m3.py) for a
complete example that also combines repeated token IDs.

For ColBERT vectors, replace `<task>` with `token_embed` and use the Pooling API:

```shell
curl -s http://localhost:8000/pooling -H "Content-Type: application/json" -d '{
  "model": "BAAI/bge-m3",
  "task": "token_embed",
  "input": ["What is BGE M3?", "Definition of BM25"]
}'
```

### Dense and sparse output through an IO processor plugin

The source tree includes a reference
[BGE-M3 IO processor plugin](../../../tests/plugins/bge_m3_sparse_plugin) that
formats dense embeddings, sparse token weights, or both in one response. From
a source checkout, install it in the vLLM environment and load it as follows:

```shell
uv pip install ./tests/plugins/bge_m3_sparse_plugin

vllm serve BAAI/bge-m3 \
  --runner pooling \
  --hf-overrides '{"architectures": ["BgeM3EmbeddingModel"]}' \
  --io-processor-plugin bge_m3_sparse_plugin
```

The plugin selects the internal `embed&token_classify` task so the model
computes dense and lexical outputs together. Public requests must use task
`plugin` and put the plugin-specific fields under `data`:

```shell
curl -s http://localhost:8000/pooling -H "Content-Type: application/json" -d '{
  "model": "BAAI/bge-m3",
  "task": "plugin",
  "data": {
    "input": ["What is BGE M3?", "Definition of BM25"],
    "embed_task": "dense&sparse",
    "return_tokens": true
  }
}'
```

`embed_task` accepts `dense`, `sparse`, or `dense&sparse`. The combined
`embed&token_classify` task is an internal execution contract for this plugin,
not a generic Pooling API response format. Without the plugin, select one of
the three concrete tasks above.
