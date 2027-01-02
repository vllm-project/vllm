# Prompt Embedding Inputs

This page teaches you how to pass prompt embedding inputs to vLLM.

## What are prompt embeddings?

The traditional flow of text data for a Large Language Model goes from text to token ids (via a tokenizer) then from token ids to prompt embeddings. For a traditional decoder-only model (such as meta-llama/Llama-3.1-8B-Instruct), this step of converting token ids to prompt embeddings happens via a look-up from a learned embedding matrix, but the model is not limited to processing only the embeddings corresponding to its token vocabulary.

## Memory Usage

Workers keep the prompt embeddings of requests in pinned host memory, which the GPU reads directly, so they take no GPU memory. Workers are sent only the embeddings of positions not computed yet, so prefix-cache hits and KV loaded by a KV connector take no memory, and they free a request's embeddings once its prompt is computed. With `kv_load_failure_policy="recompute"`, which can roll a running request back into its prompt, they keep all of a request's embeddings until it finishes.

With a single worker in the engine core process (`tensor_parallel_size=1`), embeddings are instead pinned as requests arrive and kept until each request finishes, so pinned memory also grows with the requests waiting to be scheduled. PyTorch keeps the pinned memory it frees for reuse, so the peak stays reserved while the server runs.

Without unified virtual addressing (UVA), for example under NVIDIA Confidential Computing, embeddings are copied to GPU memory instead. This memory is not accounted for when sizing the KV cache, so many concurrent requests with long prompt embeddings can run the GPU out of memory. If this happens, lower `--gpu-memory-utilization` or `--max-num-seqs`.

## Offline Inference

To input multi-modal data, follow this schema in [vllm.inputs.EmbedsPrompt][]:

- `prompt_embeds`: A torch tensor representing a sequence of prompt/token embeddings. This has the shape (sequence_length, hidden_size), where sequence length is the number of tokens embeddings and hidden_size is the hidden size (embedding size) of the model.

### Hugging Face Transformers Inputs

You can pass prompt embeddings from Hugging Face Transformers models to the  `'prompt_embeds'` field of the prompt embedding dictionary, as shown in the following examples:

[examples/features/prompt_embed/prompt_embed_offline.py](../../examples/features/prompt_embed/prompt_embed_offline.py)

### Prefix caching

Prompt embeddings support [automatic prefix caching](automatic_prefix_caching.md). Enable both with `LLM(enable_prompt_embeds=True, enable_prefix_caching=True)` or `vllm serve --enable-prompt-embeds --enable-prefix-caching`.

For mixed token-ID and embedding inputs, cache identity includes `prompt_is_token_ids`, which selects the source of each embedding row, as well as the token IDs and supplied embeddings. Changing the mask prevents reuse of the affected cache block and subsequent blocks, even if the token IDs and embedding tensor are unchanged. Earlier unchanged prefix blocks and repeated identical requests can still reuse cached KV.

## Online Serving

Our OpenAI-compatible server accepts prompt embeddings inputs via both the [Completions API](https://platform.openai.com/docs/api-reference/completions) and the [Chat Completions API](https://platform.openai.com/docs/api-reference/chat). Both are enabled by the `--enable-prompt-embeds` flag in `vllm serve`.

### Completions API

Prompt embeddings inputs are added via a `'prompt_embeds'` key in the JSON request body.

When a mixture of `'prompt_embeds'` and `'prompt'` inputs are provided in a single request, the prompt embeds are always returned first.

Prompt embeddings are passed in as base64 encoded torch tensors.

The Completions endpoint does **not** apply a chat template to `prompt_embeds`. If the model assumes some chat template, the caller is responsible for producing embeddings for the full, already-templated prompt: apply the chat template, then embed the resulting token IDs. Anything the model would normally need (system prompt, role markers, generation prompt, etc.) must already be baked into the embedded tokens.

### Chat Completions API

Prompt embeddings can be included as content parts in chat messages, interleaved with text:

```json
{
  "messages": [
    {
      "role": "system",
      "content": [
        {"type": "text", "text": "You are a helpful assistant."},
        {"type": "prompt_embeds", "data": "<base64_encoded_tensor>"}
      ]
    },
    {
      "role": "user",
      "content": [
        {"type": "prompt_embeds", "data": "<base64_encoded_tensor>"},
        {"type": "text", "text": "Summarize the above."}
      ]
    }
  ]
}
```

Each `prompt_embeds` content part contains a `data` field with a base64-encoded `torch.Tensor` of shape `(num_tokens, hidden_size)`. Multiple `prompt_embeds` parts can appear in any message, in any position relative to text parts. The server expands each part into the correct number of placeholder tokens during chat template rendering, then splices the pre-computed embeddings into the model's input at the corresponding positions.

For multimodal models, `prompt_embeds` parts can also be mixed with image content parts. Their placeholder token IDs are replaced with safe dummy IDs before model execution; the supplied embeddings replace the dummy embeddings at those positions.

Unlike the Completions API, a `prompt_embeds` content part should encode **only** the content, not a templated conversation. The server wraps the chat template around the embedded content at request time, the same way it would for a plain text `content` string. Embedding a full templated conversation here would double-apply the template and produce incorrect inputs to the model.

Assistant messages can also pass a single `prompt_embeds` part as `reasoning` instead of a string:

```json
{
  "messages": [
    {
      "role": "assistant",
      "reasoning": {"type": "prompt_embeds", "data": "<base64_encoded_tensor>"},
      "content": ""
    }
  ]
}
```

The tensor represents only the reasoning content. Use a chat template that renders `reasoning` (or its legacy alias `reasoning_content`); the server inserts the reasoning delimiters through the template. This uses the existing Hugging Face chat-template rendering path. The same `--enable-prompt-embeds` flag and tensor shape requirements apply.

!!! warning
    The vLLM engine may crash if incorrect shape of embeddings is passed.
    Only enable this flag for trusted users!

### Transformers Inputs via OpenAI Client

First, launch the OpenAI-compatible server:

```bash
vllm serve meta-llama/Llama-3.2-1B-Instruct --runner generate \
  --max-model-len 4096 --enable-prompt-embeds
```

Then, you can use the OpenAI client as follows:

[examples/features/prompt_embed/prompt_embed_inference_with_openai_client.py](../../examples/features/prompt_embed/prompt_embed_inference_with_openai_client.py)

## Prefix Caching

With prefix caching (on by default), the engine hashes the prompt embeddings of each block to find cache hits. It hashes large prompts on several threads: by default up to 8, sharing the node's CPUs with the other local data-parallel engine cores.
