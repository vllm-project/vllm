# Retrieval-Augmented Generation

[Retrieval-augmented generation (RAG)](https://en.wikipedia.org/wiki/Retrieval-augmented_generation) is a technique that enables generative artificial intelligence (Gen AI) models to retrieve and incorporate new information. It modifies interactions with a large language model (LLM) so that the model responds to user queries with reference to a specified set of documents, using this information to supplement information from its pre-existing training data. This allows LLMs to use domain-specific and/or updated information. Use cases include providing chatbot access to internal company data or generating responses based on authoritative sources.

Here are the integrations:

- vLLM + [langchain](https://github.com/langchain-ai/langchain) + [milvus](https://github.com/milvus-io/milvus)
- vLLM + [llamaindex](https://github.com/run-llama/llama_index) + [milvus](https://github.com/milvus-io/milvus)

## Architecture

Both integrations below follow the same shape, with vLLM serving two
different models behind its
[OpenAI-compatible server](../../serving/online_serving/openai_compatible_server.md):

| Stage | What happens | Component in the examples |
| --- | --- | --- |
| Indexing (offline) | Documents are loaded, split into chunks, embedded, and stored in a vector database | LangChain `WebBaseLoader` + `RecursiveCharacterTextSplitter`, or LlamaIndex `SimpleWebPageReader` + `SentenceSplitter`; embeddings from the vLLM embedding server; [Milvus](https://github.com/milvus-io/milvus) as the vector store |
| Retrieval (per query) | The question is embedded with the **same** embedding model, and the most similar chunks are fetched from the vector store | Milvus similarity search, `top_k=3` chunks by default in both example scripts |
| Generation (per query) | The retrieved chunks are placed in the prompt as context, and the chat model answers from that context | The vLLM chat server, called through the framework's OpenAI-compatible client |

Two `vllm serve` processes are used because the two roles need different
models: an embedding (pooling) model for `/v1/embeddings` on port 8000, and a
generative chat model for `/v1/chat/completions` on port 8001. Keeping them
separate also lets you scale or replace each one independently — for example,
re-indexing with a new embedding model without touching the chat deployment,
or serving a larger chat model while keeping the embedding service small.

A few properties of this design are worth knowing before you adapt it:

- **The embedding model is part of the index.** Document chunks and queries
  must be embedded by the same model, and the vector store records the
  embedding dimension (the LlamaIndex example probes it from a sample
  embedding). If you change the embedding model, re-embed and rebuild the
  index rather than querying the old one.
- **Retrieved context consumes prompt budget.** With the examples' defaults
  (chunk size 1000, chunk overlap 200, `top_k=3`), each question carries
  three retrieved chunks in the prompt on top of the question itself.
  Raising `top_k` or the chunk size improves recall only until the extra
  context crowds out the model's context window or dilutes the relevant
  passages.
- **Grounding comes from the prompt, not the retriever.** The LangChain
  example instructs the model to answer from the retrieved context and to
  say it does not know when the context has no answer. Keep an equivalent
  instruction in your own prompt template; retrieval alone does not stop a
  chat model from answering from its training data.
- **The examples use a local Milvus file** (`./milvus.db` /
  `./milvus_demo.db`) and rebuild it on each run. For a shared or persistent
  deployment, point the framework's Milvus client at a running Milvus
  service instead of a local file.

## When to choose RAG, and which integration

RAG is a good fit when the answers live in documents that are private,
domain-specific, or updated more often than you could retrain a model, and
when updating the knowledge base should mean re-indexing documents rather
than redeploying the model. Consider the alternatives when:

- **The corpus is small and static** and fits comfortably in the prompt:
  passing the text directly is simpler than running an embedding service and
  a vector store.
- **You need to change model behavior or style**, not just supply facts:
  that is a fine-tuning problem; retrieved context does not reliably change
  how a model writes.
- **Answers require exact structured lookups** (balances, inventory,
  records): query the database or API directly and give the model the
  result, instead of hoping similarity search surfaces the right row.

Between the two integrations on this page, the difference is how much of the
pipeline you assemble yourself:

- **LangChain** exposes each step — loader, text splitter, vector store,
  retriever, prompt template, and an explicit chain wiring them together —
  which suits pipelines where you want to customize or swap individual
  stages.
- **LlamaIndex** covers the standard path with fewer moving parts: set
  `Settings.llm` and `Settings.embed_model`, build a `VectorStoreIndex` from
  your documents, and query it through a query engine
  (`index.as_query_engine(similarity_top_k=...)`).

In both cases vLLM is only the model-serving layer: the framework talks to
it through OpenAI-compatible endpoints, so the same pipeline works against
any endpoint that implements `/v1/embeddings` and `/v1/chat/completions`.

## vLLM + langchain

### Prerequisites

Set up the vLLM and langchain environment:

```bash
pip install -U vllm \
            langchain_milvus langchain_openai \
            langchain_community beautifulsoup4 \
            langchain-text-splitters
```

### Deploy

1. Start the vLLM server with the supported embedding model, e.g.

    ```bash
    # Start embedding service (port 8000)
    vllm serve ssmits/Qwen2-7B-Instruct-embed-base
    ```

1. Start the vLLM server with the supported chat completion model, e.g.

    ```bash
    # Start chat service (port 8001)
    vllm serve qwen/Qwen1.5-0.5B-Chat --port 8001
    ```

1. Use the script: [examples/applications/rag/retrieval_augmented_generation_with_langchain.py](../../../examples/applications/rag/retrieval_augmented_generation_with_langchain.py)

1. Run the script

    ```bash
    python retrieval_augmented_generation_with_langchain.py
    ```

## vLLM + llamaindex

### Prerequisites

Set up the vLLM and llamaindex environment:

```bash
pip install vllm \
            llama-index llama-index-readers-web \
            llama-index-llms-openai-like    \
            llama-index-embeddings-openai-like \
            llama-index-vector-stores-milvus \
```

### Deploy

1. Start the vLLM server with the supported embedding model, e.g.

    ```bash
    # Start embedding service (port 8000)
    vllm serve ssmits/Qwen2-7B-Instruct-embed-base
    ```

1. Start the vLLM server with the supported chat completion model, e.g.

    ```bash
    # Start chat service (port 8001)
    vllm serve qwen/Qwen1.5-0.5B-Chat --port 8001
    ```

1. Use the script: [examples/applications/rag/retrieval_augmented_generation_with_llamaindex.py](../../../examples/applications/rag/retrieval_augmented_generation_with_llamaindex.py)

1. Run the script:

    ```bash
    python retrieval_augmented_generation_with_llamaindex.py
    ```

## Querying the vLLM servers directly

Because both frameworks reach vLLM through its OpenAI-compatible API, you can
test each server on its own before running a full pipeline. With the two
servers from the examples running, request an embedding:

```bash
curl http://localhost:8000/v1/embeddings \
    -H "Content-Type: application/json" \
    -H "Authorization: Bearer EMPTY" \
    -d '{
        "model": "ssmits/Qwen2-7B-Instruct-embed-base",
        "input": "What is retrieval-augmented generation?"
    }'
```

and a chat completion:

```bash
curl http://localhost:8001/v1/chat/completions \
    -H "Content-Type: application/json" \
    -H "Authorization: Bearer EMPTY" \
    -d '{
        "model": "qwen/Qwen1.5-0.5B-Chat",
        "messages": [
            {"role": "system", "content": "Answer using only the provided context. If the context does not contain the answer, say that you do not know."},
            {"role": "user", "content": "Context: vLLM serves embedding models on /v1/embeddings and chat models on /v1/chat/completions.\n\nQuestion: Which endpoint serves chat models?"}
        ]
    }'
```

`EMPTY` matches the placeholder API key the example scripts pass by default
(`--vllm-api-key`); if you started the servers with `--api-key`, use that
value instead. The `model` field must match the model each server was
started with (or the name given via `--served-model-name`).

## Verify retrieval quality and serving health

A RAG deployment can fail in two independent places, so verify them
separately:

1. **Retrieval**: log or print the chunks returned for a few representative
   questions before they reach the prompt, and check that the chunk
   containing the answer is actually retrieved. If it is not, tune chunk
   size/overlap and `top_k` (the examples expose `--chunk-size`,
   `--chunk-overlap`, and `--top-k`) before changing models — a chat model
   cannot answer from context it never received.
2. **Generation**: ask a question whose answer is in the indexed documents
   and one whose answer is not. The first should be answered from the
   retrieved context; the second should produce an "I don't know" rather
   than a confident guess, which confirms your grounding instruction is in
   the prompt the chat server receives.
3. **Serving**: both vLLM servers expose Prometheus metrics at `/metrics`
   (see [Production Metrics](../../usage/metrics.md)):

    ```bash
    curl http://localhost:8000/metrics   # embedding server
    curl http://localhost:8001/metrics   # chat server
    ```

    The series most relevant to a RAG workload are
    `vllm:time_to_first_token_seconds` and
    `vllm:e2e_request_latency_seconds` on the chat server (retrieved context
    makes prompts longer, so watch `vllm:request_prompt_tokens` alongside
    them), `vllm:num_requests_waiting` and `vllm:kv_cache_usage_perc` for
    saturation on either server, and `vllm:e2e_request_latency_seconds` on
    the embedding server during indexing, when embedding requests arrive in
    bulk. If end-to-end latency grows while these stay flat, the bottleneck
    is outside vLLM — usually vector-store search or document loading in the
    framework process.
