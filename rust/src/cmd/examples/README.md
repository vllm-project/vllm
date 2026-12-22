# `vllm-rs` CLI Quick Start

Start Qwen3 with one managed `vllm-rs serve` command from the repo root:

```bash
HF_HUB_OFFLINE=1 \
VLLM_CPU_KVCACHE_SPACE=2 \
VLLM_HOST_IP=127.0.0.1 \
cargo run --bin vllm-rs -- serve \
  Qwen/Qwen3-0.6B \
  --python ../vllm/.venv/bin/python \
  --max-model-len 512 \
  -- \
  --dtype float16
```

This launches:

- a managed headless Python `vllm` engine
- the Rust OpenAI-compatible frontend on `127.0.0.1:8000`

All Python engine arguments must be placed after `--`. Arguments before `--` are parsed by the Rust
frontend itself.

You can then send OpenAI-style requests to the Rust frontend:

```bash
curl http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen/Qwen3-0.6B",
    "messages": [{"role": "user", "content": "What is the capital of France?"}],
    "stream": true
  }'
```

If you already started headless `vllm` yourself, use `frontend` instead:

```bash
cargo run --bin vllm-rs -- frontend \
  --handshake-address tcp://127.0.0.1:62100 \
  Qwen/Qwen3-0.6B
```

## Embedding the CLI

A Rust application that brings its own engine can take the server flags of `vllm-rs serve` next to
its own. [`provided_llm.rs`](provided_llm.rs) serves an in-process engine that answers every request
with `--reply`, and needs only the model's tokenizer and config files:

```bash
cargo run -p vllm-cmd --example provided_llm -- \
  Qwen/Qwen3-0.6B \
  --served-model-name example \
  --reply "The answer is 42."
```

Flags that need vLLM's engine core, such as `--lora-modules` and `--stream-interval`, are not part of
them, so the application can declare its own flags under those names. An option that the server shares
with the engine keeps its whole value in `ServerArgs`: the server reads only `backend` of
`--structured-outputs-config`, and the application can read the other fields for its engine.

The flags are plain clap arguments. The Python spellings that `vllm-rs serve` rewrites before clap
sees them, such as `--structured-outputs-config.backend guidance`, are not accepted; pass nested
options as JSON, such as `--structured-outputs-config '{"backend": "guidance"}'`.

The application needs only the `frontend` feature of `vllm-cmd`, which leaves out the benchmark
client and its dependencies:

```toml
vllm-cmd = { path = "...", default-features = false, features = ["frontend"] }
```
