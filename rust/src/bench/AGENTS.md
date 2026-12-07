# AGENTS.md

## Project Overview

Rust rewrite of `vllm bench serve` — a high-performance benchmark client for vLLM serving endpoints. Standalone binary, no Python dependency at runtime.

Member crate `vllm-bench` of the `rust/` workspace. Uses workspace dependencies and lints; the workspace `[profile.release]` (thin LTO, `panic = "abort"`) applies. Note the workspace bans rustls/ring (`rust/deny.toml`) — all HTTP must stay on native-tls, which is why HF Hub downloads go through `src/hub.rs` (hf-hub's async reqwest/native-tls API) instead of hf-hub's ureq backend.

## Build & Test

Run from the `rust/` workspace root:

```bash
# Build release binary (rust/target/release/vllm-bench)
cargo build -p vllm-bench --release

# Run the default test suite
cargo nextest run -p vllm-bench

# Run ignored integration tests (requires network for tokenizer download)
cargo nextest run -p vllm-bench --run-ignored=only
```

If nextest is unavailable, use `cargo test -p vllm-bench`. Add `-- --ignored` to run only the ignored tests.

## Working on the benchmark

The [crate architecture](README.md#architecture) covers backend dispatch, dataset generation and metrics. See the [usage examples](README.md#usage-examples) for commands and the [Python parity notes](README.md#behavioral-parity-with-python) before changing CLI or JSON output.

- JSON output must match Python `vllm bench serve`. Keep the closed-loop `steady_state` result optional for backwards compatibility.
- Share pre-serialized multimodal JSON fragments across requests to avoid copying base64 image data.
- Pooling batches and reranking share `prompt_list`: embeddings send an array of inputs, while reranking uses the first item as the query and the rest as documents.

## Common Issues

- **localhost vs 127.0.0.1**: Some systems resolve `localhost` to IPv6 `::1` while vLLM listens on IPv4 only. Use `127.0.0.1` or the actual hostname.
- **Models without tokenizer.json** (e.g., `nvidia/Kimi-K2.5-NVFP4`): Automatically falls back to server-side tokenization. Can also use `--tokenizer` to point to a model with `tokenizer.json`.
- **usage.completion_tokens parsing**: vLLM sends final usage chunk with `"choices":[]` (empty array). The usage `if` must be separate from the choices `if` (not `else if`).
