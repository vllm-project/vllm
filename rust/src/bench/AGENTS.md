# vllm-bench

Run from the `rust/` workspace:

```bash
cargo build -p vllm-bench --release
cargo nextest run -p vllm-bench
# Ignored integration tests download a tokenizer.
cargo nextest run -p vllm-bench --run-ignored=only
```

Without nextest, use `cargo test -p vllm-bench` or add `-- --ignored` for ignored tests.

See the [architecture](README.md#architecture), [usage examples](README.md#usage-examples) and [tokenizer fallback](README.md#tokenizer-support). Use `127.0.0.1` for IPv4-only local servers.

- Keep HTTP on native TLS. Use `src/hub.rs` for Hugging Face downloads.
- Preserve [Python CLI and JSON parity](README.md#behavioral-parity-with-python), including the optional `steady_state` result.
- Parse streaming usage independently of choices. The final chunk can carry `usage.completion_tokens` with `"choices":[]`.
- Share pre-serialized multimodal JSON across requests to avoid copying base64 data.
- For `prompt_list`, embeddings send all inputs. Reranking uses the first as the query and the rest as documents.
