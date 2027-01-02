# gRPC protocol

This directory is the canonical source for vLLM's gRPC schema.

See [context parallel deployment](../../docs/serving/context_parallel_deployment.md)
for effective attention block-size metadata in Python and `Control.GetServerInfo`.

Schema updates are no longer published to the Buf Schema Registry. Rust consumers
should use `vllm-proto` from crates.io; consumers in other languages can generate
bindings from the `.proto` files in this directory. Buf still builds and lints
the schemas on pull requests, including on forks.

## Schema conventions

Carry a free-form JSON object in a `string` field named `*_json`, not in a
`google.protobuf.Struct`: `Struct` numbers are doubles, so integers beyond
2^53, such as 64-bit block hashes, lose precision. The existing `Struct` fields
are to be deprecated: on requests each one shares a oneof with its `*_json`
form, and responses set both. Options with a fixed set of keys get a typed
message instead.

## Rust crate

`vllm-proto` exposes the Prost message types and Tonic client and server modules for all APIs:

```toml
[dependencies]
vllm-proto = "0.7"
```

For example, import `vllm_proto::inference_client::InferenceClient`,
`vllm_proto::control_client::ControlClient`, or
`vllm_proto::kv_events_client::KvEventsClient`. The vLLM frontend uses this same crate.
The package includes the canonical `.proto` files and generates bindings during
compilation using `protox` and `tonic-prost-build`. Consumers do not need Buf
credentials, the vLLM checkout, or a separately installed `protoc`.

### Versioning and releases

The crate has its own version in `Cargo.toml`, independent of the vLLM release
number and the other Rust workspace crates. Release it when changes to the
schema, generated Rust API, or dependencies require a new version. Review both
Rust API and protobuf wire compatibility when choosing the version bump;
a wire-compatible schema addition can still break Rust callers.

On pull requests and releases, `cargo-semver-checks` compares the crate with its
latest published version. Include any required version bump in the protocol
change PR. This check becomes available after the first manual publication.

1. Update the crate version in `rust/proto/Cargo.toml` and update `rust/Cargo.lock`.
2. Run `cargo publish --manifest-path rust/proto/Cargo.toml --locked --dry-run`
   and the frontend gRPC tests. Record the tested vLLM releases or revisions in
   the release notes; matching crate versions alone do not establish runtime compatibility.
3. After the change merges, create a `proto-v<version>` tag on that commit.
   The `proto-crate.yml` workflow checks that the tag matches the crate version,
   verifies the package, and publishes it to crates.io.

There is no scheduled crate publication. Pull requests and manual workflow runs only
verify packaging, including on forks. Retry a failed release by rerunning its
tag workflow; crates.io versions cannot be overwritten.

### Publisher setup

A vLLM maintainer must publish the first version and establish the crate's owners.
For subsequent releases, configure [crates.io Trusted Publishing](https://crates.io/docs/trusted-publishing)
for repository `vllm-project/vllm`, workflow `proto-crate.yml`, and environment
`crates-io`. Configure that GitHub environment to allow `proto-v*` release tags.
Only tag pushes in the upstream repository can publish; forks do not obtain
publishing credentials.

## Prompt embeddings

`GenerateRequest.prompt_embeds` (oneof member 22) carries a `PromptEmbeds`
message. Its `embeddings` field is a `Tensor` with shape
`[num_tokens, hidden_size]` and dtype `TENSOR_DTYPE_FLOAT32`,
`TENSOR_DTYPE_FLOAT16`, or `TENSOR_DTYPE_BFLOAT16`. Its `data` field holds all
rows, including unused rows, in dense, little-endian, row-major order without
padding.

Pure embeddings leave `token_ids` and `is_token_ids` empty. Mixed prompts set
both to `num_tokens` entries, with at least one `false` in `is_token_ids`.
At position `i`, `true` selects a token lookup of `token_ids[i]`; `false`
selects tensor row `i` and ignores `token_ids[i]`.

Enable prompt embeddings on an engine with a gRPC listener, for example
`vllm-rs serve <model> --grpc-port 50051 -- --enable-prompt-embeds`. The frontend
reads the embedding width and model dtype from the engine's ready response.
It converts input embeddings to the common model dtype before submission and
prefix hashing. The frontend returns `INVALID_ARGUMENT` when the feature is
off, the model widths or dtypes disagree, or the request is malformed. Older
servers do not know oneof member 22 and reject the request rather than ignoring
the embeddings.

Limits:

- `data` must be exactly `num_tokens * hidden_size * element_size` bytes,
  where `element_size` is 4 for float32 and 2 for float16 and bfloat16. It must
  be at most 16 MiB and fit within gRPC message limits.
- Both dimensions must be positive. `hidden_size` must match the model's
  embedding width, and `num_tokens` must not exceed the smallest context length
  of the engine ranks.
- Aggregated generation only. Requests with KV or EC transfer parameters or KV
  hints are rejected.
- Prompt token echo, prompt logprobs, `truncate_prompt_tokens`, and media are
  rejected with embeddings.
- The frontend preserves the caller's `cache_salt`. For mixed prompts on engines
  affected by [#56655](https://github.com/vllm-project/vllm/issues/56655), use
  `--no-enable-prefix-caching` and avoid KV connectors that reuse prefixes.
  Different lookup masks can incorrectly share a cached prefix. See the proposed
  fix in [#56656](https://github.com/vllm-project/vllm/pull/56656).

## KV cache events

`KvEvents.SubscribeKvEvents` streams the KV cache events of an engine started
with `--kv-events-config '{"enable_kv_cache_events": true}'`, one stream per
data-parallel rank, with the same batches and sequence numbers as the engine's
ZMQ publisher. Start the frontend with `--grpc-port`; no separate KV event
port needs configuring: at startup the frontend gives each engine a private
events address, which the publisher binds in addition to
its configured endpoint: IPC when every engine it connects to runs on its node,
and TCP on each engine's own node otherwise (under
`VLLM_USE_RUST_FRONTEND=1 vllm serve`, only for the engines on other nodes).
`Control.GetKvEventSources` lists the stream as a source with transport `grpc`.

The stream carries live batches only, from the next one the engine publishes;
the frontend keeps no history and does not replay. As with a ZMQ subscriber, a
gap in the sequence numbers means batches were lost.

Each batch is one gRPC message. Requests that set `kv_cache_report_mode=full`
can produce batches above the 4 MiB that gRPC clients accept by default, so
subscribers should raise their receive limit.
