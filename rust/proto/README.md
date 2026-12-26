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

## KV event discovery

`Control.GetKvEventSources` returns event sources even when the engine cannot
describe its prefix lookup policy. The optional `kv_routing_capabilities_json`
field contains a JSON object with `schema_version: 1` and a `ranks` array.
The frontend reads it from the engine startup handshake. Discovery does not
run a scheduler query for each inference request.

Match each entry's global `rank` and `publisher_topic` to a ZMQ source's
`data_parallel_rank` and `topic`. Use a unique topic per worker instance.
The live gRPC stream for the same rank does not add another layout.
Each entry describes the served model, full-width `sha256_cbor` hash chain
(`root_hash` in hex and `hash_block_size` in tokens), partial hash hits,
and the ordered `groups`. Each group identifies its index, cache kind,
block size in tokens and applicable window or checkpoint policy.

The initial report requires prefix caching, full-width event hashes, and
a named ZMQ publisher with replay. If any local engine lacks a supported
policy, such as a custom scheduler, the frontend omits the field.
Consumers should use an explicit layout for absent or
unknown versions. Connector-specific storage keys and shard mappings
require separate configuration.

Use `hash_lookahead_tokens` to bound prefix reuse. `speculative_tokens`
reports scheduled drafts. A producer with `prefill_skip_draft_verification`
schedules none, but reports the configured draft count if its hashes
still require lookahead. Do not subtract draft blocks again.
For Mooncake P/D, apply `prefill_backoff.min_tokens` and any
`checkpoint_alignment_tokens` before estimating the prefill hit.
`DFlashSlidingWindowSpec` requires a window anchored at the request end.
Reject that layout if the consumer only supports ordinary sliding windows.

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
