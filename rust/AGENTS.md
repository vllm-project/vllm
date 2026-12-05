# Alternative Frontend to vLLM Engine in Rust

This project implements an alternative, Rust-native frontend to the vLLM Engine. It is still experimental and actively evolving. The Python frontend is the behavioral reference for the OpenAI-compatible API; see [Python frontend parity](#python-frontend-parity).

## Crate ownership

Requests flow `HTTP/gRPC DTO → chat or text request → engine request`. Dependencies point downward: lower crates know nothing about the crates above them. Put a rule in the crate that owns its semantics, even if only one protocol triggers it today.

Model-specific behavior lives in that model's renderer, parser, or processor modules. For a new model, shared code gains only registration rows: no checks on the model type or name, no guards that turn a model away from a generic path, and no model names in error messages. When a model needs something a shared interface cannot express, generalize that interface in its own model-neutral change with existing call sites unchanged, rather than adding a parallel mode beside it; do not add support for a configuration setting no current checkpoint uses.

| Crate | Owns |
| --- | --- |
| `vllm-server` | HTTP and gRPC entry points, wire DTOs and wire-level validation, lowering DTOs into chat or text requests, building responses, error mapping |
| `vllm-proto` | gRPC protobuf definitions |
| `vllm-chat` | Chat template rendering, multimodal inputs, structured assistant events, driving reasoning and tool parsers, response aggregation |
| `vllm-parser` | Parser traits, the shared parsing building blocks (marker scanners, the delimited reasoning parser, JSON tool-call scaffolding), the generic `hf` and combined parsers, and output grammars; protocol recognition only |
| `vllm-models` | Model families: their registration rows, native renderers, reasoning, tool, and unified parsers, and multimodal specs, registered into a `ModelRegistry` |
| `vllm-text` | Prompt text handling, tokenizer and model loading, incremental detokenization, lowering text requests into engine generate requests |
| `vllm-tokenizer` | Tokenizer backends and incremental decoding |
| `vllm-llm` | Token-in/token-out facade over the engine client, with request timing, metrics, and stats |
| `vllm-engine-core-client` | ZMQ transport and the MessagePack protocol to the engine core |
| `vllm-cmd` (`vllm-rs`) | CLI entry points and process wiring |

The remaining crates are tooling and infrastructure (`vllm-metrics`, `vllm-tracing`, `vllm-build-info`, `vllm-managed-engine`, `vllm-mock-engine`, `vllm-bench`). Check `Cargo.toml` for the current dependency graph before adding a cross-crate dependency. No generic crate depends on `vllm-models`, not even for tests; only `vllm-cmd` and `vllm-bench` do.

A PR that touches only one family in `vllm-models` (`src/<family>/`, its row in `FAMILIES`, and its lines in the registry surface snapshot and selection table) is a model PR: its tests and replay validate it, and it gets a light review. A PR that touches a generic crate is a core PR. Do not fold a generic change into a model PR; land it first as its own model-neutral core PR.

Each family is a private module in its own directory, `src/<family>/`: its `mod.rs` exposes `register`, and each kind it provides is a submodule (`renderer`, `reasoning`, `tool`, `unified`, `multimodal`). Every registered implementation has an inherent `pub fn create(ctx)` returning the erased type (`Result<Box<dyn ToolParser>>`, likewise for the other parser kinds, and `Result<DynChatRenderer>` for a renderer) and registers as `.register(name, Type::create)`. A family that defines a format others adopt exports the format's core and its configuration type as `pub(crate)` items; other families use only those exports, never internals, imports run one way, and a change to an exported item is the owner's model PR, reviewed with its users in view. `vllm-parser` holds only model-neutral building blocks, so a format a model defined stays in that model's family even when others adopt it; a family that reuses another family's parser unchanged does so by registered name, not by import.

The extension SPI is the registries, the traits they hold, and domain primitives. Decide `pub` in a generic crate by who owns the invariant:

1. **Internal mutable state or containers** (registry internals, stream state, queues): refuse. Offer a read-only accessor or a narrow trait instead.
2. **Domain primitives and layer facades** with self-contained contracts (marker scanners, the delimited reasoning parser, JSON tool-call scaffolding, schema helpers): approve, so a family need not copy core logic.
3. **Hooks carved into one built-in model** so a variant can reuse it: refuse by default. The variant copies the code into its own family, unless the difference is a dimension the family itself defines.

Items public only so sibling crates can call them are not SPI: mark them `#[doc(hidden)]` or document them as internal. The built-in families are the fit test: an item no family needs has no evidence of being useful SPI.

## Design principles

1. **Trace the actual path before changing it.** Explain a bug with a concrete input and output, then ask whether the structure that produces it is needed at all; removing an unneeded task or branch often beats patching it.
2. **Use strong types for known semantics.** Enums, structs, borrowed views, and typed errors replace strings, flags, and loose JSON for things like modalities, sampling modes, tool choice, and response format. Make the meaning of an absent `Option`, an empty collection, and the point where defaults apply visible in the code. Stop where the type costs more than it buys: a newtype needs a concrete constraint, such as rejecting invalid values at parse time or preventing invalid combinations.
3. **Give each type and parameter one owner.** A type carries only the fields its own consumer reads; when splitting fields out of a request type, use `#[serde(flatten)]` so the wire shape stays unchanged. Trait methods take only what implementations read. A parameter every caller passes with the same value belongs inside the type that owns it. A layer defines its own type only where it decides on, changes, or re-represents a value; values it passes through keep the protocol type rather than a field-by-field copy. Derive state from the owner's fields through a view instead of storing a parallel field that must be kept in sync.
4. **Prefer a small library over a framework.** Extract shared semantics as a small trait plus a few building blocks, not a config-driven engine with knobs for each consumer. Before adding a flag and new branches, try expressing the new mode as a value in the existing data path. A capability only one caller needs generalizes the shared core internally while the existing single-case entry point stays the default. A little duplication across separate responsibilities is fine.
5. **Fix configuration at construction; pass events to methods.** Policies, clients, and model config are fixed when the owner is built, ideally once at model load; requests, deltas, and chunks are method arguments. How one call treats its input, such as whether client text may match special tokens, is an argument of that call chosen by the caller that knows the input's trust, not configuration fixed at load. Parsers and streams keep construction, per-chunk updates, and finishing as separate steps. Register a resource and its cleanup together, and walk the success, error, cancellation, and drop paths. Where async cancellation opens a window, hold an RAII guard before the first relevant `.await`.
6. **Tie every defensive check to a reachable input.** For each check, name the input that reaches it, what goes wrong without it, and which code owns it: the code that consumes the input, checking only what that consumer reads. Normalize first, then validate canonical values in one place. A branch that silently narrows output is worse than no branch. Warnings follow the same rule: emit one at the point where behavior is actually dropped, and say what the drop can cause.
7. **Reject behavior that is not implemented.** A request field or CLI flag set to a non-default value whose behavior the Rust frontend does not implement returns a 400 or fails at startup; it is not warned about and ignored. Flags that have no meaning in the Rust frontend are accepted as documented no-ops (search for `Noop`). A value the frontend only forwards to an engine that implements it counts as implemented and stays unread, passed through rather than mirrored in default-only types. An environment variable that gates behavior is a hidden CLI flag bound to it, so both share one refusal path. A model whose capability the frontend cannot serve at all fails at launch with a hint.

    ```rust
    if request.sampling_params.include_stop_str_in_output == Some(true) {
        bail_invalid_request!(
            param = "include_stop_str_in_output",
            "include_stop_str_in_output is not supported."
        );
    }
    ```

8. **Keep compatibility code to real consumers.** Internal Rust APIs can change freely: migrate the callers and delete the old path in the same PR. A compatibility layer on a wire contract needs an actual consumer, such as independently versioned gRPC clients or a rolling upgrade, and stays narrow at the wire boundary. The public gRPC wire is not broken; fix a wrong field additively (on requests, move the old field and its replacement into a `oneof`; on responses, add a parallel field and fill both). Components of one build that talk point to point serialize the existing Rust types and stay out of the published proto.

## Request validation

Define each request invariant once (single source of truth), in the lowest layer that owns its semantics:

- **Wire parsing (`serde`)**: JSON shape, field types, and closed wire enums. HTTP handlers take `Result<Json<T>, JsonRejection>` directly (which extracts `body.<path>` on data errors); do not add `validator` derive macros or duplicate bounds onto DTO structs.
- **Route boundary (`vllm-server` `validate.rs` / `convert.rs`)**: protocol-only invariants that lower crates do not see (such as `stream_options` requiring `stream`, `top_logprobs` requiring `logprobs`, or route-specific `metadata` limits), lowering-time format conversions, and server-state or per-route policy checks (`model_names.check`, `VLLM_MAX_N_SEQUENCES`). Keep temporary rejections of unimplemented fields isolated in `reject_unsupported_fields`.
- **Shared domain (`vllm-text` / `vllm-chat`)**: cross-route rules — sampling parameter bounds, `max_tokens >= 1`, `min_tokens <= max_tokens`, logprobs, stop strings (non-empty and `VLLM_MAX_STOP_STRINGS`), token IDs and vocab bounds, `cache_salt`, prompt length and truncation, chat messages, tools, templates, and multimodal limits.
- **Fault classification and `param`**: `vllm_text::Error::kind()` and `vllm_chat::Error::kind()` classify every variant exhaustively into `ErrorKind::InvalidRequest { param }` (HTTP 400, gRPC `INVALID_ARGUMENT`), `ErrorKind::Unprocessable` (well-formed but names content that cannot be used, such as a media URL that cannot be fetched: HTTP 422, gRPC `INVALID_ARGUMENT`), `ErrorKind::Unavailable` (a request that cannot be taken now: HTTP 503, gRPC `UNAVAILABLE`) or `ErrorKind::Internal` (HTTP 500, gRPC `INTERNAL`). Each transport maps the kind once, wherever the error surfaces: preparation, submission or the output stream. Report the shared layer's canonical `param` name without per-protocol remapping, and leave `param` as `None` only for cross-field or non-field errors.

Upper stages may call the owner's check early to short-circuit before expensive work such as chat template rendering or outbound media fetches.

## Python frontend parity

- For a model's prompt and output format, the checkpoint (chat template, tokenizer files, and any official encoder or parser shipped with it) is the contract. The Python frontend's support for that model is another port held to the same standard, not a spec; reproduce none of its incidental behavior, such as Python float spelling or schema coercion of JSON tool-call arguments.
- Match the Python frontend's wire behavior: serialization, omitted fields versus `null`, defaults, error status codes, and SSE frame order. Check the actual output, not the Python source alone.
- When porting from Python, compare the port against the original line by line. Each deviation in observable behavior needs a basis (the wire contract, the official chat template or checkpoint files, or a reference implementation) and a note in the code or the PR description.
- Port the contract, not incidental behavior. Do not reproduce a Python workaround or an edge-case quirk that no client depends on; do document the divergence. For OpenAI-compatible request handling where Python's behavior may be incidental, the OpenAI API itself is the reference.
- Parity is in behavior, not structure. Rust types, ownership, and library usage stay idiomatic, and wire parity does not require Python's field placement.
- When a behavior fix changes a contract both frontends share, keep them consistent; a small fix in the Python owner that the change directly needs can land in the same PR.

## Renderers

- A renderer keeps template text and client text apart and chooses how each is encoded per call (design principle 5), so a control-token spelling in user content stays text. Which added tokens client text may still match is a fact of the vocabulary: none at all when control tokens are not flagged special, only the non-special ones when those are ordinary text pieces. Segment boundaries follow the reference encoder.
- Content the model produced and the client replays, such as malformed tool-call `arguments` in assistant history, is rendered best-effort rather than rejected, even when the model's reference encoder raises on it; a 400 here breaks every later turn of the conversation. Design principle 7 covers unimplemented request options, not replayed content.
- JSON in prompts uses the template's separators and the workspace's standard serializer; do not emulate Python's float or repr spelling.
- Stop tokens come from the shared EOS resolution over the checkpoint's generation and tokenizer configs; a renderer adds no stop-token enforcement of its own.

## Parsers

- A parser recognizes its protocol and emits ordered events, keeping only the state parsing needs. Response aggregation, assigning tool-call IDs, output policy, and the request lifecycle belong to the callers in `vllm-chat` and `vllm-server`; a parser reports a tool-call ID only when the model generated it.
- Non-streaming output consumes the final state of the streaming parser, so both modes have one source for content and IDs.
- A model whose behavior differs gets its own parser type: a thin wrapper that delegates generic parsing and overrides one extension point. Register one type under several names only when the behavior is identical.
- Derive the initial state from the real rendered prompt, such as a reasoning block the chat template already opened. Where the parser receives decoded tokens, match structural markers by token identity rather than by spelling alone (search for `Marker::token`), and preserve whitespace and chunk boundaries.
- Set the supported input shapes by what official chat templates and real generation produce. Handcrafted malformed inputs are fine for robustness tests but are not regressions without a real trigger.
- A parser adds no recovery for nonconforming output (misspelled markers, off-spec JSON, string or non-object arguments) unless the cause is general, such as truncation; a malformed call fails the parse and the output layer falls back to text. Keep tolerance for what real models emit without a grammar, such as reopening reasoning on its start token after the prompt closed it: a parser cannot assume a grammar is running.
- JSON tool-call arguments pass through as the model generated them: no re-serialization and no schema coercion (schema-based conversion is for formats whose values are text, such as XML-style parameters). Parsed arguments keep the form the renderer writes, so a parse-then-render round trip is byte-identical.
- A unified parser's output grammar covers generation from token zero, reasoning included, as the sibling native parsers do.
- Before writing a parser, read the sibling parsers of the same shape and build on their shared primitives for markers, buffering, and JSON scanning. A parser that mirrors another implementation's control flow (regexes, hand-written byte scanners, chains of fallbacks for malformed output) gets rewritten.
- When writing parsers with `winnow`:
    - Prefer a declarative parser shape over imperative step-by-step parsing, as long as it's more readable and maintainable.
    - Prefer tuple-based parser composition over calling `parse_next` one parser at a time.
    - Prefer built-in combinators and token parsers before adding local helpers.
    - Add short documentation comments like `Parse a ..` to all local parser/combinator functions.
    - Reuse existing utilities from `utils` module as much as possible, and add new ones there if needed.

## Coding Styles

- Always use workspace dependencies for Cargo crates.
- Split code into modules by what they own. Every new file, helper, wrapper, and parameter needs a responsibility you can name; inline helpers that only forward a call, and widen visibility only as far as actual callers require. A separate crate needs a heavy dependency to isolate or a real transport boundary; self-contained logic gets its own module in the crate that owns the concept, with its tests beside it.
- When refactoring or reconstructing code, always preserve the original comments and documentation VERBATIM, if applicable.
- If not specified, default to writing concise Rust documentation and comments that match the style of the existing codebase when generating code. Comments explain contracts, non-obvious invariants, and reasons; they do not narrate the code.
- When migrating code from Python or any other language, preserve the original documentation comments whenever they still make sense in the Rust code.
- Although you might be asked to only implement or migrate minimal functionality at the beginning, you should still leave necessary `TODO` comments in the code for the future improvements of the lacked features, so that it's easier for the next iteration to build upon the existing codebase.
- Reuse the vocabulary already in the codebase and the protocol. Names state roles and effects, and a rename propagates through locals, tests, comments, and docs. Names do not imply relationships that do not exist or borrow a neighbouring layer's term; a helper is named for its operation, not its current caller; a boolean switch is a verb phrase.
- Derive serialization with Serde attributes instead of hand-writing it; absorb schema variants with `#[serde(alias)]` instead of parallel fields. Choose `Display` or `Debug` by meaning.
- In a trait, the general operation is the required method and special cases are provided on top of it. Give a type its text format through `impl FromStr`, and add methods on foreign types with `easy_ext`.
- Sibling servers and listeners stay symmetric; a server-generic option is exposed on every server through one shared flag struct.
- Parse JSON files from a model checkpoint (`config.json`, `tokenizer_config.json`, processor configs, `chat_template.json`) with `parse_checkpoint_json`, which, like Python's `json`, accepts the bare `NaN` and `Infinity` some of them contain. JSON that is not a checkpoint file (request bodies, model output, CLI values) stays on `serde_json`.
- Rust error handling:
    - Error types describe the categories their layer actually produces. Use `#[from]` and `?` for one-to-one conversions between typed errors, and an explicit `map_err` where a general type carries several meanings.
    - Where an error that may carry a source chain becomes a string (client message, log or trace field), use the report form from `thiserror-ext` (`ToReportString`, `AsReport`); a leaf error with no source may use `Display`.
    - HTTP handlers return `Result<Response, ApiError>` and propagate failures with `?`. Express "unsupported" with an existing typed error variant mapped at the boundary, not an `Option` stacked on a `Result`.
    - For `Error` variants that are primarily free-form text, prefer a struct variant with a `message: String` field. `thiserror_ext::Macro` will auto-derive `foo!(...)` and `bail_foo!(...)` helper macros from that shape.
        - Use `foo!(...)` when you need to construct an error value inside an expression, such as `Err(foo!(...))`, `.ok_or_else(|| foo!(...))`, or `Err::<(), _>(foo!(...))?`.
        - Use `bail_foo!(...)` only in statement positions where you want to exit the current `Result`-returning function immediately. Prefer it over `return Err(foo!(...))` in those cases.
        - If a variant has extra structured fields, prefer the generated macro form `foo!(field = value, "message")` rather than manually writing `Error::Foo { ... }`.
- Currently the project is only targeting Unix-like platforms, so it's fine to use Unix-specific APIs without extra compatibility layers like `cfg(unix)`
- Encode a rule that can be checked mechanically in `clippy.toml` or `deny.toml` rather than here; for example, `clippy.toml` disallows the locking Prometheus histogram.

## Testing

- For behavior that crosses crates, assert on the final consumer's output.
- A useful test fails on a naive or broken implementation and keeps passing when only the internals are restructured. Prove a regression test by reverting the fix and watching it fail.
- Prefer snapshot testing with the `expect-test` crate over writing multiple `assert_eq!` statements on individual fields. Use `expect_test::expect![[...]].assert_debug_eq(...)` to snapshot the `Debug` output of the entire struct.
    - Write `expect![[""]]` as a placeholder first, then run `UPDATE_EXPECT=1 cargo test` to auto-fill the snapshot content.
    - For values containing non-deterministic data (e.g., UUIDs), set them to a fixed value like `"<placeholder>"` before snapshotting.
    - Use `expect_file!` for large outputs, and read every generated snapshot before committing it. Identical snapshots across variants that should differ mean the test misses the distinction.
- In tests, avoid hand-writing full request struct literals when only a few fields matter. Prefer test fixtures such as `for_test()` with struct update syntax, so newly added fields do not force mechanical edits across many tests.
- Prefer deterministic synchronization in async and integration tests, such as channels, barriers, explicit handshakes, or observable state transitions, instead of `sleep`-based timing assumptions.
    - Use `sleep` only as a last resort when there is no better observable synchronization point.
- A pure refactor usually needs no new unit tests. Do not skip tests silently; an explicit skip is fine when the environment lacks a precondition. A test that needs checkpoint files loads a public tokenizer from the Hub, or is `#[ignore = "<reason>"]` when the files are private; it never returns early because an environment variable is unset.
- The synthetic test tokenizer does not model checkpoint facts such as special flags or added-token boundaries. Behavior that depends on them, such as whether decoding keeps a marker or how client text tokenizes, needs a test against the real tokenizer.
- Do not vendor large real corpora such as collections of chat templates; distill each real failure class into a minimal synthetic fixture.
- When Python server tests run against the Rust frontend, loosen a test to accept both behaviors only for differences both sides accept (field presence, error wording), never on the behavior under test.
- Always run test with `cargo nextest run` instead of `cargo test`, if available, as it's much faster.

## Validation

Match the evidence to the claim, and say which layer it reached:

- A refactor preserves behavior: compilation and the existing tests of the touched crates; the full suites of dependent crates are left to CI.
- A renderer or serializer matches its reference (the checkpoint's encoder or template, or Python): the final wire output, rendered prompt, or complete token IDs, including defaults and edge cases. A new model's renderer and parsers also get a case in the real-tokenizer roundtrip harness (search for `roundtrip_tests!`), which checks render → parse and records grammar replay. A failing case is fixed in the renderer or parser, not accepted by setting a harness option.
- HTTP or gRPC handling and error mapping: the in-process route and gRPC tests against the scripted engine in `vllm_engine_core_client::mock_engine`. A live server is needed only for claims about deployment and process wiring.
- Load, soak, or transport throughput: the `vllm-mock-engine` binary. It emits random tokens, so it cannot establish anything about model output.
- Model output, reasoning, tool calls, or structured output: a real checkpoint, with a paired baseline when quality is the question.

For performance claims, measure with `vllm-bench`, count failed requests, and report wall time and CPU time separately when the code runs work in parallel. An opt-in feature adds no locks, allocations, or lookups to the request path when it is disabled.

## Before opening a PR

- Keep mechanical moves in separate commits from semantic changes.
- Read the final diff against `main`. Every hunk outside the model's own modules needs a reason the feature requires; revert incidental renames, moves, and comment edits, and changes to other models' paths the feature does not use. Diff size is not the target.
- Rust frontend support for an API the user docs already describe adds no Rust-specific docs section. When it makes a line such as "the Rust frontend does not support X yet" stale, delete the line, and keep Rust-only differences in the PR description.
- In the PR description, list any intentional deviation from this guide or from the Python frontend's behavior, with the reason.
