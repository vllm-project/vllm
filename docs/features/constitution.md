# Serve-Time Constitution

vLLM can inject an operator-supplied document (a "constitution") as leading system-level
content in every chat-like request, before the chat template runs. The document is
server-owned: it is configured when the server starts, is not exposed to clients, and
clients cannot inspect, override, or disable it.

A constitution is typically a behavioral policy document (for example, a safety or
compliance policy) that the operator wants every request served against, regardless of
what the client sends.

## Quickstart

Point `--constitution` at a UTF-8 markdown file, or pass the text inline:

```bash
vllm serve meta-llama/Llama-3.1-8B-Instruct --constitution /path/to/constitution.md
```

```bash
vllm serve meta-llama/Llama-3.1-8B-Instruct \
    --constitution "You are a careful assistant. Be honest and safe."
```

The default is unset: no content is injected unless the flag is given. The value is
read once at server startup; it cannot be changed per request.

## How it is applied

`--constitution-mode` controls placement when the request already starts with a system
or developer message:

- `auto` (default): merge the constitution into that leading system/developer message.
- `prepend`: add a separate leading system message with the constitution before it.

If the request has no leading system/developer message, a system message containing the
constitution is added either way.

For models rendered with the harmony format (gpt-oss), the constitution is merged into
the harmony instructions instead.

Injection happens at render time and applies to the Chat Completions, Responses,
Anthropic Messages, and Cohere APIs, and to `/tokenize`.

!!! note
    `auto` is the default because some chat templates enforce strict system/user
    alternation and reject two consecutive system messages. If your template supports
    repeated system messages, `prepend` keeps the constitution as a standalone message.

## Attestation

The constitution's SHA-256 digest and mode are part of the render fingerprint, so
servers running with different policies produce different fingerprints. The digest is
also reported by `/server_info` (available when `VLLM_SERVER_DEV_MODE=1`) as
`constitution: {active, sha256}`, and logged at startup. The document's content is
never logged.

## Size considerations

The constitution consumes context on every request. vLLM logs the approximate token
count at startup and warns when the document exceeds roughly 10% of `max_model_len`.
Prefix caching makes repeated serving of the same leading tokens inexpensive; very
large documents still reduce usable context.

## Limitations

- Python frontend only. With `VLLM_USE_RUST_FRONTEND=1`, the flag is ignored with a
  warning.
- File path or inline text is resolved once at startup; editing the file later has no
  effect until the server restarts.
- The constitution applies to chat-like requests rendered by the renderer. It does not
  apply to `/v1/completions`.

## Verify it is active

```bash
# The rendered prompt contains the constitution text
curl --fail --silent http://localhost:8000/tokenize \
    -H "Content-Type: application/json" \
    -d '{"model": "meta-llama/Llama-3.1-8B-Instruct",
         "messages": [{"role": "user", "content": "hi"}]}'

# /server_info reports the policy digest (requires VLLM_SERVER_DEV_MODE=1)
curl --fail --silent http://localhost:8000/server_info
```
