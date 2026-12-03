# po-2026 — local model service (Mellum 2.1 12B A2.5B Thinking AWQ)

**Serving since 2026-12-03 11:59:50Z** on `127.0.0.1:5027`, loopback only, no API key.
Replaces Inkling-2-Mini Q2_K_XL, which could not hold a conversation (served with
`-c 8192`) and is preserved stopped as the rollback.

| | |
|---|---|
| Container | `po2026-mellum-awq` (policy `unless-stopped`) |
| Image | `vllm/vllm-openai:v0.23.0` |
| Model | `cyankiwi/Mellum2.1-12B-A2.5B-Thinking-AWQ-INT4` |
| Snapshot | `27089ca421c27c0b6289c1317c10ec974a8254d7` (bind-mounted read-only) |
| Served ids | `po2026-mellum-awq`, `mellum-12b` |
| Launcher | [`../../scripts/deploy/start-mellum-po2026.ps1`](../../scripts/deploy/start-mellum-po2026.ps1) |
| GPU | RTX 3080 Ti Laptop, 16 384 MiB, compute capability **8.6** |

## Configuration, and why each value

```
--max-model-len 131072          model declares 131072 (config.json), no rope scaling
--max-num-batched-tokens 8192   pins the profiling forward; without it, raising the
                                context shrinks the KV cache
--max-num-seqs 4
--gpu-memory-utilization 0.80
--kv-cache-dtype auto           fp16. fp8 KV needs SM 8.9+; this GPU is 8.6
--enable-prefix-caching
--reasoning-parser qwen3
--enable-auto-tool-choice --tool-call-parser hermes
```

Measured at boot: **276 171 KV tokens**, `Maximum concurrency for 131,072 tokens per
request: 2.11x`. Boot 11:55:13Z → health 200 at 11:59:50Z = **4 min 37 s**.

## What was verified, and how

Verification is a real generation, never a `/health` 200 alone.

| Probe | Result |
|---|---|
| Generation, `temperature=0` | `42`, `finish_reason=stop`, 2.99 s, 166 completion tokens (thinking on) |
| Tool call | `get_weather(city="Paris")`, `finish_reason=tool_calls`, 0.84 s |
| **Continuation after the tool result** | `The current weather in Paris is **11°C** with **overcast** conditions…`, `stop`, 1.31 s |
| 101 711-token prompt | accepted and processed, 32.24 s first pass |
| Same prefix resent | **0.71 s** — prefix caching works at 100K |

The continuation probe is the one that failed on 2026-12-01 and produced a false
verdict. The old test asserted before printing the response, so the final body was
never seen. It was an instrument defect, not a model defect: the same round-trip
passes end to end with the full body captured first.

## Long context: served, but retrieval is not reliable

Declared 131 072, and the engine does serve it. **Quality is a separate question**,
and the measured answer is "erratic":

| Context | Phrasing | Result |
|---|---|---|
| 7 391 tok | quote the special line | code right, line number wrong (said 240, was 120) |
| 14 752 tok | same | `finish_reason=length`, **recitation loop** over the corpus |
| 29 952 tok | same | `finish_reason=length`, recitation loop |
| 62 865 tok | same | **exact**, 11.7 s |
| 101 715 tok | code only | **exact** (needle at line 200) |
| 101 713 tok | code only | **exact** (needle at line 2800) |
| 101 714 tok | quote verbatim | wrong — returned the **last** line |
| 101 717 tok | number only | wrong — returned `3000` |
| 101 711 tok | code only | code found, one word misread (`QUIET` → `QUICK`) |

**Thinking is unusable at long context**: at 101 711 tokens, `max_tokens=2048`
produced 2 048 tokens of reasoning and **no content** (`finish_reason=length`). With
`chat_template_kwargs: {"enable_thinking": false}` the same prompt answers in 0.71 s.

**Caveat, stated because it bounds the claim**: the haystack is synthetic and
repetitive by construction (3 000 near-identical lines), which is a known trigger for
degeneration loops. Real documents differ. Treat this as a caution and a test item,
not a verdict — po-2025's corpus (long-context items at 4K/12K/24K) is the right
arbiter.

## Practical guidance for consumers

- Use **thinking off** for long prompts and for anything latency-sensitive.
- Do not promise reliable needle retrieval beyond ~60K, whatever the engine accepts.
- Trust tool calling: it was clean on both attempts, including the continuation.

## Rollback to Inkling

Inkling is **stopped, not removed** (`Exited (137)`, policy `unless-stopped` — a
manual stop survives a daemon restart). Its full configuration is unchanged.

```powershell
docker stop po2026-mellum-awq
docker start po2026-inkling-q2-eval      # 127.0.0.1:5026, served id po2026-inkling-q2
```

## Not done yet (and what blocks it)

- **Authentication.** No API key: the port is bound to `127.0.0.1`, so nothing off
  this host can reach it. Publishing it for the Claudish hub needs a key and an
  announced window; the launcher's header says so.
- **Fleet routing.** po-2025:claudish owns the hub config; it needs the model id,
  endpoint and key form from us, and we need its routing decision.
- **Real adoption.** Until the hub routes it, only this seat can call it. No external
  request has been served yet.

## Evidence

- `d:\Dev\vllm\.tmp\mellum-bench-nothink-20261203.json` — po-2025 portable corpus run
- scratchpad of the 2026-12-03 session: `mellum_roundtrip_*.json`, `mellum_verify_*.json`
