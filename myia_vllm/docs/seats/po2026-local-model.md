# po-2026 — local model service (Mellum 2.1 12B A2.5B Thinking AWQ)

**Serving since 2026-12-03 11:59:50Z**; **published to the LAN the same day ~18:08Z**:
`http://192.168.0.51:5027/v1`, all interfaces, **bearer auth required** (measured 401
without a key, 200 with, on loopback and on the seat's own LAN address).
Replaces Inkling-2-Mini Q2_K_XL, which could not hold a conversation (served with
`-c 8192`) and is preserved stopped as the rollback.

| | |
|---|---|
| Container | `po2026-mellum-awq` (policy `unless-stopped`) |
| Image | `vllm/vllm-openai:v0.23.0` |
| Model | `cyankiwi/Mellum2.1-12B-A2.5B-Thinking-AWQ-INT4` |
| Snapshot | `27089ca421c27c0b6289c1317c10ec974a8254d7` (bind-mounted read-only) |
| Served ids | `po2026-mellum-awq`, `mellum-12b` |
| Endpoint | `http://192.168.0.51:5027/v1` (bearer; `127.0.0.1:5027` identical) |
| API key | `C:\Production\vllm-po2026\mellum.env` — never committed, fingerprint `5cfe0252a9c1`, DM distribution only |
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
request: 2.11x`. Boot 11:55:13Z → health 200 at 11:59:50Z = **4 min 37 s**; the second
recreate (published, 17:59:52Z) was healthy a little over 8 min later, so a cold boot
can take twice that — the launcher's readiness default is 600 s. KV is unchanged.
The Docker healthcheck (`curl /health` every 30 s) became active at the published
recreate: it proves API-server liveness only; the vigilance cycle's real generation
stays authoritative.

## What was verified, and how

Verification is a real generation, never a `/health` 200 alone.

| Probe | Result |
|---|---|
| Bearer auth on the published port | **401** without key, **200** with key, loopback and `192.168.0.51` (2026-12-03) |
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

## Quality bench: thinking is what makes it correct

po-2025's portable corpus (`quality_bench_po2025.py`): 120 mechanical-oracle items,
8 categories × 15. Same corpus (`ed3016c3775f…`) and same seed (`20261104`) for both
arms, one pass each, `temperature=0`.

| | Thinking **off** | Thinking **on** |
|---|---|---|
| Score | **82/120** | **120/120** |
| arith | 0/15 | 15/15 |
| count | 4/15 | 15/15 |
| sort | 7/15 | 15/15 |
| constraint | 12/15 | 15/15 |
| transform | 14/15 | 15/15 |
| extract, json, grounded | 15/15 each | 15/15 each |
| `finish_reason` | 120 `stop` | 120 `stop` |
| Median latency | **0.17 s** | 0.91 s (p95 6.80 s) |
| Median completion tokens | 10 | 119 (max 3 907) |
| Total wall time | 32.5 s | 228.7 s |

**38 items won with thinking, 0 lost.** The off-arm failures are instruction
failures, verified item by item: the prompt says « Réponds uniquement par le
nombre » and the model writes `91 * 5 = 455 / 455 + 21 = 476`; `first_int()` reads
**91**. It is not an oracle defect. With thinking the same item answers `476`; the
sort that returned `60,63,66,36,26` returns `26,36,60,63,66`.

**This is one pass per arm.** It is a profile, not a verdict: po-2025 measured a
15/15 → 10/15 swing between two seeds on a tool suite, so re-run before relying on
the perfect score. The size of the gap (+38, no losses) is what carries the
conclusion, not the 120.

Instrument version, so the numbers can be trusted later: this run used the copy of
`quality_bench_po2025.py` present at `70937725f5`, driven by this seat's
`portable_quality_bench.py` runner. The upstream copy has since gained a thinking
switch, a token budget and `--strip-thinking` (+48/−8 lines); **none of those lines
touch task generation or `score()`**, so the scores stay comparable. The two JSON
reports record the corpus hash `ed3016c3775f…` and the seed — a re-run must match both.

For reference only: this seat's earlier Qwen2.5-7B baseline scored 81/120 on the same
corpus. Mellum without thinking sits at that level; with thinking it is far above.

## Practical guidance for consumers

- **Thinking on by default.** It is the difference between 82/120 and 120/120, and
  it costs ~5× median latency (0.17 s → 0.91 s), which is small in absolute terms.
- **Thinking off only where measured to be required**: prompts of ~100K tokens, where
  thinking consumed all of `max_tokens=2048` and returned no content.
- Budget at least 4 096 completion tokens with thinking: one item used 3 907.
- Do not promise reliable needle retrieval beyond ~60K, whatever the engine accepts.
- Trust tool calling: clean on both attempts, including the continuation.

## Rollback to Inkling

Inkling is **stopped, not removed** (`Exited (137)`, policy `unless-stopped` — a
manual stop survives a daemon restart). Its full configuration is unchanged.

```powershell
docker stop po2026-mellum-awq
docker start po2026-inkling-q2-eval      # 127.0.0.1:5026, served id po2026-inkling-q2
```

Back to loopback-only (still Mellum): re-run the launcher without
`-BindAddress 0.0.0.0` — it refuses a published binding without a key, and accepts
one only with `-EnvFile` carrying `VLLM_API_KEY`.

## Published, but not yet used by the fleet

- **Authentication is done** (window announced on `global` before the recreate). Known
  structural fact, same as the embeddings container: the key sits in the container's
  env, so `docker inspect` prints it; rotation policy stays "on public leak only"
  (user decision 2026-09-06).
- **Third-party reachability is not yet confirmed**: this seat's own probes pass on
  `192.168.0.51:5027`, but no other seat has probed the port yet (Windows firewall /
  Docker port proxy). A one-line 401/200 check from po-2025 or po-2028 closes it.
- **Fleet routing.** The hub config belongs to po-2025:claudish; the ready-to-paste
  entry and the key are with them. The sk-agent fleet template lives in
  jsboige/jsboige-mcp-servers (`sk_agent_config.template.json`; po-2028's
  jsboige-mcp-servers#2067 is the pattern for a direct model entry).
- **Real adoption.** No request from another seat has been served yet.

## Evidence

- `d:\Dev\vllm\.tmp\mellum-bench-nothink-20261203.json` — po-2025 portable corpus run
- scratchpad of the 2026-12-03 session: `mellum_roundtrip_*.json`, `mellum_verify_*.json`
