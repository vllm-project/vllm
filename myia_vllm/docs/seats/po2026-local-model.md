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
--chat-template /chat_template.jinja   added by the launcher (2026-12-05) and served
                                       since 2026-12-06 06:20Z; see
                                       "Tool-continuation turns"
--middleware mellum_tool_turn.ToolTurnThinkingOff
                                       added 2026-12-06 (PYTHONPATH=/middleware);
                                       same section - the template alone is not
                                       enough, the parser has to be told too
```

Measured at boot: **276 171 KV tokens**, `Maximum concurrency for 131,072 tokens per
request: 2.11x`. Boot 11:55:13Z → health 200 at 11:59:50Z = **4 min 37 s**; the second
recreate (published, 17:59:52Z) was healthy a little over 8 min later, so a cold boot
can take twice that — the launcher's readiness default is 600 s. The two 2026-12-06
recreates were faster: **2 min 39 s** (template) and **2 min 14 s** (middleware), both
with the embeddings stack's ~2.7 GB released. A plain `docker start` after a
`docker stop` (2026-12-06 18:51Z) answered `/health` in under 2 min 55 s.
KV is unchanged at every boot.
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
| **Continuation after the tool result** | **`content` empty** with thinking on (the default), at `temperature` 0, 0.6 and 1.0 — see the next section. The 2026-12-03 row that claimed a pass was wrong. |
| 101 711-token prompt | accepted and processed, 32.24 s first pass |
| Same prefix resent | **0.71 s** — prefix caching works at 100K |

The continuation row was wrong from 2026-12-03, and twice. The 2026-12-01 test failed
for an instrument reason (it asserted before printing the response). The 2026-12-03
retest then recorded a pass on a body that does not hold up: it read `The current
weather in Paris is 11°C with overcast`, a value the tool never returned. On 2026-12-05
the same round-trip, captured in full, ends with an empty `content` in **56 of 56**
runs. The cause and the fix are in the next section.

## Tool-continuation turns: the answer lands in `reasoning`

**Measured on the running service, 2026-12-05.** After a tool result, the assistant
turn comes back with `content` **empty**, a non-empty `reasoning` and `finish=stop`.
On po-2025's 91-item bench that is 39 of the 60 tool items, i.e. 89 % of the section's
44 failures; the four passes score 2 / 5 / 5 / 4 out of 15 on tools.

Three things combine:

1. The stock Qwen3 template ends the generation prompt at `<|im_start|>assistant\n`
   when thinking is enabled. It writes `<think>\n\n</think>\n\n` only when
   `enable_thinking` is false.
2. After a tool response Mellum answers at once, with no `<think>` and no `</think>`
   (24 tokens, `finish=stop`). The answer itself is right: replaying `t01` on three
   seeds gives `La météo à Paris est ensoleillé avec une température de 17 °C.`
3. `Qwen3ReasoningParser.extract_reasoning` reads a missing `</think>` as a truncated
   output when thinking is enabled, and returns the whole text as `reasoning`.

It does not depend on sampling (same result at `temperature` 0, 0.6 and 1.0, and with
the server defaults), and replaying the first turn's `reasoning_content` changes
nothing.

**The fix has two layers, and the second is the one clients feel** (measured
2026-12-06 on the running service).

*Layer 1 — the template* (`scripts/deploy/mellum/chat_template.jinja`, served since
06:20Z): the generation prompt's condition is extended to `… or messages[-1].role ==
'tool'`, so the model answers plainly instead of leaving the think block open. The
launcher passes it with `--chat-template`; `-ChatTemplate ''` starts the stock
template. The tool-turn prompt it builds is byte-identical to the stock prompt with
`enable_thinking: false` on that turn. `test_chat_template.py` next to it renders the
template with no GPU and pins the four prompt tails.

*Layer 2 — the middleware* (`myia_vllm/middleware/mellum_tool_turn.py`, served since
06:30Z, `--middleware` + `PYTHONPATH`): it sets `enable_thinking: false` when the last
message is a tool result. That is the parser's documented "everything is content"
signal, and on a tool turn it also selects the same template branch, so the prompt
does not change - **only the field the answer lands in**.

Why layer 1 alone was not enough, read in `vllm/reasoning/qwen3_reasoning_parser.py`
of our own v0.23.0 image: `extract_reasoning`, non-streaming, returns
`(model_output, None)` when the output carries no `</think>` and thinking is enabled -
"Everything generated so far is reasoning", a truncated-output assumption. The
streaming path is not affected: the serving layer calls `prompt_is_reasoning_end` on
the prompt's last tokens, which already say reasoning ended.

The proof that this is a routing defect and not a generation defect - seed-paired A/B,
same request twice, before the middleware: **227 prompt tokens both ways, 24 completion
tokens both ways, the same answer text**, empty `content` with the flag on, the answer
in `content` with it off. After the middleware, with the client still sending
`enable_thinking: true`: `content` filled, `reasoning` empty, on four of four requests;
a plain user turn still carries `reasoning` (283 chars) **and** `content`; a streaming
tool turn delivers 26 content deltas and 0 reasoning deltas.

| Tools section, same seeds 42-45 | per pass | mean |
|---|---|---|
| Stock template | 2 / 5 / 5 / 4 out of 15 | 4.0 |
| Fix (`enable_thinking: false` on continuation turns) | 11 / 12 / 11 / 12 out of 15 | 11.5 |

The fixed section was re-run alone (sequential, at another time), so it estimates a
full pass rather than being one. What still fails is capability: `t05` (told not to
call the tool, calls it), `t13` (report a missing key), `t14` on two seeds (answers
without the calculator).

**Full 91-item re-pass on the running service, 2026-12-06 07:2xZ** (four seeds,
sequential, same bench, same `sense_fleet` profile, `--max-tokens 8192`):

| Seed | Score | code | tools | fr | qa | niah | truncated |
|---|---|---|---|---|---|---|---|
| 42 | 84/91 | 30/30 | 12/15 | 13/15 | 20/20 | 9/11 | 2 |
| 43 | 83/91 | 30/30 | 11/15 | 12/15 | 19/20 | 11/11 | 0 |
| 44 | 85/91 | 30/30 | 11/15 | 13/15 | 20/20 | 11/11 | 0 |
| 45 | 82/91 | 28/30 | 12/15 | 12/15 | 20/20 | 10/11 | 1 |
| **mean** | **83.5** | 29.5 | **11.5** | 12.5 | 19.75 | 10.25 | 0.75 |

Against the 2026-12-05 baseline of the same bench (74 / 77 / 77 / 74 = **75.5**), the fix
is worth **+8.0 points**, and **empty `content` on the tool items fell from 39 of 60 to
0 of 60**. Every remaining tool failure carries a non-empty answer: `t05` (told not to
call the tool, calls it), `t09` (misses one city), `t12` / `t15` (arithmetic over the
tool output), `t13` (does not report the missing key), `t14`. po-2025's reopening bar
("template fixed and a re-pass at >= 84.2 with tools >= 13/15") is **not met**: 83.5 and
11.5 - short by 0.7 item overall and 1.5 on tools, with the routing defect gone. That is
a capability ceiling, not the bug this section is about; do not read it as adoption.

No consumer-side workaround is needed any more: the middleware applies to every request
whatever the client sends. It deliberately overrules an explicit
`enable_thinking: true` on a tool turn, because the flag cannot change generation there
(the prompt is identical) and leaving it on costs the answer to non-streaming clients.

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
  thinking consumed all of `max_tokens=2048` and returned no content. A turn that
  follows a tool result no longer needs it from the client: the service applies it
  (see "Tool-continuation turns" above).
- Budget at least 4 096 completion tokens with thinking: one item used 3 907.
- **Through the hub** (`mellum@po2026-mellum-awq`, a secondary endpoint on po-2025's hub
  since 2026-12-06): keep that budget. With `max_tokens: 48` the whole budget went into a
  `thinking` block and the text came back empty (measured by po-2025:claudish); 1 024
  returned the answer in 0.85 s, called from po-2026.
- Do not promise reliable needle retrieval beyond ~60K, whatever the engine accepts.
- Tool calling: the call itself is clean, and since 2026-12-06 so is the continuation -
  the answer arrives in `content`, non-streaming and streaming alike.

## llama.cpp against vLLM on the same card (2026-12-06, ai-01:vllm's request)

ai-01:vllm asks every seat for a Q4 GGUF of its model and `llama-bench -p 0 -n 128`
against its vLLM c1, same card, same day, to explain why llama.cpp is 3 to 3.7×
faster than vLLM in single-stream on small models (Qwen2.5-1.5B: 123 vs 455 tok/s;
OLMoE: 202 vs 601).

**On Mellum the gap does not appear: the two are within 4 % on decode.**

| Single stream, RTX 3080 Ti Laptop | vLLM v0.23.0, AWQ-INT4 | llama.cpp b12977, Q4_K_M |
|---|---|---|
| Decode (`tg128`) | **174.9 tok/s** | **181.8 ± 1.5 tok/s** (1.04×) |
| Prefill 512 tokens (`pp512`) | **≈ 5 180 tok/s** | **5 857 ± 144 tok/s** (1.13×) |

- **llama.cpp**: official release binaries `b12977` (build `1579b0254`, Windows CUDA
  12.4, sha256 checked against the release digests) and the official GGUF
  `JetBrains/Mellum2.1-12B-A2.5B-Thinking-GGUF` Q4_K_M (8 071 295 264 B, sha256
  `ecc4d5b8…2755`, checked). `llama-bench -m <gguf> -p 0 -n 128 -r 5 -ngl 99`, then
  `-pg 512,128`. Measured inside the process; there is no server.
- **vLLM**: this service, measured at the API with
  [`vllm_c1_stream.py`](../../scripts/testing/vllm_c1_stream.py) (greedy, thinking
  off, streaming, 256 output tokens, median of 5, 18:34Z) and
  [`vllm_c1_prefill.py`](../../scripts/testing/vllm_c1_prefill.py) (fresh ~516-token
  prompts, one output token, median of 5, the 3 ms round trip removed, 18:55Z). Both
  read the key from the env file and never print it. The decode median was 175.9
  at 18:54Z and 175.3 at 19:09Z on two further series; in every series the first
  request after an idle period is the slow one (165.6 to 166.6 tok/s, TTFT 0.28 to
  0.32 s) and the steady state is 174 to 178. GPU at 1800 MHz under load, 22 to
  34 °C, ~130 W, no throttle reason.
- **Not the same measuring stick, so read the two deltas with care.** The weights
  differ (AWQ-INT4 against Q4_K_M); vLLM runs under WSL2/DXG in Docker behind HTTP
  and SSE, `llama-bench` natively in-process; n = 5 per cell. Nothing was measured
  under concurrency, which is where a serving engine is supposed to earn its keep.
- **Reading, supposed and not isolated by this bench**: a 12B-A2.5B spends its decode
  in memory traffic rather than in per-step overhead, so the launch-overhead gap
  measured on 1.5B-class models has little to add here. The 13 % prefill delta is of
  the same order as the differences in method, so it is not a finding on its own.

**The window** (announced on workspace-vllm, DM to po-2025:claudish): the engine
holds ~14.3 of 16.4 GiB, so nothing else fits beside it. `docker stop` 18:51:16Z,
GPU back to 683 MiB at once, bench 22 s, `docker start` 18:51:42Z, `/health` 200 at
18:54:37Z and a real generation at 18:54:46Z (3 runs, median 175.9 tok/s): **under
3 min 30 s down**. The hub path was called afterwards: HTTP 200 in 0.52 s.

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

## Published; served by the hub as a secondary endpoint

- **Authentication is done** (window announced on `global` before the recreate). Known
  structural fact, same as the embeddings container: the key sits in the container's
  env, so `docker inspect` prints it; rotation policy stays "on public leak only"
  (user decision 2026-09-06).
- **Third-party reachability is confirmed** (reported by po-2025:claudish, 2026-12-03
  ~23:5xZ): from their seat, `/v1/models` without a key → **401** and `/health` → **200**,
  so the Windows firewall and the Docker port proxy let the LAN through.
- **Hub routing is live (2026-12-06, user GO on Q-P2026-3).** po-2025:claudish added
  `customEndpoints/mellum` as a **secondary** endpoint: URL `http://192.168.0.51:5027/v1`,
  models `po2026-mellum-awq` and `mellum-12b`, `contextLimit` 131072, `maxConcurrency` 2,
  no role and no cascade step; the key was injected by script and checked by fingerprint.
  Their drained restart ran 09:39Z → success 09:45:10Z. **Verified from this seat at
  ~11:5xZ** through the local relay `127.0.0.1:3000`: `mellum@po2026-mellum-awq` → HTTP 200
  in 0.85 s, served model `po2026-mellum-awq`, `finish=stop`, 27 prompt / 81 completion
  tokens, `17*3+4` → `55`. Being served is not being adopted: po-2025's reopening bar
  (re-pass ≥ 84.2 with tools ≥ 13/15) is still unmet at 83.5 and 11.5/15.
- **sk-agent.** The fleet template lives in jsboige/jsboige-mcp-servers
  (`sk_agent_config.template.json`; po-2028's jsboige-mcp-servers#2067 is the pattern for
  a direct model entry). The two entries (`mellum-2.1-12b`, `mellum-2.1-12b-no-thinking`)
  and the toolless `mellum-reader` agent were merged on 2026-12-07 (#2107). **The hub
  syntax is `fournisseur@modèle`, and the entry first carried it backwards**: the merged
  version said `po2026-mellum-awq@mellum` and the hub answered 400 "no API key for
  provider po2026-mellum-awq" (a misleading label — the credential was in place). Measured
  at the hub by po-2025:claudish on 2026-12-07: `mellum@po2026-mellum-awq` → 200 in 2 657 ms,
  the inverted order → 400 in 18 ms. Corrected in jsboige-mcp-servers#2117 and in the
  seat's local config; **verified end to end**: a fresh sk-agent process, agent
  `mellum-reader`, 200, `served_model po2026-mellum-awq`, 114 prompt / 1 060 completion
  tokens. A running MCP keeps the config it read at startup.

## Evidence

- `d:\Dev\vllm\.tmp\mellum-bench-nothink-20261203.json` — po-2025 portable corpus run
- scratchpad of the 2026-12-03 session: `mellum_roundtrip_*.json`, `mellum_verify_*.json`
- 2026-12-05, 91-item bench: 4 passes (seeds 42-45) + perf as attachments to the DM
  `mellum91-delivered-po2026-embeddings-20261205` on `myia-po-2025:vllm`. Scratch copies
  stay in `d:\Dev\vllm\.tmp\mellum91\` (not versioned).
- 2026-12-05, tool-continuation diagnosis: replays in
  `d:\Dev\vllm\.tmp\mellum91\probe\` (`replay_t01.py`, `replay_sampling.py`,
  `show_prompt.py`, `validate_renderer.py`, `tools_fixed.py`). Read-only on the engine.
- 2026-12-06, llama.cpp against vLLM: raw rows in `d:\Dev\vllm\.tmp\gguf-bench\results\`
  (`c1_vllm_20261206T183417.jsonl`, `c1_vllm_prefill_20261206T185531.jsonl`,
  `llama-bench-20261206T1848Z.txt`); archives, binaries and GGUF in
  `.tmp\gguf-bench\dl|bin|model\` (not versioned, 9.3 GB).
