# Two local models in a harness — what collaboration gains, measured on the frozen bench

Seat `myia-po-2026:Embeddings`, 2026-12-07. User mandate of 06/12 (21:21–21:24Z), the line
that fixes the method: « le degré d'indépendance devrait se mesurer à ce que la
collabroation fait gagner ». Protocol published on jsboige/vllm#663 (comments
`7465270119`, `7466907215`): five montages on the same frozen corpus, gain of a montage
over its best member alone.

Qualifiers used below: **VÉRIFIÉ** = measured here or read in the code; **RAPPORTÉ** =
someone else's figure, not re-measured here; **SUPPOSÉ** = inference.

## Verdict

- **The two models fail on different items.** On the 91-item bench, MiniCPM5 (vLLM) alone
  scores 86 and Mellum alone 82–85; taken together they get 88–90 items right at least
  once. That is the **ceiling of any selector**, not a measured gain: it comes from
  verdicts already on disk, with no verifier in the loop.
- **The complementarity is regular.** Mellum passes `c19` and `c27` on 4 passes out of 4
  where MiniCPM5 fails; MiniCPM5 passes the tool items Mellum loses (`t09`, `t12` on 4 of
  4). Routing by task type (code to Mellum, tools and long-context lookup to MiniCPM5)
  would score 88 with no verifier at all. That figure is an **oracle**: it routes by the
  section the bench assigns to each item, a label a real task does not carry.
- **One blind spot is shared.** `t05` (the answer is in the question, the model must not
  call the tool) is failed by both models on all ten passes. No ensemble of the two
  reaches it.
- **A byte-identical answer is safe but rare.** When two passes give the same final text,
  it is right 172 times out 172 — but that happens on only 33–36 items of 91, so an
  exact-agreement gate settles about 40 % of the bench and escalates the rest.
- **With Swift choosing between the two answers, the pair scores 88 to 89** against 86 and
  84 for its members alone, 1 to 2 under the ceiling of 90, for 83 verifier calls. The
  verifier never broke a passing item. Of the 9 items where one producer alone is right, it
  takes that one 7 times, 8 with the candidates in the other order: it follows the answer,
  not the position, and one miss (`c27`) is stable. On this bench a fixed routing by
  section scores the same 88 with no verifier call, and on the 83 verified items both
  score 80 with different misses (routing: `f08`, `f09`, `t05`; montage: `c27`, `f08`,
  `t05`). The two are not interchangeable: the routing reads the section, which the bench
  provides and a real task does not; the montage reads the answers. On this bench the
  verifier buys **deployability, not accuracy**; whether it buys accuracy on a task that
  carries no section label is the open question, and it is what montage (e) measures.
  Detail and cost in "Results — verifier montage".

## Inputs

Eight passes of the frozen bench (`mech_bench_v3b_20261203.py`, sha256 `5f165ea4f5f0…`),
profile `sense_fleet` (T=1.0, top_p 0.95, top_k 20, thinking on), all on the same card
(RTX 3080 Ti Laptop). **VÉRIFIÉ**:

| pass | runtime | seed | score | code | tools | fr | qa | niah | truncated |
|---|---|:--:|:--:|:--:|:--:|:--:|:--:|:--:|---|
| MiniCPM5 | vLLM nightly | 42 | 86 | 28/30 | 14/15 | 13/15 | 20/20 | 11/11 | — |
| MiniCPM5 | vLLM nightly | 43 | 86 | 28/30 | 14/15 | 13/15 | 20/20 | 11/11 | c26 |
| MiniCPM5 | llama.cpp | 42 | 86 | 29/30 | 14/15 | 12/15 | 20/20 | 11/11 | f08 |
| MiniCPM5 | llama.cpp | 43 | 85 | 29/30 | 13/15 | 12/15 | 20/20 | 11/11 | f07, f08 |
| Mellum | vLLM v0.23.0 | 42 | 84 | 30/30 | 12/15 | 13/15 | 20/20 | 9/11 | f11, n10 |
| Mellum | vLLM v0.23.0 | 43 | 83 | 30/30 | 11/15 | 12/15 | 19/20 | 11/11 | — |
| Mellum | vLLM v0.23.0 | 44 | 85 | 30/30 | 11/15 | 13/15 | 20/20 | 11/11 | — |
| Mellum | vLLM v0.23.0 | 45 | 82 | 28/30 | 12/15 | 12/15 | 20/20 | 10/11 | n10 |

Budget difference, declared: the two MiniCPM5 vLLM passes ran at the bench default
(`max_tokens` 16 384), the six others at 8 192. No item passes only thanks to that surplus
(checked item by item in `minicpm5_eval_po2026/NOTES.md`). The Mellum passes are the four
of 06/12 on the corrected service (tool-turn middleware PR #713).

## Method

`myia_vllm/scripts/testing/bench_headroom.py` reads the passes and compares them item by
item. Three readings, none of which calls a model:

- `--mode pair`: oracle union (an item counts when at least one of two passes gets it) and
  intersection. The union is what a perfect selector would score.
- `--mode self`: the passes as samples of one model; an item survives a vote of "at least
  k passes".
- `--mode gate`: byte-identical final answers are accepted without a verifier, the rest
  escalate.

`myia_vllm/scripts/testing/harness_select_run.py` runs the montage for real:
`plan` pairs two passes, assigns the two candidates to A and B at random per item (the
verifier never learns which model is which, nor in which position), and stores the task
exactly as the producers saw it; `run` sends one call per item to the verifier through the
seat's hub route, reads the engine's capacity gate before every call and waits while it is
red; `report` scores the outcome with the bench's own oracle. A `CHOICE: A/B` takes the
picked candidate's verdict; a `CHOICE: NEITHER` scores the verifier's own answer.

## Results — ceilings, no model call

**VÉRIFIÉ**, MiniCPM5 vLLM seed 42 against each Mellum pass:

| Mellum pass | union | intersection | only MiniCPM5 | only Mellum | both fail |
|:--:|:--:|:--:|:--:|:--:|:--:|
| 42 | 90 | 80 | 6 | 4 | 1 |
| 43 | 89 | 80 | 6 | 3 | 2 |
| 44 | 89 | 82 | 4 | 3 | 2 |
| 45 | 88 | 80 | 6 | 2 | 3 |

Items only Mellum gets right, with its success rate over its four passes: `c19` 4/4,
`c27` 4/4, `f09` 3/4, `f08` 1/4. Items only MiniCPM5 gets right: `t09` 4/4 (Mellum),
`t12` 4/4, `t13` 3/4, `t15` 3/4, `f15` 3/4, `n10` 2/4, and once each `c05`, `c08`, `f01`,
`n02`, `q07`, `t14`. Same picture with the llama.cpp pass (union 90 and 89 against Mellum
42 and 43).

**Self-consistency** — MiniCPM5 over four passes (two runtimes, so this mixes vLLM and
llama.cpp): 89 items pass at least once, 88 at least twice, 85 at least three times, 81
every time; never passed: `f08`, `t05`. On the two vLLM passes alone: union 88,
intersection 84. Mellum over its four passes: 89 / 87 / 83 / 75; never passed: `f15`, `t05`.
Mellum is the noisier of the two: 14 items flip between passes against 8 for MiniCPM5.

**Agreement gate**:

| pair | identical answers | accepted wrongly | escalate | of which one pass is right |
|---|:--:|:--:|:--:|:--:|
| MiniCPM5 s42 + s43 | 36/91 | 0 | 55 | 52 |
| MiniCPM5 s42 + Mellum 42 | 34/91 | 0 | 57 | 56 |
| MiniCPM5 s42 + Mellum 43 | 33/91 | 0 | 58 | 56 |
| MiniCPM5 s42 + Mellum 44 | 36/91 | 0 | 55 | 53 |
| MiniCPM5 s42 + Mellum 45 | 33/91 | 0 | 58 | 55 |

## Results — verifier montage

Pair MiniCPM5 vLLM seed 42 + Mellum seed 42. Verifier: Swift-1.5-27B on ai-01, reached
through the hub (`qwen3.6-35b-a3b`, the legacy served name), greedy, thinking as served by
default, `max_tokens` 4096. Eight items (`n04`–`n11`) have 12K–24K-token prompts and stay
over the coordinator's 8K-token limit for verifier calls: they are not verified and are
served by MiniCPM5 alone (all eight pass). **VÉRIFIÉ**, one run, evening of 2026-12-06 on
an engine shared with real traffic.

| | score | verifier calls |
|---|:--:|:--:|
| MiniCPM5 alone | 86 | 0 |
| Mellum alone | 84 | 0 |
| **both, Swift selects** | **88** | 83 |
| ceiling (at least one of the two is right) | 90 | — |

By section: code 29/30, tools 14/15, fr 14/15, qa 20/20, niah 11/11.

| stratum | items | pass | what the verifier did |
|---|:--:|:--:|---|
| both pass | 73 | 73 | picks A 57 times, B 16 |
| only MiniCPM5 passes | 5 | 5 | takes MiniCPM5's answer each time (`f11`, `f15`, `n02`, `t09`, `t12`) |
| only Mellum passes | 4 | 2 | takes Mellum on `c19`, `f09`; takes MiniCPM5's wrong answer on `c27`, `f08` |
| neither passes | 1 | 0 | takes a candidate on `t05` |

- **Gain: +2 over the best producer, +4 over Mellum, 2 short of the ceiling.** The verifier
  never turned a passing item into a failure, and never answered `NEITHER` (0/83) although
  the branch was offered.
- **Where both producers are right, it defaults to the first candidate** (57 of 73). The
  positions being drawn at random per item, no model gains from it: 41 Mellum, 32 MiniCPM5.
- **Where exactly one producer is right (9 items), it takes that one 7 times.** On the two
  misses the right answer was in A once (`c27`) and in B once (`f08`).
- **A fixed routing by section does as well on this bench**: code to Mellum (30/30), the
  rest to MiniCPM5 (14/15, 13/15, 20/20, 11/11) scores 88 with no verifier call. On the
  83 verified items it is 80 of 83 (`f08`, `f09`, `t05` wrong), the same count as the
  montage (80 of 83: `c27`, `f08`, `t05`); the 88 of 91 on both sides includes the 8 niah
  items over the token ceiling, which the verifier never saw and MiniCPM5 passes. It is an
  oracle baseline — it reads the bench's own section label — so it bounds what a
  deployable router could reach; it is not a competing design.
- **Cost**: 48,172 prompt and 42,493 completion tokens; 402 completion tokens per call at
  the median (113 to 1,481), the largest prompt 4,503 tokens. Every call reasoned (158,739
  characters of reasoning in all). Latency: median 19.2 s, p90 94.5 s, max 317.7 s; 49.9 min
  of call time. The gate read green before 75 calls (median 16.4 s) and yellow before 8
  (median 97.5 s), and 14 readings came back red: each cost a 120 s wait.
- Per item: `run-c-s42mw42.items.tsv` (choice, verdict, tokens, seconds, gate; no model
  text). Plan sha256 `870b486b2c39…`, run sha256 `c1adddfbb937…`.

**Order swap on the 10 contested items** (`plan --only a_only,b_only,both_fail --swap`: same
draw, the two candidates in the other order; 10 more calls, **VÉRIFIÉ**, 2026-12-07 01:1xZ):

| item | section | right producer | first order | swapped order |
|---|---|:--:|:--:|:--:|
| `c19` | code | Mellum | Mellum | Mellum |
| `c27` | code | Mellum | MiniCPM5 | MiniCPM5 |
| `f08` | fr | Mellum | MiniCPM5 (in A) | Mellum (in A) |
| `f09` | fr | Mellum | Mellum | Mellum |
| `f11` | fr | MiniCPM5 | MiniCPM5 | MiniCPM5 |
| `f15` | fr | MiniCPM5 | MiniCPM5 | MiniCPM5 |
| `n02` | niah | MiniCPM5 | MiniCPM5 | MiniCPM5 |
| `t05` | tools | neither | B | B |
| `t09` | tools | MiniCPM5 | MiniCPM5 | MiniCPM5 |
| `t12` | tools | MiniCPM5 | MiniCPM5 | MiniCPM5 |

- **The verifier follows the candidate, not the position**: same producer picked on 8 of the
  10, same position on 2 (`f08`, `t05`). Among the 9 items where exactly one producer is
  right, it takes that one both times on 7, the wrong one both times on 1 (`c27`), and once
  each on 1 (`f08`, where it takes A in both orders).
- So the montage scores 88 or 89 of 91 with the same producers, the difference being one
  item decided by the order. Report it as 88–89; the first miss (`c27`) is stable and is the
  verifier's, the second is a coin toss.
- Cost: 9,258 prompt and 4,891 completion tokens, median 54.3 s per call (11.4 to 103.6 s):
  the engine was loaded, the gate came back red 4 times (120 s each). Per item:
  `run-c-swap.items.tsv`. Plan sha256 `803b8a08384d…`, run sha256 `073e4f875b17…`.

## What is not measured

- **Swift alone on the same items.** Without that reference, the montage is only compared
  with its producers; whether the verifier is worth its calls against "ask Swift directly"
  is open. The coordinator granted one pass on 2026-12-07 (83 calls, greedy, one call in
  flight, gate before each): not run at the time of writing.
- Montages (d) (MiniCPM5 twice) and (e) (with Voltron, po-2028): not run. Voltron's service
  refuses judgments by contract (`extract`, `classify`, `numbers`, `diff` only), so it
  cannot replace the verifier: its place as first reader is upstream, as a router.
- The other three Mellum passes in the verifier montage. The contested items were verified
  twice (both orders), the 73 where both producers pass only once.
- A semantic agreement gate. Byte identity was measured and settles little; "same answer,
  different wording" was not.
- Cost of the producers. The gain is counted in items, not in tokens or seconds: a montage
  that wins 2 items for 91 producer calls and 83 verifier calls may lose on cost.
- Outside the bench. The bench names the section of each item; a real task does not. The
  fixed routing by section is only deployable if something recovers that label from the
  task itself, which is not measured. Montage (e) — Voltron classifying each item into one
  of the five sections, the harness routing by that class — is that measurement; it is
  compared against the oracle routing (80 of 83) and the montage (80 of 83) on the same
  items.

## Reproduction

```bash
python -I myia_vllm/scripts/testing/bench_headroom.py --mode pair  "A=<pass.jsonl>" "B=<pass.jsonl>"
python -I myia_vllm/scripts/testing/bench_headroom.py --mode self  "A=<pass.jsonl>" "B=<pass.jsonl>"
python -I myia_vllm/scripts/testing/bench_headroom.py --mode gate  "A=<pass.jsonl>" "B=<pass.jsonl>"
python -I myia_vllm/scripts/testing/harness_select_run.py plan --bench <bench.py> --a "A=<pass.jsonl>" --b "B=<pass.jsonl>" --out PLAN.json
python -I myia_vllm/scripts/testing/harness_select_run.py run --plan PLAN.json --out RUN.jsonl --model qwen3.6-35b-a3b --key-config <sk_agent_config.json>
python -I myia_vllm/scripts/testing/harness_select_run.py report --plan PLAN.json --run RUN.jsonl
python -I myia_vllm/scripts/testing/harness_select_run.py plan --bench <bench.py> --a "A=<pass.jsonl>" --b "B=<pass.jsonl>" --only a_only,b_only,both_fail --swap --out PLAN-swap.json
python -I myia_vllm/scripts/testing/harness_select_run.py run --plan PLAN-swap.json --out RUN-swap.jsonl --model qwen3.6-35b-a3b --key-config <sk_agent_config.json>
python -I -m pytest myia_vllm/scripts/tests/test_bench_headroom.py myia_vllm/scripts/tests/test_harness_select_run.py -q
```

The run is append-only and resumable: an item already in `RUN.jsonl` is not re-sent.
`--seed` drives the draw, so `--swap` with the same seed reverses the first plan exactly.

## Pitfalls met

- **A compiled pattern takes no flag argument.** `re.search(compiled, text, re.S)` raises
  `ValueError`; the first version did that on the `NEITHER` branch only, so the smoke test
  (two `CHOICE: A`) passed and the run would have died on the first `NEITHER`. The unit
  test caught it; the run was stopped and relaunched on the fixed script.
- `--sample-both-pass 0` means "all"; the first version read it as "none" and excluded
  every item both producers pass.
- `--only` with no value must mean "every stratum". The first version tested membership in
  an empty set and excluded the whole plan; the existing plan test caught it before any call.
- `python -I` does not put the script's directory on `sys.path`: sibling scripts cannot
  import each other, each one loads what it needs by explicit path.
- The engine goes red in the evening. A verifier call took 94 s under load against 8 s
  on a quiet one; 83 calls took more than an hour with the gate waiting between them.
- Never pipe the run's output into `head` or `tail` (the exit code becomes theirs):
  redirect to a file.
