# Two local models in a harness — what collaboration gains, measured on the frozen bench

Seat `myia-po-2026:Embeddings`, 2026-12-07. User mandate of 06/12 (21:21–21:24Z), the line
that fixes the method: « le degré d'indépendance devrait se mesurer à ce que la
collabroation fait gagner ». Protocol published on jsboige/vllm#663 (comments
`7465270119`, `7466907215`): five montages on the same frozen corpus, gain of a montage
over its best member alone.

Qualifiers used below: **VÉRIFIÉ** = measured here or read in the code; **RAPPORTÉ** =
someone else's figure, not re-measured here; **SUPPOSÉ** = inference.

## Verdict

- **Swift alone scores 82/83 on the verified items — exactly the ceiling of the two local
  models together — and its only miss is `t05`, the item neither local model passes.** So on
  this bench the collaboration of the two local models does not beat the verifier used alone:
  the best achievable selector reaches 82/83, the two deployable selectors (verifier montage,
  Voltron routing) reach 80/83, and Swift is 82. The case for the local pair is cost and
  availability, not accuracy, and neither is measured here. Detail in "Results — Swift alone".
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
  carries no section label is the open question, and it is what montage (e) measured.
  Detail and cost in "Results — verifier montage".
- **Voltron turns the oracle into a deployment.** Asked to classify each item into one of
  the five sections, it scores 82/91 = 90.1 % and the harness routes by that class: **80/83
  on the verified items, the same count with the same three misses as the oracle routing**,
  for three classifier calls and ~61 s, against 83 verifier calls for the montage. All nine
  of its classification misses fall inside the same routing arm (tools/fr/qa confusions,
  all routed to MiniCPM5), so on this bench the deployed routing is indistinguishable from
  the oracle. Detail in "Results — montage (e)".
- **Reading one model twice does not stand in for a second model.** Montage (d), the control
  of (c): two passes of MiniCPM5 behind the same verifier score **79/83 on full verification**,
  against 80 for the two models and 82 for Swift alone — below its pre-registered bar, so a
  negative result. The pair's ceiling falls to 80 (both passes fail `c19` and `f08`), where
  two different models share only `t05`. Its agreement gate saves 28 calls of 83 and accepts
  no wrong answer. Detail in "Results — montage (d)".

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

## Results — Swift alone (the reference the montage was missing)

One pass on the 83 items under the coordinator's 8K-token ceiling, 2026-12-07 06:36–07:02Z:
greedy, one call in flight, the capacity gate read before every call and waited on while red,
no parallelism, `max_tokens` 8192. **VÉRIFIÉ**, and it ran on the production engine under live
fleet traffic.

| | score | calls | tokens (prompt + completion) | wall out of gate time |
|---|:--:|:--:|---|---|
| **Swift alone** | **82/83** | 83 | 24 063 + 25 871 | 25.7 min |
| montage (both producers, Swift selects) | 80/83 | 83 | 48 172 + 42 493 | 49.9 min |
| fixed routing by section / Voltron class | 80/83 | 0 / +3 | — | 60.8 s (Voltron) |
| best producer alone | 78/83 | 0 | — | — |
| ceiling (either producer right) | 82/83 | — | — | — |

- **Swift's only miss is `t05`** — the item both local producers also fail. Swift alone attains
  the two-producer ceiling exactly, and no achievable selector reaches it.
- **The montage is 2 items behind asking Swift directly**, for the same 83 calls and ~1.9× the
  tokens: on this bench the collaboration buys no accuracy at all. What it could buy is cost
  (the producers run on the seat's own card; every verifier call is time on the fleet's only
  big engine) and availability (when Swift is loaded or absent) — both unmeasured.
- The verifier is also the slower arm per call: 49.9 min of call time against Swift's 25.7 min
  on the same engine, because each verifier prompt carries two full candidate answers.
- Gate readings during the pass: **104 readings, 101 green, 2 yellow, 1 red** (one 120 s wait,
  at the start), median 6.7 s per reading — the pass never came near the stop thresholds
  (`waiting ≥ 5`, `kv ≥ 95 %`); `waiting` stayed 0 throughout.
- Per item: `.tmp/harness/solo-swift.jsonl` (verdict, tokens, seconds, no model text).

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

## Results — montage (e), Voltron as router

The bench assigns each item a section; a real task does not. Montage (e) asks whether that
label can be recovered from the task text: Voltron (po-2028) classifies each of the 91
items into one of the five sections, the harness routes by that class (code → Mellum, the
rest → MiniCPM5) and scores the routing against the producers' verdicts already on disk.
**VÉRIFIÉ**, 2026-12-07 06:33–06:35Z, three batches of 32/32/27 items on `/v1/tasks`
(`type=classify`, `X-Voltron-Probe: 1`), 20.6 / 17.3 / 22.9 s, **0 failed, 0 unparsed
class**, stages reported by the facade: `a` 27, `b` 64, `c` 0 — no item reached the
fallback stage the workshop brief said to stop on.

| routing | score on the 83 verified items | wrong |
|---|:--:|---|
| oracle (true section) | 80/83 | `f08`, `f09`, `t05` |
| **Voltron class** | **80/83** | `f08`, `f09`, `t05` |
| Mellum alone | 77/83 | |
| MiniCPM5 alone | 78/83 | |
| ceiling (either producer right) | 82/83 | |

- **Class accuracy 82/91 = 90.1 %**; confusions: tools→qa ×7, fr→qa ×1, qa→fr ×1. All nine
  misses sit inside the non-code arm, which the routing rule sends to MiniCPM5 either way,
  so **not one of them changes a route**; `defaulted=0`. The routing therefore equals the
  oracle on the whole bench, i.e. **88/91** including the 8 niah items MiniCPM5 answers
  without a verifier.
- **The routing is the cheap arm**: three classifier calls and 60.8 s of wall time in total
  for 91 items, against 83 verifier calls and 49.9 min for the montage, for the same score.
  It is deployable where the oracle was not, because the class is read from the task text.
- **What it is not**: a better harness than the montage. It is the same 88/91 reached by a
  different route, and it inherits the producers' own misses (`f08`, `f09`, `t05`), which the
  verifier also cannot fix on the two it tries. On a distribution where the section is
  ambiguous (a task that is both code and tools), the 90.1 % is what would move the score;
  this bench does not contain such an item.
- Instrument: the router reuses the bench's own producer verdicts, so it scores routing, not
  answer quality; `router-results.json` holds id, section, predicted class, stage and ok —
  never model text, never the key. Batch envelopes carry `turns` and `dt_s` only (no token
  counts), so the cost triplet for the router is wall time, not tokens.

## Results — montage (d), MiniCPM5 twice behind the verifier

Montage (d) is the control of (c): the same verifier and the same rule, with one model read
twice instead of two models. Pre-registered in `montage-d-preregistration.md` (commit
`a16d0b5924`, 14:01Z) before the first verifier call. The rule, fixed there: worth a harness
only if full verification reaches 82/83, the score of Swift alone. **VÉRIFIÉ**, 2026-12-08
14:04–14:31Z: two stored passes of 2026-12-06 (`bench91-seed42`, `bench91-seed43`, 86/91
each), plan `--seed 42`, no stratum filter, no sampling. Plan sha256 `fa3c92790c34…`, run
sha256 `7116a6d36998…`.

| on the 83 covered items | (d) MiniCPM5 twice | (c) MiniCPM5 + Mellum | Swift alone |
|---|:--:|:--:|:--:|
| each pass alone | 78 and 78 | 78 and 77 | — |
| ceiling (either pass right) | 80 | 82 | — |
| **full verification** (the primary reading) | **79** | 80 | 82 |
| agreement gate | 79, 55 calls | 80, 56 calls | — |
| verifier calls | 83 | 83 | 83 |

- **Full verification is 79/83, under the bar of 82/83: a negative result.** Three under
  Swift alone, one under (c), one above a single pass. Misses: `c19`, `c27`, `f08`, `t05`.
- **Two passes of one model fail together where two models do not.** The ceiling of the pair
  is 80/83: both passes fail `c19` and `f08`, and `t05` is failed by every model on record.
  In (c) the ceiling was 82/83 and only `t05` was shared. The two passes disagree on `c26`,
  `c27`, `f09`, `f12`; the verifier takes the right one on three (`f09` against the first
  pass, `c26` and `f12` against the second) and the wrong one on `c27`, which the second pass
  had right.
- **The agreement gate saves 28 calls of 83 (34 %) and accepts no wrong answer**, against 27
  of 83 in (c). Two passes of one model agree byte for byte on 28 covered items, two models
  on 27: the same frequency within one item, and as safe.
- Cost: 48,924 prompt and 43,688 completion tokens, 26.4 min of wall time for 83 calls, 0
  failed call. By section: code 28/30, tools 14/15, fr 14/15, qa 20/20, niah 3/3.
- Limits: the two passes are two days old and were not re-run; one greedy verifier pass;
  accuracy only. In a plan, the slot `a` is the first position shown to the verifier, not
  producer A — count by label, not by slot.

## What is not measured

- **Cost and availability, the two axes where the local pair could still win.** Swift alone
  is 2 items ahead for the same 83 calls; the producers cost nothing external. No measurement
  of tokens per correct answer, of the pair under a loaded Swift, or of the pair when the
  engine is absent was taken. The bench ranks accuracy only.
- Montages (a) and (b), one producer alone, are its own pass: 78/83 and 77/83 on the covered
  items, 86/91 each on the whole bench. (c), (d) and (e) are measured above. Voltron's service
  refuses judgments by contract (`extract`, `classify`, `numbers`, `diff` only), so it
  cannot replace the verifier: its place is upstream, as a router.
- **The router on ambiguous tasks.** This bench has no item that is honestly both code and
  tools; the 9 misclassifications are all inter-changeable inside the non-code arm. The
  90.1 % would start to cost score on a distribution with code/tools mixes, and that is not
  measured.
- The other three Mellum passes in the verifier montage. The contested items were verified
  twice (both orders), the 73 where both producers pass only once.
- A semantic agreement gate. Byte identity was measured and settles little; "same answer,
  different wording" was not.
- Cost of the producers. The gain is counted in items, not in tokens or seconds: a montage
  that wins 2 items for 91 producer calls and 83 verifier calls may lose on cost.
- Outside the bench. The bench names the section of each item; a real task does not. The
  fixed routing by section is only deployable if something recovers that label from the
  task itself. Montage (e) is that measurement and it holds: Voltron recovers the class at
  90.1 % and the routing scores 80 of 83, the oracle's own count and misses, for three
  calls instead of 83.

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

# montage (e): Voltron as router (key read from --env-file, never printed)
python -I myia_vllm/scripts/testing/voltron_router_run.py --bench <bench.py> --tsv <items.tsv> --dry-run
python -I myia_vllm/scripts/testing/voltron_router_run.py --bench <bench.py> --tsv <items.tsv> --probe
python -I myia_vllm/scripts/testing/voltron_router_run.py --bench <bench.py> --tsv <items.tsv> --out router-results.json
python -I -m pytest myia_vllm/scripts/testing/test_voltron_router_run.py -q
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
