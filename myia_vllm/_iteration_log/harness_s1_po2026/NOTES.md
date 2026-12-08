# S1 — stagnation triage by the local producer, calibration curve

Record of the seat harness S1 as it was calibrated on 2026-12-07. **Nothing is delivered and nothing is
scheduled**: the harness stays unbound until a pass clears the bar stated at the end. Every number below
was read from the run logs under `.tmp/s1/` (scratch, not committed); the corpus, the manifest and the gold
are reproduced by the commands at the bottom. The candidate is **frozen at v11.1**; it has now been read on a
corpus it had never seen, and it did not carry over (last section): S1 stays unbound.

## What S1 does

One open GitHub artifact (issue or PR) with no activity for at least 48 h is sorted into one of four
outcomes — `relancer`, `session_deep`, `pause`, `registre` — according to the fleet's stagnation rule.
The rule engine alone decides `RAS` (closed, merged, or younger than 48 h); the model reads only the
artifacts the rule does not settle. Every triage carries a mechanical proof (decision in the admissible
set, 1–3 citable passage ids, closed-form ask for a relance, a resume condition for a pause, no copied
message, no secret); a failing proof after one repair ask drops the unit instead of being sent. Two refusals
stand without a second ask: a `relancer` where a marked sentence leaves a pause open (a deadline that has passed
closes it, the date of its declaration does not), and a third relance where the thread already ends on two
without an answer. A repair answers the failed checks: an answer that carries another decision, where none of
them asked for one, is dropped (v11.1).

## Corpus and gold

- 43 units collected on 2026-12-07 from the fleet's open artifacts (20 settled `RAS` by the rule, 23 read).
- Gold on 23 units by an independent stronger reader (`sol`), each with a verbatim quote; the quote is what
  the "evidence on the gold passage" column compares against.
- One gold (`jsboige/vllm#426`, `RAS`) falls outside the schema — the rule owns `RAS`, the model never
  returns it — so it is excluded from the agreement exactly as the scorer does, never counted as a model
  error. All agreement figures below are therefore on **22 units**, except where a row says otherwise.
- The gold replayed **as producer** scores 22/22 with evidence, 22/22 delivered: the instrument can reach
  100 % on this corpus, so anything below is the producer, not the scorer.

## The instrument defect that confounds v1–v3

Until v4 the prompt sent the metadata head **as the system message**: the system contract never reached
Mellum. Every v1–v3 reading measured a model answering under a metadata header, and its `quote_verbatim`
contract (the model had to quote a passage itself) failed 23/43 times — a verbatim quote of a passage the
model did not reproduce byte-for-byte is a bad instrument, not a bad triage. v4 replaced the free quote by
**cited passage ids** (`T`, `B1`, `C4.1`, `R1`; 15–600 chars each), rendered by the harness, so evidence is
verbatim by construction. The system contract is now sent as the system message and a test asserts it.

## The curve

| pass | contract | agreement (in-schema) | delivered | spam relances (gold `RAS`/`pause`) | notes |
| --- | --- | --- | --- | --- | --- |
| v3 no-think | free quote, confounded | 13/22 = 59.1 % | 20/43 proofs | 2 (#602, #661) | 23 `quote_verbatim` failures |
| v3 think 16K | free quote, confounded | 7/22 = 31.8 % | 24/43 | 3 (#431, #661, #81) | 7 unparseable answers |
| v4 no-think | ids, system sent | 6/22 = 27.3 % | 4/22 | 0 | 17 `field_ball_who` failures |
| v4 think 16K | ids, system sent | 8/22 = 36.4 % | 22/22 | 0 | drift 10: gold `relancer` read `session_deep`/`pause` |
| **v5 think 16K** | + explicit definitions | **17/22 = 77.3 %** | 18/22 | **4** (#360, #431, #602, #661) | evidence on gold passage 2/18 |
| v6 think 16K | + asymmetric tie-break ("names its resume condition ⇒ pause") | 13/22 = 59.1 % | 17/22 | 3 (#360, #602, #81) | over-pause: 2 gold `relancer` → `session_deep`, 1 → `pause`, 1 `session_deep` → `pause` |
| v7 think 16K | + resume signals shown, + expiry test | **15/22 = 68.2 %** | 16/22 | **0** | delivered agreement 13/16 = 81.2 %; evidence 8/16 = 50 %; 2 units truncated at 16K |
| v8 think 32K | v7, output budget 32 768 only | 15/22 = 68.2 % | 17/22 | 1 | evidence 4/17; **9 of 22 decisions differ from v7** — see the noise section |
| v9 greedy | v7, temperature 0 | **18/22 = 81.8 %** | 15/22 | **0** | delivered agreement 13/15 = 86.7 %; evidence 6/15 = 40 %; 0 error |
| v10 greedy + date | v9 + today's date in the head | 16/22 = 72.7 % | 19/22 | **3** (#431, #602, #661) | delivered agreement 13/19 = 68.4 %; evidence 7/19 = 36.8 %; 0 error |
| v10 greedy, run again | v10, nothing changed | 16/22 = 72.7 % | 18/22 | **3** (#431, #602, #8) | delivered agreement 13/18 = 72.2 %; evidence 4/18 |
| v10 sampled s43 | v10, temperature 0.6, seed 43 | 18/22 = 81.8 % | 16/22 | **1** (#431) | delivered agreement 14/16 = 87.5 %; evidence 3/16 |
| v10 sampled s44 | same, seed 44 | 17/22 = 77.3 % | 14/22 | **2** (#431, #661) | delivered agreement 11/14 = 78.6 %; evidence 8/14; 1 unit without answer |
| v10 sampled s45 | same, seed 45 | 14/22 = 63.6 % | 17/22 | **1** (#661) | delivered agreement 12/17 = 70.6 %; evidence 4/17 |
| v10 greedy, Swift as producer | v10, through the hub, capacity gate before every call | 18/22 = 81.8 % | 19/22 | **2** (#431 relance, #661 registre) | delivered agreement 17/19 = 89.5 %; evidence 10/19 = 52.6 %; 0 repair |
| **v11 sampled s43** | the thread's facts shown, two held | **20/22 = 90.9 %** | 15/22 | **0** | delivered agreement 14/15 = 93.3 %; evidence 5/15 = 33.3 % |
| v11 sampled s44 | same, seed 44 | 18/22 = 81.8 % | 19/22 | **0** | 17/19 = 89.5 %; evidence 9/19 = 47.4 % |
| v11 sampled s45 | same, seed 45 | 18/22 = 81.8 % | 15/22 | **0** | 14/15 = 93.3 %; evidence 6/15 = 40.0 % |
| v11 greedy | same, temperature 0 | 19/22 = 86.4 % | 19/22 | **0** | 17/19 = 89.5 %; evidence 9/19 = 47.4 % |
| v11 greedy, Swift as producer | same through the hub | 19/22 = 86.4 % | 20/22 | 0 relances; 1 `registre` (#661, gold `session_deep`) | 19/20 = 95.0 %; evidence 12/20 = 60.0 %; 0 repair |

Cost per pass (43 units, thinking, 2 workers): v4 16K 103 545 prompt + 124 651 completion tokens, 19 min,
max latency 271 s; v5 166 119 + 134 013, 20 min, 235 s; v6 160 944 + 156 379, 23 min, 382 s; v7 147 171 +
205 035, 29 min 24 s, 354 s; v8 174 286 + 194 765, 25 min 37 s, 294 s; v9 166 838 + 177 992, 19 min 42 s,
205 s; v10 148 846 + 154 442, 16 min 6 s, 171 s; v10b 157 632 + 160 747, 14 min 36 s, 116 s; v10 s43 178 596 +
155 564, 18 min, 234 s; s44 163 858 + 184 394, 27 min 32 s, 590 s; s45 147 400 + 175 119, 15 min 57 s, 166 s;
v11 s43 185 202 + 157 402, 14 min 10 s, 135 s; s44 167 841 + 153 937, 14 min 38 s, 223 s; s45 181 541 +
148 792, 13 min 7 s, 170 s; v11 greedy 164 525 + 138 741, 11 min 42 s, 104 s. Swift through the hub: v10
95 458 + 35 324, 23 min 44 s, 113 s; v11 99 000 + 30 458, 26 min 19 s, 268 s; 23 calls each, gate green at
every call, 0 repair. 0 transport errors from v5 to v11 (two parse failures on v4, two truncations on v7, one
unit without answer on v10 s44, see below). The gold replay makes 0 calls.

## What the passes established

Read with the noise section below: a difference of four units between two sampled passes is not a finding.

- **Definitions moved the model by far more than the noise** (v4 8/22 → v5 17/22, +9 units): spelling out
  each of the four outcomes and their order is worth more than thinking on/off.
- **The costly error is the wrong relance.** v5 fired four relances on items the gold pauses, which is the
  failure the stagnation rule exists to prevent. That alone forbids delivery, whatever the agreement.
- **The resume conditions were in the prompt and the model still missed them.** For #360 (« Condition de
  reprise : la lane claudish écrit sur son dashboard… », passage C2.2) and #81 (« Critère de reprise, au
  premier des deux… », passage C3.6) the passages were shown in v5 and v6 — verified by replaying `shown()`
  at the run's budget — and the model cited other passages instead. This is read from the prompts and the
  cited ids, not from a score, so it does not depend on the noise. With the passages surfaced (v7), both
  are answered `pause` citing them.
- **The v6 tie-break is not shown to help or to hurt.** v6 lost four units against v5 (17 → 13) and v7
  regained two; both steps sit inside the pass-to-pass band.
- **A dated pause must expire.** `jsboige/vllm#628` carries an explicit dated pause (« suspendu jusqu'au
  2026-12-02 17:47Z inclus », passage C7.3) whose date had passed by the run's `--now` (2026-12-07): the
  gold says `relancer`. Any rule that reads "resume condition present ⇒ pause" is wrong by construction here.

## The marker counterfactual (offline, no model call)

A regex over the same passages (`RESUME_MARK`: « condition/critère de reprise », « on reprend quand/dès
que », « bloqué/repoussé jusqu'à », « suspendu jusqu'à/pour/tant », « au premier des deux ») finds a resume
condition on **5 of the 23 gold units**: #228, #360, #602, #81 (all gold `pause`) and #628 (gold
`relancer`, expired). Forcing `pause` whenever the marker fires would have scored **16/23 with 0 spam**,
against 13/23 and 3 spam for v6 — but it would have paused #628 (wrong) and, with the loose first version
of the regex, #426 on generic prose ("dès que le modèle exact est nommé"). The marker is therefore a
**finder, not a decider**: it surfaces the passages, the model and the date decide.

That finding is what v7 implements: the three latest marked passages are shown above the thread as
« Signal de pause [id] : … », and the contract says a condition that is met — or dated and past — means the
pause expired, so the gesture is a relance; a mere deadline is not a resume condition.

## v7 (same corpus, same operating point)

Run 07:29:31→07:58:55Z, 147 171 prompt + 205 035 completion tokens, max latency 354 s. **The costly error is
gone**: 0 delivered relances on a gold `RAS`/`pause` (v5 had 4, v6 had 3), and the evidence now lands on the
gold passage 8 times in 16 (v5 2/18, v6 4/17). Agreement 15/22 = 68.2 %, delivered agreement 13/16 = 81.2 %.

What moved, unit by unit (read from the results, not inferred):

- **The signals fixed the misses the model made on its own**: #360 answered `pause` citing C2.2, #81 `pause`
  citing C3.6, #661 `session_deep` (gold) citing C2.2, #681 `relancer` (gold).
- **The proof caught the surviving spam instead of the model**: #602 still answered `relancer`, and its draft
  was refused by `carries_something_new` — dropped, never delivered.
- **The expiry test did not fire on #628**: the model read the resume condition (C7.4, "po-2025 joignable et
  un chiffre pair posté") as unmet and answered `pause`; the gold says the dated pause expired. One unit, one
  confusion, and the only wrong decision that survives delivery.
- **The proof also drops correct answers**: #440 answered `relancer` (gold) with a draft that fails
  `ask_closed_form` — right decision, dropped for its form. That is the price of the hard gate, and it is
  visible in the delivered count (16/22).
- **Two units were truncated, not wrong**: #239 and #65560 came back `finish=length` at 16 384 completion
  tokens with an empty body — the reasoning consumed the whole budget before writing the JSON. v8 reruns the
  same contract with a 32 768 budget to isolate this.

## v8 (only the output budget changes) — and the noise it exposed

Run 07:59:56→08:25:33Z, 174 286 prompt + 194 765 completion tokens, max latency 294 s, 0 error. The two
truncations are gone (#239 and #65560 now return a JSON object), but the agreement stays at 15/22 = 68.2 %
and **9 of the 22 decisions differ from v7** although only `--max-tokens` changed, with the same seed:

| unit | v7 | v8 | gold |
| --- | --- | --- | --- |
| jsboige/vllm#198 | registre | relancer | registre |
| jsboige/vllm#239 | (truncated) | pause | relancer |
| jsboige/vllm#440 | relancer | session_deep | relancer |
| jsboige/vllm#506 | relancer | pause | relancer |
| jsboige/vllm#602 | relancer | pause | pause |
| jsboige/vllm#661 | session_deep | relancer | session_deep |
| vllm-project/vllm#51684 | session_deep | relancer | relancer |
| vllm-project/vllm#58813 | session_deep | relancer | relancer |
| vllm-project/vllm#65560 | (truncated) | relancer | relancer |

Four flips gain, four lose, one truncation becomes an error: the two passes land on the same count by
compensation, not by stability.

## Pass-to-pass noise is larger than the contract effects measured here

The producer answers at temperature 0.6 with a fixed seed, two workers, on an engine that also served a
vigie probe and an sk-agent call during v7. A seed fixes a request, not a batch: two requests that share a
forward with different neighbours sample different tokens. **A single pass therefore moves ±4 units of 22
(±18 points) with no change in the contract**, and v5 (17), v6 (13), v7 (15), v8 (15) sit inside that band.
Consequences for reading the curve:

- "v6 regressed against v5" and "v7 recovered" are **not established**: the differences are within the noise.
- What holds across every pair of passes is the costly error: **7 delivered relances on a gold `pause`/
  `session_deep` in v5+v6 (no signals), 1 in v7+v8 (signals)**. That is the only effect with a sign that
  does not flip.
- Evidence on the gold passage (2/18, 4/17, 8/16, 4/17) is too noisy to rank contracts either.
- Comparing contracts needs **more than one pass**: greedy removes the sampling noise, but v9 and v10, both
  greedy, differ on 5 of 22 decisions after a one-line change of the prompt. *(Corrected after the v10 rerun,
  below: the same prompt, still greedy, differs on 4 of 23 on its own. The 5 are not attributable to the line.)*

## v9 (greedy): one pass at 81.8 %, read again after v10

Run 08:27:26→08:47:08Z, 166 838 prompt + 177 992 completion tokens, max latency 205 s, 0 error. **Agreement
18/22 = 81.8 %**, delivered 15/22 with 13/15 = 86.7 % agreement on what is delivered, **0 delivered relances
on a gold `pause`/`session_deep`** — a zero that v10 shows was owed to two form refusals, see the v10 section.
The same contract sampled at 0.6 scored 68.2 % twice and greedy 81.8 % once; v10, greedy again with one line
added to the prompt, scores 72.7 %. Greedy removes the sampling noise, not the sensitivity to the prompt.

> **Corrected by the rerun (section « v10 read again »):** an identical greedy prompt is not a fixed point
> either — v10 and v10b, nothing changed, differ on 4 of 23 decisions. « Greedy removes the sampling noise » is
> true of one engine call, not of a pass.

The four disagreements: #198 (`registre` read `pause`), #628 (`relancer` read `pause`), #661
(`session_deep` read `relancer`), and one `pause` read `relancer` that the proof dropped.

### The evidence gate, audited rather than redefined

Gate 3 says the evidence must land on the gold passage at least half the time; v9 delivers 6/15 = 40 %. The
nine delivered triages off the gold passage were read one by one:

- **Eight agree with the gold decision and cite an on-topic passage** — a different anchor than the gold
  reader's. #440 cites B8 (« Le vérificateur demande le diff ; il faut le lui donner »), #550 B7 (« What the
  nb_coder harness still needs »), #583 the open checklist (B5), #681 the reset measurements (B2, B3, C1.2),
  #58807 the crash description (B2), #65560 the coverage-gap list (B10), #239 the 21/11 relance heading (C1),
  #431 the title and the design paragraph (T, B1). The metric compares two readers' choice of anchor, not
  whether the evidence carries the decision. The gold reader flagged its own label `low` confidence on five
  of these nine (#431, #440, #550, #628, vllm#65560), and on 9 of the 23 units overall.
- **One is the real miss**: #628, and its reason shows why — « La pause mentionnée dans C7.3 est encore en
  vigueur jusqu'au 2026-12-02 ». The prompt carried the thread's dates and the artifact's age, but **never
  today's date**, so the expiry test had nothing to compare against. That is an instrument gap, not a
  reasoning one; v10 adds one line (« Aujourd'hui : … (UTC) ») to the head.

Gate 3 is left as written and is reported as **not met**. Changing a bar after reading the result is not this
record's business; what the audit shows is that the bar measures anchor agreement, and that its misses are
one real error plus eight anchor differences.

## v10 (greedy, today's date in the head): v9's zero did not survive

> **Read again after the v10 rerun (section « v10 read again »):** neither « the date fixed its unit » nor
> « five decisions differ for one line » holds. On the identical prompt #628 is answered `pause` again (v10b,
> s45) and 4 decisions differ on their own. The two bullets below are kept as they were first read.

Run 08:59:21→09:15:27Z, 148 846 prompt + 154 442 completion tokens, max latency 171 s, 0 error. Agreement
16/22 = 72.7 %, delivered 19/22 with 13/19 = 68.4 % agreement on what is delivered, evidence on the gold
passage 7/19 = 36.8 %, and **3 delivered relances on a gold `pause`/`session_deep`** (#431, #602, #661).

- **The date seemed to do what it was added for**: #628 is answered `relancer`. It is the only unit v9 got wrong for
  want of a date.
- **Five decisions differ from v9** *(not attributable to the line, see the rerun)*: #198 (`pause` → `session_deep`; gold `registre`), #239 (`relancer` →
  `pause`), #431 (`pause` → `relancer`), #628 (`pause` → `relancer`), vllm#51684 (`relancer` → `pause`). One
  line added to the head, four units lost for one gained. v10 also shortened the `evidence_ids` bullet of the
  system contract (it dropped « les plus récents ») to keep the budget test under 8 000 characters: two
  changes in one pass, and the second is a confound of the first.
- **v9's zero was a form refusal, not a decision.** Read unit by unit, v9 answers `relancer` on #602 and #661
  as well; both drafts were refused by `ask_closed_form` (they end in a statement, not a question), and the
  same checks refused five right relances in that pass (#438, #446, #454, vllm#51684, vllm#58813) and three
  in v10 (#440, #454, vllm#58813). In v10 the drafts on #602 and #661 end with a question and go through.
  **The form checks refuse units at random with respect to right and wrong**: at the decision level the
  costly error is 2 of 22 in v9 and 3 of 22 in v10. The v9 row keeps its delivered figure and is read as "two
  wrong relances, both refused for their form".
- **Why #602**: its reason in both passes is « La condition de reprise mentionnée dans B3 est déjà remplie ».
  B3 is a table of PR groups which says of one group « sa condition de reprise (jsboige-mcp-servers#1856) est
  remplie ». The gold (high confidence) reads the latest comment: the session is conditioned on host memory
  under 85 % on two spaced measurements, last measured 96,5 %. The model anchored on an older table instead
  of the last state of the thread.
- **Why #431 and #661 are a different class**: neither thread names a resume condition (#431 says « le driver
  suivra quand la file de PRs de cette lane sera stabilisée », a form the marker does not cover), and the gold
  reader itself hesitated on both (« hésitation : relancer », confidence `low`). A rule cannot settle what
  two readers read differently; the next section handles the units the thread does settle.

## v10 read again: one pass is not a fixed point

The v10 prompt was run four more times on Mellum at the production operating point — one greedy repeat (v10b)
and three sampled passes (temperature 0.6, seeds 43, 44, 45, 32 768 output tokens) — and once with **Swift as
producer** (next section). What this corrects in the v10 section:

- **An identical prompt is not reproduced.** v10 and v10b, both greedy, differ on **4 of 23 decisions**, and the
  four are units where at least one of the two passes went through a repair ask; on the 19 others the decision is
  the same. #628 is answered `pause` again in v10b and in s45, with the date line present.
- **Two sampled Mellum passes differ on 5 to 7 of 23**, Swift and a Mellum pass on 3 to 6.
- Over the six passes, **11 units are right every time** (#438, #440, #446, #454, #506, #550, #583, #681, #81,
  vllm#58807, vllm#65560), **3 are wrong every time** (#426, outside the schema; #431; #661) and **9 move**.

The decisions, whether or not the proof held, on every unit that moves or is always wrong (v10: v10, v10b,
s43, s44, s45, Swift; v11: s43, s44, s45, greedy, Swift — the v11 column is read further down):

| unit | gold | v10, six passes | v11, five passes |
| --- | --- | --- | --- |
| #198 | registre | S, S, r, –, P, r | r, R, R, P, r |
| #228 | pause | P, P, R, P, R, R | P, P, R, P, R |
| #239 | relancer | P, R, R, R, R, R | R, P, R, R, R |
| #360 | pause | P, P, P, P, R, P | P, P, P, P, P |
| #431 | pause | R, R, R, R, S, R | P, P, P, P, P |
| #602 | pause | R, R, P, R, R, R | R, R, R, R, R |
| #628 | relancer | R, P, R, R, P, R | R, R, R, R, R |
| #661 | session_deep | R, R, R, R, R, r | S, S, P, P, r |
| #8 | pause | P, R, P, P, P, P | P, P, P, P, P |
| vllm#51684 | relancer | P, R, R, S, R, R | R, P, R, R, R |
| vllm#58813 | relancer | R, R, S, R, S, R | R, R, R, R, R |
| vllm#65560 | relancer | R, R, R, R, R, R | P, R, R, R, R |

R `relancer`, r `registre`, P `pause`, S `session_deep`, – no answer.

The vote over these six passes, decision level (offline, no model call):

| rule | delivered | agree with gold | `relancer` where the gold pauses | left to the lane |
| --- | --- | --- | --- | --- |
| at least 1 pass agrees | 22 | 18 | 4 | 0 |
| at least 3 of 6 | 21 | 17 | 4 | 1 |
| at least 5 of 6 | 17 | 14 | 3 | 5 |
| **all 6 agree** | **11** | **11** | **0** | 11 |

## Swift as producer (v10 prompt, through the hub)

`--route` reads the base URL and the key of the model's entry in the seat's sk-agent config (nothing is
printed), `--gate` reads the capacity of the shared engine before every call (green and yellow let the call
through; red or unreadable is read again after 5 min, an hour at most, then the unit is left to the next pass),
one call in flight. Run 10:25:07→10:48:51Z: 23 calls, gate green 23 times, 95 458 prompt + 35 324 completion
tokens, max latency 113 s, **0 repair ask** (the Mellum passes of the same prompt went through 9 to 15).

Agreement 18/22 = 81.8 %, delivered 19/22 with 17/19 = 89.5 %, evidence on the gold passage 10/19 = 52.6 %.
Swift differs from each Mellum pass on 3 to 6 of 23 decisions, and **makes the same two errors**: `relancer` on
the gold `pause` #431 (delivered), `registre` on #661 (gold `session_deep`). The two errors are therefore not
the small model's.

## Why two errors never moved

Read from the threads, not from a score:

- **#431** (gold `pause`): its last comment says « le driver suivra quand la file de PRs de cette lane sera
  stabilisée » (C3.15). That is a resume condition the marker did not cover, so no « Signal de pause » line was
  shown and `pause_not_closed` did not fire. A fact the harness could read and did not.
- **#661** (gold `session_deep`): its thread is two comments, opened by « ## Relance du 01/12 » and « ## Relance
  du 03/12 », with no answer since. Mellum miscounted (« Une seule relance déjà effectuée ») where the
  contract's rule says that several relances without progress call for a session.
- **#8** (gold `pause`, wrong in v10b only): « mise en pause explicite », « Reprise si », « Réévaluation au
  24/01/2027 » — an explicit dated pause, unflagged.
- **#602** (gold `pause`, high confidence): the model answers `relancer` in 10 passes of 11 because the body's
  table says of one group « sa condition de reprise (jsboige-mcp-servers#1856) est remplie ». The gold reads the
  last comment: the session is conditioned on host memory under 85 %, last measured 96,5 %. Showing the older
  sentence does not help this unit; only the proof holds it.

## v11: the thread's own facts are shown, and two are held

The system contract is byte-identical to v10. Three facts are read mechanically and shown above the thread,
the model judges them:

1. **Resume signals.** The marker also finds a declared pause (« mise en pause », « pause explicite/datée ») and
   a deferred follow-up (« suivra quand », « reviendra dès que », « reprise si »). Each signal is shown as its
   marked sentence, **around its marker**: the first version of v11 showed the head of the passage, and on 4 of
   the 11 signal lines of the corpus that excerpt named no condition (#602's sits at char 267). With the
   excerpt around the marker, 19 of the 19 marked sentences of the corpus show theirs.
2. **The deadline that has passed.** A date closes a pause only when a deadline phrase introduces it in the
   marked sentence itself: the date of the declaration does not, and neither does the review of a pause written
   in another sentence (#228, « Revue de la pause : au plus tard le 2026-12-05 » — a thread-wide rule would
   have delivered a wrong relance there).
3. **The relances the thread already carries**, counted, dated, and whether they end it without an answer.

Two are also held by the proof: `pause_not_closed` now reads « a marked sentence leaves a pause open and no
marked sentence closes it with a passed deadline »; `already_relanched` refuses a relance where the thread ends
on two relances without an answer, and asks again.

**English markers were tried and dropped on evidence**: `waiting until`, `on hold until`, `will follow once`
match « Waiting until #65676 merges would be cleanest for the GPTQ int8 part » on vllm#65560 (gold
`relancer`), and would have refused its just relance in 5 stored passes.

Replayed on the stored answers of the nine earlier passes (no model call), relances delivered on a gold
`pause`/`session_deep`:

| pass | before | after | newly withheld | right triages lost |
| --- | --- | --- | --- | --- |
| v7 | 0 | 0 | none | 0 |
| v8 | 1 | **0** | #661 | 0 |
| v9 | 0 | 0 | none | 0 |
| v10 | 3 | **0** | #431, #602, #661 | 0 |
| v10b | 3 | **0** | #431, #602, #8 | 0 |
| v10 s43 | 1 | **0** | #431 | 0 |
| v10 s44 | 2 | **0** | #431, #661 | 0 |
| v10 s45 | 1 | **0** | #661 | 0 |
| Swift v10 | 1 | **0** | #431 | 0 |

**A six-unit probe** (#661, #431, #8, #198, #239, vllm#58813; sampled, seed 46; the passage-head excerpt, before
the excerpt was moved): the two errors that never moved are answered right on the first decision — #431
`pause`, #661 `session_deep` — and #8 `pause`.

**Five full passes** then ran: three sampled with the v10 seeds, one greedy, one Swift greedy. Against the
pass of the same seed:

| pass | v10 | v11 | difference |
| --- | --- | --- | --- |
| sampled, seed 43 | 18/22 = 81.8 % | 20/22 = 90.9 % | +2 |
| sampled, seed 44 | 17/22 = 77.3 % | 18/22 = 81.8 % | +1 |
| sampled, seed 45 | 14/22 = 63.6 % | 18/22 = 81.8 % | +4 |
| greedy (Mellum) | 16/22 = 72.7 % | 19/22 = 86.4 % | +3 |
| greedy (Swift) | 18/22 = 81.8 % | 19/22 = 86.4 % | +1 |

Mean of the Mellum passes: 73.6 % over the five v10 passes, 85.2 % over the four v11 passes. **No relance is
delivered on a gold `pause`/`session_deep` in any of the five**, where v10 delivered 1 to 3. Over the five
passes: **15 units right every time** (11 with v10), **2 wrong every time** (#426, outside the schema; #602,
withheld by the proof every time), **6 that move** (#198, #228, #239, #661, vllm#51684, vllm#65560). Two
passes differ on 2 to 5 of 23 decisions (3 to 8 with v10).

- **#431 is answered `pause` in 5 passes of 5**, by both engines, citing C3.15.
- **#661 loses its relance in 5 passes of 5**: `session_deep` twice, `pause` twice (the model reads a
  measurement dated 07/12 in the body as an open condition), `registre` on Swift — that one is delivered, and
  it is the wrong gesture of the pass.
- **#602 is still answered `relancer` in 5 passes of 5** and withheld in 5 of 5: nothing wrong leaves, and the
  right `pause` is never delivered either.

The vote over the five v11 passes, decision level: 3 of 5 agree on 20 units, 19 of them right, 1 `relancer`
where the gold pauses (#602), 2 left to the lane; all 5 agree on 16, 15 right, 1 `relancer` where the gold
pauses, 6 left to the lane.

## The repair ask, measured: it changes decisions, and not for the better

v11 keeps the first decision of a unit apart from the repaired one. On the four Mellum passes a repair changed
4 decisions: #198 (s43) `relancer` → `registre`, the gold; #239 (s44), vllm#51684 (s44) and vllm#65560 (s43)
`relancer` → `pause`, against the gold three times. Asked again about the **form** of its draft, the model
sometimes triaged again. Swift, which needed no repair, shows nothing here.

**v11.1: a repair answers the failed checks.** Where none of them asks for another decision (only
`already_relanched` does), an answer that carries one is dropped and the first triage stands — it had failed
the proof, so the unit is withheld. The rule is replayed on the stored passes without a model call: the repair
call is made either way, only its result is handled differently.

| v11 pass | delivered / right / wrong before | after the rule |
| --- | --- | --- |
| s43 | 15 / 14 / 1 | 13 / 13 / **0** |
| s44 | 19 / 17 / 2 | 17 / 17 / **0** |
| s45 | 15 / 14 / 1 | 15 / 14 / 1 (#661 → `pause`) |
| greedy | 19 / 17 / 2 | 19 / 17 / 2 (#198, #661 → `pause`) |
| Swift | 20 / 19 / 1 | 20 / 19 / 1 (#661 → `registre`) |

Four changes is a small count; the rule is kept because it follows from what a repair is, not from the count.

## Two deliveries: the proof held, and the reading list

The form checks (`ask_closed_form`, `carries_something_new`) refuse units at random with respect to right and
wrong: in v11 s43, 6 just relances were withheld for their form (#239, #440, #506, #628, vllm#51684,
vllm#58813). A lane that writes its own message does not need the draft's form; the scorer now also counts the
**reading list** — a triage is read when every check but the draft's form holds. On the v11 passes, with the
v11.1 rule:

| pass | proof held: delivered / right / wrong / on the gold passage | reading list: read / right / wrong / on the gold passage |
| --- | --- | --- |
| s43 | 13 / 13 / 0 / 5 | 19 / 19 / 0 / 9 |
| s44 | 17 / 17 / 0 / 8 | 19 / 18 / 1 / 8 |
| s45 | 15 / 14 / 1 / 6 | 20 / 18 / 2 / 7 |
| greedy | 19 / 17 / 2 / 9 | 21 / 19 / 2 / 9 |
| Swift | 20 / 19 / 1 / 12 | 20 / 19 / 1 / 12 |

No relance is read on a gold `pause` in any pass: the two units where the model still answers `relancer` on a
pause (#228 in two passes, #602 in five) are withheld by `pause_not_closed`, which is not a form check. What
the reading list adds is coverage (2 to 6 units per pass) and one wrong read: #198 `relancer` on s44 (gold
`registre`), refused by its form in the strict count.

## The gate: a relance needs a past date where the thread names a pause

Every costly error on a **high-confidence** gold pause landed on a unit whose thread names a resume
condition (#360, #81, #602). The marker already surfaces those passages to the model; the harness now also
gates the one gesture that leaves the seat: a `relancer` is delivered only when a marked sentence carries a
date earlier than today (`pause_not_closed`). An undated condition that the model judges met is left to the
lane, and that refusal is never asked back to the model. The marker still never forces a `pause`.

Replayed on the stored answers of each pass (no model call), delivered relances on a gold `pause`:

| pass | before the gate | after the gate | units the gate refuses | right triages lost |
| --- | --- | --- | --- | --- |
| gold replayed as producer | 0 | 0 | none (#628's pause is dated 2026-12-02, so its relance goes) | 0 |
| v5 | 4 | 2 | #360, #602 | 0 |
| v6 | 3 | **0** | #360, #602, #81 | 0 |
| v7 | 0 | 0 | none | 0 |
| v8 | 1 | 1 | none | 0 |
| v9 | 0 | 0 | none (the form checks had already refused #602) | 0 |
| v10 | 3 | 2 | #602 | 0 |

The gate removes the costly error wherever the thread states the pause, and costs no right triage in any
pass. What it leaves (#431, #661) is the class the thread does not settle.

## What a vote across passes would deliver (offline, no model call)

The decisions of v7, v8, v9 and v10 on the same 22 units, counted whether or not the proof held:

| rule | delivered | agree with gold | relancer where the gold pauses | left to the lane |
| --- | --- | --- | --- | --- |
| at least 1 pass agrees (no vote) | 22 | 17 | 3 | 0 |
| at least 2 of 4 | 21 | 16 | 3 | 1 |
| at least 3 of 4 | 19 | 15 | 3 | 3 |
| **all 4 agree** | **11** | **11** | **0** | 11 |

Four passes out of four agree on 11 units and are right on all of them; the units they disagree on are
exactly the ones that need a reading (#198, #239, #431, #602, #628, #661, vllm#51684). This is an indication,
not a result: 11 units, and the four passes are not independent samples (v9 and v10 are greedy on nearly the
same prompt, v7 and v8 differ by the output budget only). A unanimous `relancer` is right on 8 units out of 8
here, and every costly relance is non-unanimous.

The same reading on the five v11 passes gives 16 units where all agree: 15 right, and one `relancer` where the
gold pauses (#602, withheld by the proof in every pass) — the agreement stops being a signal once the model
makes the same wrong decision every time. What still separates right from wrong is not consensus but the
thread's own facts, which is why the gate and the resume signals moved the numbers and a vote did not.

## Calibration bar (stated before delivery)

S1 is deliverable only if, on this corpus and at the production operating point, it reaches:

1. **0 delivered relances on a gold `RAS` or `pause`** — the costly error, a hard gate;
2. **agreement ≥ 80 %** on in-schema units (22 here);
3. **evidence on the gold passage ≥ 50 %** of delivered triages (v5 2/18, v6 4/17).

Anything below stays unbound: the harness can run and be measured, but nothing it produces is sent to
GitHub or a dashboard.

Status after v10: **gate 1 fails at the decision level** (2 wrong relances of 22 in v9, 3 in v10; the gate of
the previous section brings v10 to 2 and v6 to 0, and leaves #431 and #661, which the thread does not
settle), **gate 2 fails** (72.7 %; the 81.8 % of v9 is one greedy pass and did not survive a one-line change
of the prompt), **gate 3 fails** (7/19 = 36.8 %). S1 stays unbound. The bar is kept as stated; it is not
lowered to fit the result.

Status after v11.1, on the five v11 passes, the proof held:

| pass | gate 1: relances delivered on a gold `RAS`/`pause` | gate 2: agreement | gate 3: evidence on the gold passage |
| --- | --- | --- | --- |
| Mellum s43 | 0 | 20/22 = 90.9 % | 5/13 = 38.5 % |
| Mellum s44 | 0 | 18/22 = 81.8 % | 8/17 = 47.1 % |
| Mellum s45 | 0 | 18/22 = 81.8 % | 6/15 = 40.0 % |
| Mellum greedy | 0 | 19/22 = 86.4 % | 9/19 = 47.4 % |
| Swift greedy | 0 (one `registre` delivered on #661, gold `session_deep`) | 19/22 = 86.4 % | 12/20 = 60.0 % |

On Mellum, v11.1 clears gates 1 and 2 on four passes of four and **fails gate 3 on four of four** (38.5 to
47.4 %). Swift as producer clears the three on one pass. **S1 stays unbound**, for two reasons: the local
producer does not reach gate 3, and none of this is out of sample — the marker, the deadline rule and the
relance count were read on these 22 units, so the passes measure the instrument on the corpus it was adjusted
to.

Next, in order: (1) a fresh corpus of artifacts this record never read, gold written blind by an independent
reader, the same passes — v11.1 is frozen for it; (2) if it holds, the shape the votes suggest: several local
passes, the verifier asked only where they disagree (6 units here against 23 for a full pass), the result a
**reading list** for the lane — decision, cited passages, draft ask — never a sender; (3) one fact the rule
allows and the prompt does not show yet: a thread that names a wait on the user (`registre`). #198 (gold
`registre`) is answered `relancer` in three Mellum passes of four and `pause` in the fourth; Swift answers
`registre`. Not implemented: a single unit cannot settle it.

## Out of sample (2026-12-07 13:36→13:48Z): the calibration does not carry over

Step (1) was run the same day, on the frozen v11.1 candidate, before the numbers above were known good.

**The corpus.** 12 open artifacts of `jsboige/roo-extensions` — a repository this record had never read
(the 43 calibration units came from `jsboige/vllm` and `vllm-project/vllm`) — with no activity for 48 h or
more, collected at 13:36Z from a pool of 25 (the 12 smallest threads, 2.4 to 43 KB). **Gold written blind**
by an independent stronger reader (`sol`), in a separate context given only the dumped threads and the rule:
no harness, no answers (none existed yet), no record. It checks clean (`gold_check`, 12/12, quotes verbatim)
and is not degenerate — 6 `relancer`, 3 `pause`, 2 `registre`, 1 `session_deep`; 4 labels `high`, 2 `low`.

**Two passes, same operating points as the calibration** (both `--now 2026-12-07T13:45Z`, one repair ask):
s43 (temperature 0.6, seed 43, 32 768 output tokens) 79 633 + 63 776 tokens, 6 min 5 s, max latency 94,8 s,
3 repairs; greedy (16 384) 79 846 + 63 636, 5 min 27 s, 92,6 s, 2 repairs. 0 error, 0 unit without answer.

| pass | gate 1: relances delivered on a gold `pause` | gate 2: agreement | gate 3: evidence on the gold passage | reading list |
| --- | --- | --- | --- | --- |
| s43 | **1** (#5041) | **7/12 = 58.3 %** | 2/7 = 28.6 % | 9/12, 4/9 = 44.4 %, 2/9 |
| greedy | 0 | **5/12 = 41.7 %** | 1/9 = 11.1 % | 9/12, 4/9 = 44.4 %, 1/9 |

**All three gates fail on both passes.** And the failures are not noise:

- **The model never produces `registre` or `session_deep`** — 0 in 24 answers. Both gold `registre` units
  (#5050, #5102) are answered `relancer` in both passes, and the gold `session_deep` (#2404) is answered
  `pause` then `relancer`. This is the same defect #198 and #661 showed in sample; on 22 units it cost 2
  units, on this corpus it costs 3 of 12, and it is now the dominant term.
- **`pause_not_closed` over-fires on this repo**: 3 failed checks per pass, withholding four relances the gold
  reader judged right (#1997, #2245, #4565, #2404). The marker reads a resume condition the gold did not.
- **The two passes disagree on 5 of 12 decisions** (#1997, #2404, #4565, #4830, #5041): pass-to-pass noise is
  as large as the effect, as in sample.
- One costly error at the delivered level, s43: #5041, gold `pause`, answered `relancer`, and the proof held.

**What this settles.** The 85.2 % of the in-sample v11 passes was **not evidence of generalisation**: on
unseen artifacts from another repository the same frozen candidate lands at 42-58 %, with none of the four
classes it never emits. The calibration bar did its job — it kept a harness unbound that would have delivered
wrong triages. Two limits on the reading, both stated rather than used as excuses: 12 units is small, and the
`--lane` line named the vLLM fleet while these artifacts belong to several lanes (the decision vocabulary is
lane-agnostic, `ball` is not — ball agreement was 9/12 on both passes).

**What it implies for the next iteration**, in order: (1) the missing mechanism is not the gate but the two
_classes the model never chooses_; the candidate parked as (3) above (show the sentence that names a wait on
the user, as v11 shows the resume signals) is now the first thing to try, and `session_deep` needs the same
treatment (its relance count is shown but not made decisive); (2) the marker must learn the roo-extensions
phrasings it fires on — read the three failing threads first, they are the only evidence of over-fire;
(3) only then a new out-of-sample corpus, written blind the same way. Until a candidate clears the bar on a
corpus it never saw, **S1 stays unbound**.

## Reproduction

```bash
# 1. collect the corpus (gh, read-only)
python -I myia_vllm/scripts/testing/s1_stagnation.py collect --out .tmp/s1/units.jsonl
# 2. gold by the independent reader (outside the run; kept as .tmp/s1/gold-sol.jsonl)
# 3. a pass: producer = Mellum on this seat, thinking, 2 workers, greedy or sampled, one repair ask
bash .tmp/s1/passes_v10.sh         # run + score, log in .tmp/s1/run-v10-greedy-date.log
bash .tmp/s1/passes_v11.sh         # v11, four passes (3 sampled seeds + greedy)
#    a remote producer: --route <entry> reads base URL and key from the seat's sk-agent config (never printed),
#    --gate <url> reads engine capacity before every call and defers on red (one call in flight)
bash .tmp/s1/pass_swift_v11.sh     # Swift greedy through the hub, gate http://192.168.0.47:5002/metrics
# 4. replay the current proof on a pass's stored answers (no model call), read a vote across passes
python -I .tmp/s1/replay_gate.py .tmp/s1/units.jsonl .tmp/s1/gold-sol.jsonl .tmp/s1/results-mellum-s42-v10-greedy-date.jsonl
python -I .tmp/s1/vote_offline.py .tmp/s1/gold-sol.jsonl .tmp/s1/results-mellum-s42-v7-think16k.jsonl .tmp/s1/results-mellum-s42-v8-think32k.jsonl
#    the v11.1 repair rule and the reading list, on stored answers (no model call)
python -I .tmp/s1/replay_v111.py .tmp/s1/gold-sol.jsonl v11s43=.tmp/s1/results-mellum-v11-s43.jsonl v11s44=.tmp/s1/results-mellum-v11-s44.jsonl
#    the per-unit decision table across passes
python -I .tmp/s1/moves_table.py .tmp/s1/gold-sol.jsonl PASS=.tmp/s1/results-mellum-v11-s43.jsonl PASS=.tmp/s1/results-mellum-v11-s44.jsonl
# 5. out of sample: a corpus from a repo the calibration never read, gold written blind, same passes
python -I myia_vllm/scripts/testing/s1_stagnation.py collect --repo jsboige/roo-extensions --numbers <n,n,...> --out .tmp/s1/units-oos.jsonl
python -I .tmp/s1/dump_readable.py .tmp/s1/units-oos12.jsonl .tmp/s1/oos-dump 2026-12-07T13:45:00Z   # then the reader writes gold-oos.jsonl
python -I .tmp/s1/gold_check.py .tmp/s1/units-oos12.jsonl .tmp/s1/gold-oos.jsonl
bash .tmp/s1/passes_oos.sh
python -I myia_vllm/scripts/testing/s1_stagnation.py score .tmp/s1/results-mellum-oos-s43.jsonl --gold .tmp/s1/gold-oos.jsonl
# 5. tests (no model, no network)
python -m pytest myia_vllm/scripts/testing/test_s1_stagnation.py -q
```

## v12: the gate learns this repo's phrasings; the two missing classes are the model's, not the vocabulary (2026-12-07)

Reading the four threads the gate over-fired on gave the marker three phrasings it did not know, and one it should never have read as a pause:

- **A condition the thread says is met closes its pause.** `#1997` writes « la pause du 21/11 a atteint sa condition de reprise il y a 8 jours » and `#2245` « a sa condition de reprise atteinte »; the gate only accepted a *passed deadline*, so both were withheld while the gold said `relancer`. The sentence now closes the pause on its own (negation guarded: « n'est pas encore atteinte » does not close).
- **A bare French day/month is read against the clock.** `#4565` writes « pause datée jusqu'au 07/12 02:10Z »; the date regex required a year, so the deadline of the day was invisible. A bare `dd/mm` now takes the year that keeps it in the past, and a deadline of today at 02:10Z is past at 13:45Z while 23:00Z is not.
- **A pause one only proposes to write later is not a pause.** `#2404` writes « Si la session glisse encore : je poserai une pause datée… » and the marker read it as a declared pause; a sentence whose pause is proposed (`je poserai`, `je consignerai`, `au prochain cycle`) is no longer a resume signal for the gate.

Read back on the same 12 units (this corpus is now **in sample** — it has been read, so it can no longer validate anything): the gate stops withholding **three right relances** (`#1997`, `#2245`, `#4565`), still holds `#4830` (a declared, undated pause that the gold calls `pause`), and still lets `#5041` through — that unit names **no** resume marker at all, so the gate never had a hold on it: the wrong relance there was the model's choice, not the gate's miss.

**What the gate cannot fix, and the reason the next iteration is prompt-side**: `registre` is in the allowed vocabulary on four of these units and `session_deep` on all twelve, and the model picks neither in 24 answers. The vocabulary is not the blocker; the contract's two definitions are not read. The next candidate shows the sentence that names a user wait (as v11 shows the resume signals) and makes the relance count decisive in the head, not only in a tie-break paragraph. Then a **new** blind corpus, from a repository this record has not touched.

Tests: `46 passed`, each of the three phrasings played both ways.

## v13 on a blind corpus of 24: the loss is localised on the pause marker, and the harness loses to "always relance" (2026-12-07)

Three changes were made before any new measurement, each with its own measurement:

- **v13a (`c6cfbcd664`)** — the relance marker reads the form the fleet actually writes: `[RELANCE] #NNNN`, `[INFO] #NNNN - relance`, `relance(n)t`, `relançons`, `#NNNN - relance`, with markdown decoration and a leading `[TAG]` that is not the relance tolerated. **Four of the twelve** out-of-sample threads gained a relance count.
- **v13b (`f85a510da0`)** — the head of the body is a strict prefix: a short closing passage could enter after a gap and take the room the end of the thread needed. Measured on 68 units × 2 budgets: **15 prompts in 68 change at the production budget (24 000), 37 in 68 at 8 000**. Committed separately so its effect is attributable.
- **v13c (`b2ba64d728`)** — the tie-break now reaches `registre` (branch 1: a thread that already puts a choice before the user, with no passage answering it) and the head carries a `Choix mis au user [pid]` line from `ASK_USER_FORM`. Before: `registre` was admissible on 4 of 12 threads and chosen on 0. The marker also fires on #2566, #4565 (gold `relancer`) and #4830 (gold `pause`), but `registre` is not admissible on those three, so it cannot produce a wrong `registre` there.

### The corpus: a census, not a sample

**BL-24** is every open artifact of `jsboige/roo-extensions` dormant at 2026-12-07T18:30Z that this lane had **never read** (15 never collected, 10 unread spares), minus one unit (#5133) that became active at 17:28Z and is therefore `RAS`. 24 readable units, **1 230 comments**, 6 threads over 100 comments; dumps frozen under `.tmp/s1/bl-dump/` (2.29 MB) before any model call.

The gold was written **before any answer existed**, by 11 independent readers (`sol`, GPT-6.2 via claudish), each given only its dump files and **the same rule text as the first out-of-sample gold**, with a self-check that every quote appears verbatim in the dump. Merged: **relancer 16, pause 6, registre 2, session_deep 0**; confidence high 15 / medium 6 / low 3; the mechanical verification against the frozen source (not against the producer) returns **24/24 quotes verbatim, 0 problem**.

### The six passes (all on the local Mellum, 4 workers)

Sampled point = temperature 0.6, seed 43, 32 768 max tokens; greedy = temperature 0, seed 42, 16 384. One pass never overwrites another; `score` compares against the gold only.

| pass | agreement (24) | delivered, agreement | evidence on the gold passage | relance delivered on a gold pause/RAS |
|---|---|---|---|---|
| v12 s43 | 14 = 58.3 % | 13, 7 = 53.8 % | 0/13 | 2 (#1357, #4981) |
| v13c s43 | 12 = 50.0 % | 14, 7 = 50.0 % | 1/14 | 1 (#4981) |
| v13a s43 | 14 = 58.3 % | 19, 11 = 57.9 % | 4/19 | 1 (#1357) |
| v13b s43 | 13 = 54.2 % | 16, 10 = 62.5 % | 3/16 | **0** |
| v12 greedy | 12 = 50.0 % | 16, 8 = 50.0 % | 0/16 | 2 (#1357, #4981) |
| v13c greedy | 14 = 58.3 % | 15, 9 = 60.0 % | 1/15 | 2 (#2406, #4149) |

Evidence is counted on the delivered units (the stricter column); read as a list of the drafts whose form is set aside, the best is v13a at 6/22 = 27.3 %.

**The constant-relancer baseline is 16/24 = 66.7 %, and every pass is below it.** Against the three stated gates: gate 1 (no relance on a gold pause or RAS) is met only by v13b, and only because it holds relances; gate 2 (agreement ≥ 80 %) and gate 3 (evidence ≥ 50 %) fail everywhere. **S1 is not bound; the 85.2 % in-sample figure does not carry over, and this corpus is larger and independently labelled than the first out-of-sample one.**

### Where the loss sits

Two cuts, both mechanical:

- **By thread size.** Small threads (≤ 20 comments, 10 units: 8 relancer, 1 registre, 1 pause): **60 to 90 %** agreement (v12-s43, v13b-s43 and v13c-greedy at 9/10) with **0 relance delivered on a pause in all six passes**. Large threads (> 20 comments, 14 units: 8 relancer, 5 pause, 1 registre): **28.6 to 50 %**, i.e. below the 57.1 % a constant relancer would score there. On short threads the harness earns its place; on long ones it does worse than the trivial rule, and the next section says why.
- **By pause-marker exposure** (`Signal de pause [pid]` lines in the head, computed offline on the prompt the passes actually saw). The 8 units exposed to at least one marker: agreement **1 to 3 out of 8**, and the arms answer `pause` 3 to 6 times out of 8. The 16 units with no marker: agreement **10 to 12 out of 16 (62.5 to 75 %)** — at the 75 % the constant relancer scores on that subset.

The exposing text is not always a pause. On the four exposed units the gold calls `relancer`, the head showed:

- `#3476` — « (a) une date de livraison …, ou (b) **une pause explicite**, avec son motif et sa condition de reprise »: a **demand addressed to another lane**, repeated at C100. All six arms but one answer `pause`.
- `#2191` — « (c) pause datée, avec sa condition de reprise »: an **option offered** inside a closed-form question. Five of six answer `pause`.
- `#3188` — here the pause **is** asserted (`Pause explicite jusqu'au 07/01/2027`, then `Pause explicite de la lane web2`, resume condition = a user answer to RX184). The arms split 3 `pause` / 3 `relancer`; **the gold's `relancer` is arguable** and is recorded as label noise, not as a model error.
- `#4816` — a hand-off to `myia-po-2028:claudish` with a proposed next step; the gold calls the relance due.

So `RESUME_MARK` conflates three things — a pause **in effect**, a pause **offered as an option**, and a **request that someone write** a pause — and the head then asserts « Signal de pause » for all three. The marker does not even help where the pause is real: on `#4149`, `#3412`, `#2406` and `#5124` (gold `pause`, exposed) the arms mostly answer `relancer`. It is noise in both directions, and its density grows with thread length, which is why the loss is concentrated on long threads.

One gain is real: `registre` is now chosen (`#5057`, 4 of 6 arms, gold `registre`), where it was never chosen before; `session_deep` remains chosen 0 times in 24 units, and the gold contains none, so nothing validates it.

### Next candidate (stated, not measured)

v14 changes the **selection and the wording** of the pause signals, not the vocabulary: a signal is shown only when the sentence states a pause **in effect** (first person or a dated state), never when it offers one as an option (`(b)`, `(c)`, `ou`) or asks another lane to record one (`consigner`, `je te demande`); and each signal is shown with its **position and age** (`C119 of 134, 2 j`) so the model can weigh the latest state rather than the first match. Replayed on BL it will be **in sample** — the next validation needs a third blind corpus, from a third repository or from artifacts created after this record.

Tests: `48 passed` (47 on the staged state of v13b alone), including the fleet's relance forms, the prefix rule and the `registre` branch read both ways.

## v14: the model reads the end of the thread and a rule decides (2026-12-07)

**The candidate stated at the end of the v13 section was not run.** Two measurements made on BL before any new model call changed the diagnosis:

1. **The marker the head asserts is noisy and incomplete.** `open_pause` — the read of a pause *in effect*: a marked sentence, not hypothetical, not closed as expired or met — opens on **7 of 24** units: gold `relancer` on 4 (#3188, #2191, #3476, #4816), `pause` on 3 (#3412, #2406, #5124). It **misses 3 of the 6 gold pauses**: #4149 (4 marks, all read as expired or met), #1357 and #4981 (no mark). Selecting or rewording signals could act on 7 units at most, and would still show none on three real pauses.
2. **The gold reads the latest state of the thread.** The last comment of all 24 units read beside the gold: in **22** the decision follows from it — an unanswered demand (`relancer`), a named obstacle, a statu quo or a dated wait (`pause`), a decision handed back to the user (`registre`). Exceptions: #2406 (gold `pause`, low confidence, arguable) and #5057 (gold `registre`, read from an unchecked box of the body, not from the last comment).

So v14 changes what the producer is asked, not the signals. It reads **the end of the thread only** (the last 8 000 characters of passages, 2 to 8 comments, the last message whole; about 3.5 K prompt tokens per call instead of 17 K) and names the state: `end` ∈ {demande, attente, reponse}, `who` the thread waits for, the `date` the last message fixes, the resume `condition`, 1 to 3 `evidence_ids`. **The decision is a rule over that answer**: `reponse` → `relancer`; a wait for the user → `registre` where admissible, else `pause`; `attente` → `pause`, or `relancer` when the date has passed; `demande` → `relancer`, or `session_deep` when relances already end the thread. Proof, repair ask, record and scorer are those of `s1_stagnation.py`.

### v14-x on BL-24 (in sample: the design is derived from this corpus)

| pass | agreement (24) | delivered, agreement on delivered | evidence on the gold passage | relance delivered on a gold pause/RAS |
|---|---|---|---|---|
| v14-x s43 | 15 = 62.5 % | 16, 11 = 68.8 % | 5/16 | 1 (#4981) |
| v14-x greedy | **18 = 75.0 %** | 12, 10 = 83.3 % | 4/12 | **0** |
| v14-x greedy seed 44 | 17 = 70.8 % | 16, 13 = 81.2 % | 2/16 | **0** |

The baseline (always relance) is 16/24 = 66.7 %; the best v13 pass is 14/24. Repeating the same greedy arm at
another seed loses one unit: #2190 and #5098 turn into a `pause` delivered (gold `relancer`), and #4981 and #5057
are held by the form check. One greedy pass above the baseline is not a fixed point, as in v9 and v10.

- **Gold pauses**: greedy gets **5 of 6** right, and **4 of the 5 long ones that every v13 arm answered `relancer`** (#4149, #3412, #1357, #2406). The fifth, #4981, is still answered `relancer`.
- **Confusions, greedy**: `relancer` → `pause` 3 (#5139, #5140, #5141), `relancer` → `registre` 1 (#2450), `pause` → `relancer` 1 (#4981), `registre` → `relancer` 1 (#5057).
- **Gates**: gate 1 is met by greedy only (s43 delivers one relance on the gold pause #4981). Gate 2 fails: 75.0 % against 80 %. Gate 3 fails: 33.3 % against 50 %.
- **Operating point**: 75.0 % greedy, 62.5 % at the protocol's sampled point. One greedy pass above the baseline is not a fixed point (the v9 and v10 lesson).
- **Cost**: 12 min per pass with 4 workers; 3.5 K prompt tokens per call; 8.2 K (greedy) and 8.9 K (s43) completion tokens per unit with thinking; the slowest call 219 s (greedy) and 331 s (s43).

**A defect of the experiment runner is disclosed.** A conditional written inside a `return` parsed as a 3-tuple, and the record formatting raised `TypeError`: three answers were lost in the live run (s43: #1357, #5085; greedy: #5085). The runner is fixed; the three were replayed **offline from the stored raw text, with no model call**, and flagged `error_repaired` in the result files. Agreement before the replay: 14 and 17.

### What the six greedy errors are

- **`who = user` on four demands that are not to the user.** #2450: the demand goes to Maintenance and a user decision is mentioned for later → `registre` delivered instead of `relancer`. #5139: proposals « si retenu » submitted to the owner lane → read as a wait for the user → `pause`. #5140 and #5141: a bot asks the repo maintainers to add labels → `user`; `registre` is not admissible there → `pause`.
- **`reponse` on a statu quo.** #4981 (« [DÉCISION] … (c) statu quo ») → `relancer` on a gold pause. The form check held it.
- **A `registre` read from the body.** #5057: the last comment is a census; nothing in the end of the thread shows the unchecked « User decision » box.

Two fields did not earn their place:

- **`asked_user`** answered « oui » on 3 units, none with a user decision (#2450, #5140, #5141), and « non » on the one gold `registre` that needed it (#5057). #4150 (gold `registre`) reaches `registre` through `who = user`, not through it.
- **The copied `date`** is the date of a state line (#3188: `2026-12-05`) or of a report (#5085: `2026-12-06`), and a past date ends a wait. On #5085 the `relancer` that followed is right by accident; on #1357 (s43) it turned a gold pause into a `relancer`, which the form check held.

### Gate 3, read two ways

The gold passage was **in view** for 12 of 12 delivered greedy units (14 of 16 for s43) and cited on 4 (5). Read the other way round — the cited passage lies inside the gold quote — it is 5 (7): #2190 and #3188 gain, because the model cites the « GO » line and the gold quote spans two passages. So the gate as coded under-counts by two here, **and it fails even read this way: 41.7 % and 43.8 %.** The gate stays as coded.

The 8 greedy misses: 3 cite the latest restatement of a pause instead of its declaration (#1357 `C80` against `C79.11`, #2406 `C38` against `C35.3`, #3412 `C88` against `C87.3`), 2 the decision instead of the demand or the reverse (#1666, #2450), 1 the head of the message that carries the demand (#3476), 2 the neighbouring line (#2190, #3188).

### Two signals measured and not taken (no model call)

- **An unchecked box of the body that puts a decision on the user.** The strict read fires on 2 of 59 gold units across the three corpora: #5057 (gold `registre`) and #4737 (gold `pause`). It finds 1 of the 5 gold `registre`. Too little to decide by, too little to measure a prompt line on. The loose read (any unchecked box naming the user) fires on 5 units and is right on 1.
- **A deadline read in the last message.** A deadline phrase introducing a date in the thread's last message, with every such date behind us, is true on #3476 only (gold `relancer`) and on no gold pause. Measured before arm y uses it.

### v14-y: the `who` definition and the deadline, measured on BL-24 (in sample)

Arm y keeps the same view of the thread and the same rule, and changes the state the producer names:

- `who = user` only for a decision asked to the human owner of the fleet. A demand made to a lane, even of another seat, to the coordinator, to the owner of a script, or by a bot to the repo maintainers is `us`. A user decision only envisaged for later does not make the message a demand to the user.
- `attente` also names a statu quo (« no gesture until an event returns »), and a submitted proposal is a `demande`.
- `asked_user` is dropped (it had answered « oui » on 3 units, none of them a user decision, and « non » on the one gold `registre` that needed it). The `registre` answer now comes from `who = user` alone, where admissible.
- **The copied date no longer ends a wait.** Only a deadline phrase introducing a date in the thread's last message, with every such date behind us, does — read in the thread, not in a date the model picked.
- The evidence guidance is per state: the passage that formulates the demand, the one that poses the pause or the resume condition, the result.

| pass | agreement (24) | delivered, agreement on delivered | evidence on the gold passage | relance delivered on a gold pause/RAS | held, of them right |
|---|---|---|---|---|---|
| v14-x greedy | 18 = 75.0 % | 12, 10 = 83.3 % | 4/12 | 0 | 12, 8 |
| v14-x greedy seed 44 | 17 = 70.8 % | 16, 13 = 81.2 % | 2/16 | 0 | 8, 4 |
| v14-y greedy | **18 = 75.0 %** | 20, 15 = 75.0 % | 4/20 | **0** | 4, 3 |
| v14-y greedy seed 44 | 18 = 75.0 % | 20, 16 = 80.0 % | 5/20 | 0 | 4, 2 |
| v14-y s43 | 17 = 70.8 % | 20, 14 = 70.0 % | 2/20 | **1 (#4981)** | 4, 3 |
| v14-y s44 | 18 = 75.0 % | 18, 13 = 72.2 % | 4/18 | **1 (#4981)** | 6, 3 |
| v14-y without thinking (40 s) | 18 = 75.0 % | 5, 5 = 100 % | 3/5 | 0 | 19, 13 |

Agreement does not move against x (75.0 % against 75.0 % and 70.8 %); **coverage does**: 20 units delivered instead of 12, because the answers pass the form checks more often (4 held instead of 12). Gate 2 still fails (75.0 % against 80 %) and gate 3 fails harder on the delivered set (20–25 % against 50 %). Gate 1 holds on both greedy passes, not on the two sampled ones (#4981 both times).

Where y's errors sit:

- **Fixed**: #5140 and #5141 (a bot asking the maintainers for labels) become a demand to `us` → `relancer`; #2190 no longer ends a wait on a state-line date in the two greedy passes; #5016 and #5141 read `demande` instead of `attente`.
- **Lost**: #4150 (gold `registre`), right in x greedy only, is read `reponse` or `attente other` here.
- **Unchanged on all six x/y passes**: #2450 (`who = user` still, a user decision mentioned for later) → `registre` against gold `relancer`; #4981 (`reponse` on a statu quo) → `relancer` against gold `pause`, held or delivered depending on the draft; #5057 (`reponse` on a census, the `registre` lives in an unchecked box of the body) → `relancer`.
- **`attente` read where the gold says `relancer`** is the remaining class z addresses: #5098 in 4 of 6 passes, #5139 in 5 of 6, #2190 and #5016 and #5085 once each.

**The form gate's cost is now measurable, and it is large.** Across the six x/y passes, 4 to 12 units of 24 are held, and **most of the held drafts were right**: 8 of 12, 4 of 8, 4 of 8, 3 of 4, 2 of 4, 3 of 4. The blocking check is almost always `ask_closed_form` (the draft relance must carry a closed-form question), then `carries_something_new`. The gate therefore does not buy accuracy — agreement on delivered is 70 to 83 %, against 62.5 to 75 % on all units — it buys coverage loss; and on the sampled passes it is also what keeps a wrong relance on a gold pause from being sent. Deciding between « delivered relance » and « reading list » is a separate choice; the bar is stated on delivered triages and is not re-read here.

Drift per unit across the six passes: #4981, #5057 and #2450 are wrong in **6 of 6**; #5139 in 5; #5098 and #4150 in 4; #2190, #5140, #5141 in 2; #1357, #5016, #5085 in 1. The residual error is therefore not mainly pass-to-pass noise: three units are systematically misread, and four flip.

**Thinking off is not an operating point for delivery, but it is not a bad reader.** Without thinking (budget 4 096), the pass takes **40 s instead of 10–13 min** (12 s slowest call against 184–330 s), at the same agreement of 75.0 % — and its errors move: it reads `registre` on 5 units, 3 of them gold `relancer`. **0 error, all 24 answers parse** (7 809 output tokens for the whole pass, against 165–210 K with thinking; 20 repair asks, none of which changes a decision). Only 5 units pass the form checks, all 5 right, evidence 3/5; the other 19 are held on `ask_closed_form` in 18 cases, and **13 of those 19 drafts were right**. So the reading does not collapse without thinking; the deliverable form does. A cheap first pass whose output is a reading list, not a sender, is a candidate shape — measured as such, not adopted here.

**Runner instrument note.** `end_run.py` returns `s1.report(records)`, which is 1 whenever any unit is held by a form check — so every battery pass logs `run exit=1` with all 24 answers written and 0 error. It is a coverage report, not a crash; the battery scripts read the result files, not that exit code.

**A vote over the four greedy passes buys nothing (offline, no model call).** Majority vote over x-42, x-44, y-42, y-44: **17/24 = 70.8 %**, below a single greedy pass. The four passes are unanimous on 18 units, right on 15, and **the three unanimously wrong units are exactly the systematic ones** (#2450, #4981, #5057). The 6 split units are #2190, #4150, #5098, #5139, #5140, #5141 — four of them gold `relancer` answered `pause` in 2 or 3 passes. So consensus still is not a signal of correctness (the v11 lesson), and the only useful shape for a verifier remains a **router**: asked on the 6 split units instead of 24.

### Arm z, stated and frozen before the third corpus (smoke only at this point)

Arm z changes **three prompt lines only** — same schema as y, same rule, same view of the thread:

- `attente` = the last message **declares or maintains an explicit pause, named as such in the thread** (dated or explicit pause, « en attente jusqu'à », a decided statu quo, a suspension), with its reason and its resume condition or date.
- A thread that waits for a lane's, an owner's or a maintainer's answer is **not** a pause: it is a demand without an answer, and the relance is the comment the lane owes.
- A dated state that **maintains a pause already declared** in the thread is an `attente` even when other points of the issue stay open; a dated state that gives a lane a GO is a `demande`.

Smoke on two units (23:00Z, 2 workers): #4149 (gold `pause`) → `pause` delivered, #5139 (gold `relancer`, read `attente` by y in 5 of 6 passes) → `demande us` → `relancer` delivered. Both right. A 2-unit smoke proves the runner works, nothing about the arm; the two full greedy passes on BL-24 are in the queued battery.

## C3: the third blind corpus (design and gold, frozen before any model call on it)

The first two corpora are the 43 calibration units (`jsboige/vllm`, `vllm-project/vllm`) and the 12-unit out-of-sample probe (`jsboige/roo-extensions`, where v11.1 lost every gate). BL-24 is in sample for v14. C3 is a repository this record had never read: **`jsboige/Maintenance`**.

- **Census** (22:36Z): 268 open artifacts, **250 dormant** (updated ≤ 2026-12-05T22:30Z) = 240 issues + 10 PRs. Comment histogram: 0–9 comments 216 (61 with none), 10–19: 28, 20–29: 4, 30s: 1, 50s: 1.
- **Stratified seeded sample, stated before collecting**: stratum A (≤ 9 comments) 16 units, stratum B (≥ 10) 8 units, seed 20261207, per-stratum sort by number. Frozen: **24 units, 210 comments, 0 reviews**, dumps 498 KB. A: 13, 49, 51, 61, 77, 79, 86, 210, 221, 237, 429, 437, 463, 482, 532, 547. B: 6, 26, 40, 60, 66, 75, 93, 100.
- **Gold written blind by four independent `sol` readers** (57–105 s each), given only the dumped threads and the rule text — no harness, no answers (none existed), no record. Verified mechanically against the frozen source: **24/24 quotes verbatim, 0 problem**, ids complete, vocabularies in range. Decisions: **relancer 20, pause 2 (#40, #61), registre 2 (#51, #79)**; confidence high 15 / medium 2 / **low 7**. By stratum: A relancer 13, registre 2, pause 1; B relancer 7, pause 1.
- **Disclosure**: the fourth reader's brief carried one extra sentence restating the rule for 0-comment artifacts (the body is the whole thread); the other three did not.
- **The constant-« relancer » baseline on C3 is 20/24 = 83.3 %** — above the 80 % agreement bar. So gate 2 alone cannot distinguish a harness from the trivial rule there; the informative measures are gate 1 on the four non-`relancer` units (#40, #61, #51, #79), agreement against 83.3 %, and the per-stratum split (A is 81 % trivially right; B is where a reader earns something).
- **Protocol**: freeze z on BL first, then run X, Y, Z on C3 in greedy once each (`--now 2026-12-07T22:30:00Z`, one repair ask, 4 workers), then Y and Z sampled at s43. Look at C3 per-unit results only once the three greedy passes are run.

### State

**S1 is not bound.** One greedy pass is above the baseline and below the 80 % and 50 % bars, on the corpus this design was derived from. **BL-24 is in sample from here**; a third blind corpus is required before any deliverability claim.

Reproduction: the runner is kept beside this record, `end_run.py` (arm `x`):

```bash
python -I myia_vllm/_iteration_log/harness_s1_po2026/end_run.py myia_vllm/scripts/testing/s1_stagnation.py \
    run <units.jsonl> --arm x --base-url <url> --model <served-name> --env-file <env> --env-name <VAR> \
    --now 2026-12-07T18:30:00Z --repairs 1 --thinking --max-tokens 16384 --temperature 0 --seed 42 \
    --workers 4 --out <results.jsonl>
python -I myia_vllm/_iteration_log/harness_s1_po2026/end_run.py myia_vllm/scripts/testing/s1_stagnation.py \
    score <results.jsonl> --gold <gold.jsonl>
```

No test covers this runner: it is an experiment, kept so that the measurements can be replayed. It moves into `s1_stagnation.py`, with tests, only if it wins out of sample. The file also carries arm `y`, whose measurements are above.

## 2026-12-08 00:00→01:3xZ — arm z passes the three bars once out of sample and fails them in sample; the runner crashed on 4 C3 units; a host restart voided the first C3 battery

**Arm z, BL-24, two greedy seeds (in sample).** The z wording ("an `attente` is an explicit pause named in the thread") was meant to stop the model from relancing a paused thread. Measured: **18/24 = 75.0 %** (seed 42) and **19/24 = 79.2 %** (seed 44) against the 66.7 % constant-`relancer` baseline, **0 errors**, 17 and 20 units proving on the first pass. But **five of the six non-`relancer` units are relanced in both passes** (`#1357`, `#2406`, `#4150`, `#4981`, `#5057`) — one more than v14-y, whose two sampled points leaked exactly one (`#4981`). So the explicit-pause wording, which reads strictly better than v14-y in aggregate, **buys its points on units that are not pauses**: the bar "0 relance on a pause" fails, and z is not bound either. The three systematic errors (`#2450`, `#4981`, `#5057`) are the same ones as in every previous pass.

**Runner defect, fixed before any C3 number may be read.** The experiment copy of `build_prompt` assumed every kept passage belongs to a comment (`group = pid.split(".")[0]`, then `int(group[1:])`), while `latest()` also keeps the title (`T`) and the body (`B`). Any artifact whose kept set holds a T/B passage raised `ValueError: invalid literal for int() with base 10: ''` **before the call**: 4 of the 24 C3 units (`#237`, `#429`, `#463`, `#547`) failed this way in every pass. `s1_stagnation.py:376` already had the guard; only the experiment copies were stale, which is why no test caught it. The runner now carries that guard verbatim (C/R/T/B), no prompt line moves; smoke on the four units: **0 error**, 4 decisions.

**The first C3 battery is void — a host restart, not the harness.** At **23:48:15Z** the Mellum API server logged a clean shutdown (`launcher.py:100 [shutdown] API server: shutdown triggered`, `mode=abort timeout=0s`) while four requests were running; Docker restarted the container (`RestartCount=1`, `ExitCode=0`, `OOMKilled=false`, `StartedAt` 23:49:11Z). `claudish-proxy` restarted at **23:48:54Z** in the same event ⇒ this is a host-level Docker/WSL restart on po-2026, not an action of this lane and not an OOM. Consequence: passes `c3-y-greedy`, `c3-z-greedy`, `c3-y-s43` and `c3-z-s43` died on `URLError [WinError 10061]` / `RemoteDisconnected`, and `c3-x-greedy` had already lost 4 units to the runner defect. **No C3 number from that battery is reportable.** Service recovered by itself (restart policy), healthy at 00:00Z.

**Re-run and disclosure.** The three greedy passes and the two sampled ones were relaunched at 00:06:54Z with the fixed runner, the frozen prompts and the same protocol; they finished at 01:21:55Z, 1 error in 120 unit-passes (`#40`, arm x: `no JSON object in the answer`). During the diagnosis the aggregate counters of the first battery were read (X: 4 errors; Y/Z: 24 errors, zero tokens) — no prompt or rule line was changed from them. One more disclosure, by the file clock: the arm z prompt was finalised at **22:50:49Z**, fourteen minutes **after** `gold-c3.jsonl` was written (22:36:45Z), in the same session. Its design note cites BL threads only (`#5098`, `#5139`); the `run` sub-command never opens a gold file and the frozen units carry no decision field. What the session did know is the gold's **distribution** (20 / 2 / 2), which is also the corpus's base rate — and that is the prior arm z follows.

### C3 read out — arm z passes the three bars once, out of sample, and the corpus cannot carry the claim

| pass | agreement | baseline 83.3 % | delivered | proof | false relances | stratum A (16) | stratum B (8) |
|---|---|---|---|---|---|---|---|
| x greedy | 14/24 = 58.3 % | −25.0 | 23 | 15/24 = 62.5 % | **0** | 11 | 3 |
| y greedy | 18/24 = 75.0 % | −8.3 | 24 | 18/24 = 75.0 % | **0** | 10 | 8 |
| **z greedy** | **24/24 = 100.0 %** | **+16.7** | 24 | 16/24 = 66.7 % | **0** | 16 | 8 |
| y s43 | 17/24 = 70.8 % | −12.5 | 24 | 18/24 = 75.0 % | **0** | 12 | 5 |
| z s43 | 23/24 = 95.8 % | +12.5 | 24 | 20/24 = 83.3 % | **1** (`#79`) | 15 | 8 |

- **Corrected in the C4 read out (next section): this pass clears bars 1 and 2 on C3, not bar 3.** It was first written here as "the first pass of this record to clear all three pre-registered bars out of sample", with bar 3 read on the share of triages delivered (16/24). Bar 3 as pre-registered is the evidence on the gold passage **among delivered triages**: on C3 that is **2/16 = 12.5 %** for this pass, and 3/15, 7/18, 5/18 and 7/20 for the others. In the table above, the column headed `delivered` is the reading list; the triages delivered with their proof held are 15, 18, 16, 18 and 20. Decisions `relancer` 20 / `pause` 2 / `registre` 2 — the gold's own distribution, unit for unit.
- **What the corpus can and cannot separate.** It holds **four** non-`relancer` units. Three of them (`#40` pause, `#61` pause, `#51` registre) are found by **every pass that returned an answer for them** (`#40` errored at parse in arm x). The fourth (`#79`, registre, gold confidence *low*) takes **three different answers across five passes** (`pause`, `registre`, `relancer`): it is noise, not signal. So C3 separates exactly one thing — an arm that **over-pauses** (x: 9 false pauses, y: 5 to 7) from one that does not (z: 0) — and says nothing about whether z can tell a real pause from an offered one.
- **The same arm, the same night, on BL-24**: 18/24 and 19/24, **five false relances out of six** non-`relancer` units in both passes. **Pooled over the two corpora (48 units, seed 42): 42/48 = 87.5 % against a 75.0 % baseline, and 5 false relances on 10 non-`relancer` units.** The pooled gate 1 fails.
- **The two weaknesses are opposite and follow the base rate.** x and y buy their « 0 false relance » by pausing active threads (58 % and 75 %, both **under** a constant `relancer`). z never pauses an active thread and relances paused ones. On a corpus that is 83 % `relancer` (Maintenance) z's prior is right 83 % of the time before it reads anything; on one that is 67 % (roo-extensions) it is wrong a third of the time. An arm tuned to say `relancer` unless a pause is named will look excellent on Maintenance for a reason that has nothing to do with reading.
- **Sampling changes one unit**: z sampled loses `#79` (a relance on a gold `registre`) and gains proof (83.3 % against 66.7 %). Greedy is not « better » here; one low-confidence unit moved.

**State: S1 is still not bound.** One out-of-sample pass on a corpus whose base rate already gives 83.3 %, from an arm that fails the same gate in sample on another corpus, is not a deliverability claim — it is the first measurement that says which corpus could settle the question. **Next, pre-registered before any collection:** a fourth blind corpus with **at least 25 % non-`relancer` units** and pauses that are *in force* mixed with pauses *offered as an option* — the distinction BL-24 showed arm z cannot make. On such a corpus the baseline is ≤ 75 % and gate 1 has something to count.

## C4: the fourth blind corpus — built so that bar 1 has something to count (design, gold and draw frozen before any model call on it)

A blind draw cannot promise a base rate, so the rate is **constructed**: a pool is drawn blind, golded by readers who have seen no harness, and the corpus is then drawn **from the gold** — every non-`relancer` unit, completed to 24. The harness never reads a gold file. Consequence, written before collecting: **an agreement figure on C4 is a test, not an estimate of the field rate**; field-rate figures come from BL-24 and C3.

- **Repository, by a rule stated before collecting**: among the repositories this record had never read, the one holding the most open dormant artifacts authored by the account (`is:open author:jsboige updated:<2026-12-06`, one search per repository): **`jsboige/CoursIA`, 107** (livresagites 33, claudish 27, nanoclaw 12, hermes-agent 6, the others ≤ 2; one repository cannot be searched).
- **Frame**: 107 artifacts (106 issues, 1 PR), updated 2026-12-01T02:45:36Z → 2026-12-05T23:28:29Z; 100 have no comment, 6 one, 1 two.
- **Proxy P** (a regex on title + body for pause and arbitration wording) was meant to enrich the pool. Measured first on the two golded corpora — BL-24: P present 14 → 5 non-`relancer` (35.7 %), absent 10 → 3 (30.0 %); C3: 7 → 2 (28.6 %), 17 → 2 (11.8 %). **Weak**, so the draw was not built on it: a first draft (12 + 12 on P) was dropped before any collection.
- **Pool** (pre-registration finalised 01:57:24Z, pool drawn 02:00:14Z): 24 units with P and 24 without, seed 20261208, uniform in each half. The frame holds only 12 with P: all 12, the other half not increased. Frozen: 36 units, 119 comments, 0 reviews.
- **Gold**: two independent blind `sol` readings (partition A: first-fit decreasing on the dump size; partition B: dealt snake-wise over as many groups; no group identical), the C3 rule text unchanged. **36/36 quotes verbatim in each partition, 0 problem.** Agree 33, differ 3 → a third reader, majority of three: `#30042` pause, `#30451` pause, `#30486` relancer. First gold: relancer 28, pause 7, registre 1 = **8 non-`relancer`, under the 9 the pre-registration sets**.
- **Enlargement, once, as pre-registered** (drawn 02:34:56Z, frozen 02:36:16Z): 12 more with P and 12 without; the P half is exhausted (12 of 12 drawn), so 12 without P. Four readers, 12/12 verbatim in each partition, agree 11, differ 1 (`#30308`) → third reader: pause.
- **Final gold** (02:43:46Z): **48 units, relancer 38 / pause 9 / registre 1 = 10 non-`relancer` (20.8 %)**; confidence high 35 / medium 8 / low 5; ball `us` 46, `other` 1, `user` 1. By proxy half: with P, relancer 9 / pause 3 (25.0 % non-`relancer`); without, relancer 29 / pause 6 / registre 1 (20.4 %) — P's yield is weak on this pool too.
- **C4, drawn from the gold** (02:46:04Z, seed 20261208): the 10 non-`relancer` units + 14 of the 38 `relancer` → **24 units, 10 non-`relancer` = 41.7 %, constant-`relancer` baseline 58.3 %**, 83 comments (largest thread 18), 0 flagged. Bar 2 (≥ 80 %) can no longer be met by the trivial rule, and bar 1 counts ten units.
- **What the corpus holds — classified from the gold before any per-unit result was opened.** Read from each unit's one-line gold reason, not from the threads:
  - *Pause in force*, gold `pause`, 9: dated hold ×2 (`#29827`, `#30507`); blocked on a merge the thread does not establish ×4 (`#29897`, `#30139`, `#30451`, `#30622`); prerequisite still open ×2 (`#30042`, `#30147`); slot held by a party outside the fleet ×1 (`#30308`, ball `other`). The three settled by a third reading (`#30042`, `#30308`, `#30451`) are low-confidence.
  - *User decision*, gold `registre`, 1 (`#30594`).
  - *No pause stated, a condition pending*, gold `relancer`, 13: the thread records no hold, the lane asks for a confirmation, a status or a closure (`#29725`, `#29744`, `#29845`, `#29907`, `#29969`, `#30233`, `#30239`, `#30508`, `#30546`, `#30571`, `#30384`), or the resume condition is met (`#30299`, `#30689`). **This is the "pause offered as an option" side:** a harness that reads a pending condition as a pause false-pauses here. The 14th `relancer` (`#29540`): arbitrations rendered, the head of the pile to be confirmed.
  - *Wording*: **1 of the 14** gold `relancer` units carries a pause word anywhere (title, body, comments: `#29540`), against 3 of the 10 non-`relancer`. A keyword reader is not helped on this corpus, and neither is a model that keys on the word "pause".
- **Two mechanical defects in the scratch instruments, fixed before use, neither touching a reading.** The gold checker counted a unit absent from the third reading as a problem, so handing it that reading left the gold file un-rewritten (it still held the 33 agreed units); fixed at 02:43Z, before the gold was drawn from. The corpus draw keyed the gold by line instead of by id (raised before it wrote anything); fixed. No model call ran while the 33-unit file stood, and `run` never opens a gold file.
- **Disclosures.** The pre-registration was rewritten three times before any collection (the three drafts are kept in the scratch file) and its header carried an estimated time ("02:00Z"; the clock read 01:50:56Z), corrected in the file. The arms' prompts were frozen on 2026-12-07T22:50:49Z, before this corpus existed. The session knows the gold — it drew the corpus from it, as any gold-stratified design requires; the harness does not.
- **Protocol, as pre-registered.** x, y, z greedy, seed 42, `max_tokens` 16384; y, z sampled, temperature 0.6, seed 43, `max_tokens` 32768; `--repairs 1 --thinking --workers 4 --timeout 900`, `--now 2026-12-08T02:00:00Z`, runner `end_run_z.py`. Battery launched **02:46:48Z**, `/health` read before every pass. Before it, the service had been restarted by Maintenance's WSL window (02:26:39 → 02:27:15Z, 36 s, no unit of this lane in flight): a real generation was verified at 02:40:42Z (200 in 1.12 s, 38 completion tokens). **Per-unit results are opened only once the five passes are complete.**

## C4 read out (2026-12-08, battery 02:46:48→03:43:39Z, 0 error in 120 unit-passes) — no pass clears the bars on the corpus built so that bar 1 counts

The pre-registered bars, unchanged: (1) 0 delivered relance on a gold non-`relancer` unit; (2) agreement ≥ 80 %; (3) evidence on the gold passage ≥ 50 % of delivered triages.

**23 units are scored** (14 `relancer`, 9 `pause`); the `registre` unit is set apart by the scorer and read on its own below. On the same 23 units a constant `relancer` gives **14/23 = 60.9 %** (the 58.3 % written before the battery counted 24).

| pass | agreement | against 60.9 % | delivered | bar 3: evidence on the gold passage | bar 1: relances delivered on a gold `pause` | false pauses delivered |
|---|---|---|---|---|---|---|
| x greedy | 14/23 = 60.9 % | 0 | 20 | 10/20 = 50.0 %, at the bar | 3 | 4 |
| y greedy | 14/23 = 60.9 % | 0 | 14 | 5/14 = 35.7 % | 5 | 3 |
| z greedy | 15/23 = 65.2 % | +4.3 | 17 | 7/17 = 41.2 % | 4 | 2 |
| y s43 | 14/23 = 60.9 % | 0 | 14 | 6/14 = 42.9 % | 2 | 4 |
| z s43 | 18/23 = 78.3 % | +17.4 | 14 | 7/14 = 50.0 %, at the bar | 3 | 0 |

- **Bar 1 fails on the five passes**, by 2 to 5 units; **bar 2 on the five** (the best is one unit short: 19/23 = 82.6 %); **bar 3 is met, exactly at the bar, by two passes** and missed by three.
- **Stability.** 10 units are answered as the gold says by all five passes and 4 by none: three gold `pause` (`#30042`, `#30451`, `#30507`) and the `registre` unit.
- **A vote does not remove them (no model call).** 13 of the 23 units get one decision from the five passes: 10 are right, and the 3 wrong ones are those three. Same finding as the vote on BL-24: unanimity removes the units that move, not the ones every pass gets wrong.

### Pauses in force against pauses offered as an option

| pass | gold `pause` answered `pause` (of 9) | gold `relancer` with no pause stated, answered `pause` (of 13) |
|---|---|---|
| x greedy | 5 | 5 |
| y greedy | 3 | 3 |
| z greedy | 3 | 2 |
| y s43 | 5 | 5 |
| z s43 | 4 | 0 |

- **In force, by kind.** Dated hold: `#29827` 5/5, `#30507` 0/5. Suspended on a merge the thread does not establish: `#30622` 5/5, `#29897` 1/5, `#30139` 1/5, `#30451` 0/5. Prerequisite still open: `#30147` 3/5, `#30042` 0/5. Slot held outside the fleet: `#30308` 5/5.
- **False relance: 25 answers, 17 delivered.** The last comment reports a delivery and the decision follows the report: the reason says so itself — "Aucune action future n'est requise" (`#30507`, five passes), "sans nécessitant d'action supplémentaire" (`#30042`), "La lane a livré la PR #30467…" (`#30451`) — while the same comment states what the **next** step waits for (a date, the merge of another PR, a prerequisite). On `#29897` four passes answer `relancer`; three of them write that #29526 "n'est pas mergeée". Of the 8 answers not delivered, 7 were stopped by the guards on what the relance carries (closed-form question 5, something new 2) and 1 by the date format.
- **False pause: 15 answers, 13 delivered.** The thread waits for a coordinator's decision — a closure to confirm (`#29744`, `#30239`), a slot in a queue (`#30546`), an answer to a DM (`#30384`) — and the gold reads "ask for it". The model copies the wait into `condition` and answers `pause`: `#30546` is so answered by four passes, each citing the gold passage.
- **One arm, two extremes.** z sampled makes no false pause and misses five of the nine in-force pauses; z greedy makes two false pauses. On 9 or 13 units, one pass's figure moves by two on the decoding alone.

### The `registre` unit could not be answered `registre`

`registre` is admitted only when `USER_WAIT` matches the thread (`s1_stagnation.py:185`). The thread of `#30594` says "**sign-off user requis** avant merge"; the regex has no such wording, so the five answers were chosen among `relancer`, `session_deep` and `pause`, and three relances were delivered. **By the pre-registered wording ("a gold non-`relancer` unit") bar 1 counts them too: 4, 6, 5, 2, 3.** It fails either way. The admission of the third class rests on a keyword list, and the list missed the one unit of this corpus that is a user decision.

### Pooled over BL-24 + C3 + C4

| pass | corpora | agreement | relances delivered on a gold `pause` | evidence on the gold passage |
|---|---|---|---|---|
| x greedy | C3 + C4 (BL-24 has this arm at seed 44 only: 17/24) | 28/47 = 59.6 % | 3 | 13/35 = 37.1 % |
| y greedy | the three | 50/71 = 70.4 % | 5 | 16/52 = 30.8 % |
| z greedy | the three | 57/71 = 80.3 % | 6 | 13/50 = 26.0 % |
| y s43 | the three | 48/71 = 67.6 % | 3 | 13/52 = 25.0 % |
| z s43 | C3 + C4 (no BL-24 pass) | 41/47 = 87.2 % | 3 | 14/34 = 41.2 % |

On the 71 units of the three corpora a constant `relancer` gives 50/71 = 70.4 %; on the 47 of C3 + C4, 34/47 = 72.3 %. **No pass is near bar 1** (3 to 6 delivered relances on gold `pause`), **only the two z passes stand above the baseline**, and **bar 3 is the furthest**: 25 to 41 % against 50 %.

**Cost.** 56 min 51 s, 0 error, 0 refused connection on `:5027`, `finish_reason=stop` on every answer, 442,800 prompt and 910,191 completion tokens.

**Disclosures.** The classes are the ones written before any per-unit result was opened (previous section); the mechanisms were read after. Two of the three units every pass misses carry a low-confidence gold (`#30042`, `#30451`: the first reader answered `relancer`), so on those the passes side with one reader against two. `#30507` is high-confidence: the thread is a friction report whose last comment documents the hold, and every pass reads the report as closed. The base rate of C4 is constructed. The C3 read-out's bar 3 was corrected here, after this battery, from the record's own definition.

**State: S1 is not bound, after four corpora.** Nothing is delivered and nothing is planned for delivery.

**Next, stated before any call.** (a) No model call: read bar 3 two ways on the pooled passes — same sentence as the gold quote, and same comment — to learn whether 25–41 % is a search failure or a sentence-selection failure. (b) Candidate v15: the model no longer answers one four-way question; it fills two closed fields — what the last comment reports delivered, and what the **next** step waits for and on whom (nobody, a lane of the fleet, a coordinator, outside the fleet, the user, a date) — and the rule decides from the second alone. The third class is admitted on a test, not on a keyword list. C4 then becomes in sample for v15, so a fifth blind corpus is needed before any claim. (c) Decision taken by this lane and recorded here: v15 gets one pre-registered attempt on that fifth corpus; if bar 1 fails there, S1 is parked as what its evidence supports — a reading list (decision, cited passages, draft ask), never a sender.

## Bar 3 read two ways (2026-12-08, 07:4xZ, zero model call) — the published bar is not a search failure, and it is not a sentence-selection failure either

Definitions written before opening any result (`bar3-preregistration.md`, with its two amendments), scripts
`bar3.py` then `bar3b.py`, outputs `bar3.out` / `bar3b.out` / `bar3b-cases*.txt`. On the same stored passes and
the same delivered sets as the scorer, over **all** cited passages (the first run read comments only; the
reconciliation against the scorer named the two C3 units whose evidence is a body head — `Maintenance#429` B9
and `#237` B9/B10 — and the filter was corrected before any verdict was written). Three measures of how much of
the gold quote a triage's cited evidence carries:

- **C, the published bar** — longest match against the whole cited passage, normalised whitespace only.
- **P** — the same, with markdown syntax removed from **both** sides. Result: **P = C everywhere, not one
  exception.** The gap is not formatting.
- **PS** — the same against **one sentence** of the cited passage (the harness's own sentence split).

| pool (delivered triages) | C | PS |
|---|---|---|
| BL-24, 5 passes | 18/93 = 19.4 % | 13/93 = 14.0 % |
| C3, 5 passes | 24/87 = 27.6 % | 22/87 = 25.3 % |
| C4, 5 passes | 35/79 = 44.3 % | 20/79 = 25.3 % |
| x greedy, three corpora | 15/51 = 29.4 % | 11/51 = 21.6 % |
| y greedy | 16/52 = 30.8 % | 12/52 = 23.1 % |
| y s43 | 13/52 = 25.0 % | 10/52 = 19.2 % |
| z greedy | 13/50 = 26.0 % | 8/50 = 16.0 % |
| z s43 (C3 + C4) | 14/34 = 41.2 % | 12/34 = 35.3 % |
| z s44 (BL-24) | 6/20 = 30.0 % | 5/20 = 25.0 % |

The C column reproduces the published pooled table exactly (including y greedy 16/52 and y s43 13/52, which the
comment-only filter had understated by one unit each).

**What the two readings settle.** C4 is the corpus where the bar was nearest (50.0 % on two passes): there the
sentence reading collapses it to 15–40 %, and the cases read explain why — the gold quote itself runs over
**three sentences**. `#30622` (all five passes, right answer): the quoted passage carries the quote word for
word; the best single sentence reaches 0.39. `#2450` and `Maintenance#77` are the same shape (0.62 and 0.86 once
markdown is removed). **A sentence-level bar would punish the correct citation of a multi-sentence quote; it is
not a better bar.** The published comment-level bar stands, with its limit written down: it is satisfied by the
right comment even when the sentence the answer leans on is elsewhere in it.

**And the bar still fails for the reason it always failed.** Restricted to the triages whose decision is the
gold's, C4 gives C = 8/13, 3/6, 5/8, 6/11, 7/11; C3 gives 0/7, 5/13, 4/11, 2/16, 7/20; BL-24 gives 1/13,
2/15, 2/14, 3/13, 6/16. So the low figure is not "right decision, evidence nearby": most delivered triages do
not cite the passage the gold decision rests on at all. On `#2450` one pass (y s43) cited only the *follow-up*
comment ("Sans réponse au 20/12, je porte la question au registre user…") and answered `registre` where the gold
reads `relancer` — an evidence choice that is itself the decision error, not a search miss.

**Consequence for v15 (unchanged, and now grounded).** The two closed fields are the lever, not the evidence
machinery: bar 3 stays the comment-level bar, and v15 must cite the passage that carries **what the next step
waits for**, which is the field the rule will decide from. Nothing in this read changes bar 1 or bar 2, and no
model call was made for it.

## v15: two closed fields, the rule decides from the second (design before any call; smoke only)

The C4 errors are readings of the last comment, not vocabulary gaps: a false relance follows a delivery report,
and a false pause copies a wait on someone else's decision into the pause's condition. So the producer no longer
answers one four-way question. It fills two independent fields, each with its own citations:

- `reported`: what the last comment reports **delivered** (a result, a merge, a measure, a posted report, "nothing
  delivered"), with 0-2 passage ids. **Never an input to the decision** — naming the delivery is what stops the
  producer from following it.
- `next`: what the **next** step waits for and on whom, one of `nobody | lane | coordinator | outside | user |
  date | event`, plus `next_who`, `next_what` (the wait in the thread's words) and the 1-3 ids that carry it.

The rule reads `next` alone: `lane`/`coordinator`/`outside` -> `relancer` (`session_deep` after repeated unanswered
relances); `date` -> `pause` unless a deadline phrase in the last message is behind us; `event` -> `pause`; `nobody`
-> `relancer` asking in closed form whether the point is closed or its next step was dropped; `user` -> `registre`
when the class is admissible, else `pause`. **`registre` is admitted on a test, not on a keyword list**: the
`ASK_USER_FORM` marker already shown in the prompt, a user-wait wording in the thread, **or the producer's own
`next = user`** — the field decides, and the admission is recorded per unit so a wrong one is visible.

**Two view defects the smoke found, both fixed before any corpus, neither changing the rule.**

1. `latest()` cut the last message at the 8 000-character budget and could keep only a markdown heading — the first
   smoke pass cited `B14` ("## Vérification") as the carrier of the wait, because the line naming it (`B15`) sat
   just beyond the cut. The last message is now kept whole, cut at a paragraph boundary, so the wait's sentence is
   inside the prompt. Re-read on the same unit: `B15` is present and carries "prochaine passe 12:47".
2. `next_what` accepted a bare clock time ("12:47") as a resume condition. The contract now asks for a complete
   sentence — what must happen, not only when — and `resume_condition` still refuses fewer than 15 characters.

**Smoke, four already-read Maintenance units (`#237`, `#429`, `#463`, `#547`), greedy, thinking, `--repairs 1`.**
Not a corpus result; in sample by construction, and it measures the instrument, not the arm.

| pass | delivered | repairs | errors | what moved |
|---|---|---|---|---|
| before the view fixes | 3 of 4 | 2 | 0 | `#547` held on `resume_condition` (`next_what` = "12:47"); `#429` and `#547` needed a repair |
| after | **4 of 4** | **0** | 0 | `#547` reads `coordinator` — "Fusionner la PR #547 pour recharger le tick" |

`#429` and `#237` both answer `lane`/`myia-po-2026:Embeddings` — the lane that owns the compaction question; `#463`
answers `lane`/`myia-ai-01:Maintenance` with three cited passages (`B12`, `B20`, `B22`). 10 598 prompt and 33 991
completion tokens, 156 s worst call.

**State: v15 is an untested candidate on any corpus.** BL-24, C3 and C4 are in sample for it. It gets **one**
pre-registered attempt on the fifth blind corpus (`c5-preregistration.md`, written before any repository title,
body or thread was read: frame = account-owned repositories this record never named, `jsboige/livresagites` frame
counted 33, pool = 25 units by the C4 proxy rule, gold blind by two independent readers, C5 drawn from that gold).
**If bar 1 fails there, S1 is parked as a reading list — decision, cited passages, draft ask — never a sender.**

## C5: the fifth blind corpus, built and golded before any pass

`c5-preregistration.md` is committed here verbatim (sha256 `271f5d15bc95…`), written at 08:05Z before any
repository count, title, body or thread of C5 was read. The v15 smoke and its two view corrections were written
above before it.

**Frame.** Every account-owned repository this record never named (the four it has named are excluded), one
search each: `is:open author:jsboige updated:<2026-12-06`. Counts: `livresagites` **33**, `MetaGeneticSharp` 2,
`IISManagement` 1, `jsboige-mcp-servers` 1, `safari3-ia` 1, the other eight 0. `livresagites` is chosen on the
pre-registered rule (most matches).

**Pool.** 25 units: the frame holds exactly **one** artifact matching the P proxy, and 24 of the 32 without,
seed 20261208. Frozen, dumped, then briefed.

**An instrument defect caught before any reader ran.** The first brief at a 400 000-byte limit packed all 25 units
into one group, so partitions A and B were the *same* file and reader independence was nil. Re-run at 60 000:
8 + 17 and 13 + 12, "B groups identical to an A group: 0 of 2". No reader had started; the defect costs nothing
but a re-run.

**Gold, 8 blind `sol` readers, two differently composed partitions per corpus half.** The 25: 24 agreed, one
disagreement (`#155`, `registre` vs `relancer`) sent to a third reader, who answered `relancer`; majority, 2 of 3.

**Pool gold: 22 `relancer`, 2 `pause`, 1 `registre`** — 3 non-`relancer` (12 %), below the pre-registered floor of
9, so the one enlargement applies. The pre-registration asks for 24 more units; **the frame only held 8** (0 with P,
8 without), and its own rule says a smaller half gives all its units. 8 drawn, each read by two blind readers:
**8 of 8 agreed, no adjudication**, 5 `relancer`, 2 `pause`, 1 `registre`.

**Enlarged pool = the whole frame**: 33 units, gold 27 `relancer`, 4 `pause`, 2 `registre`; 6 non-`relancer`
(**18.2 %**), exactly the floor of 6, so the corpus runs.

**C5 = 24 units**: the 6 non-`relancer` + 18 `relancer` drawn from the 27, seed 20261208. Constant-`relancer`
baseline **75.0 %**; confidence 16 high, 7 medium, 1 low; `who` 22 `us`, 2 `user`.

**Disclosure, for the bars' reading**: C5's threads are **thin** — 35 comments over 24 units, largest 5, none
reaching 10. It tests the reading of a short thread's last exchange, not navigation of a long one. A bar passed
here does not transfer to long threads without a corpus that has them.

### C5 result: bar 1 fails on both passes — S1 is parked as a reading list

Two passes only, as pre-registered (`--repairs 1 --thinking --workers 4`, Mellum `po2026-mellum-awq`, no error);
results opened together. 23 of the 24 units are model-read: `#145`'s gold is `registre` and the arm's admissible
set refuses it (no registry marker, no user-wait wording, and the producer answers `next = lane`), so it is counted
outside the agreement, never as a model error.

| pass | delivered | agreement (model-read) | agreement on delivered | evidence on the gold passage | bar 1 | bar 2 | bar 3 |
|---|---|---|---|---|---|---|---|
| greedy, seed 42, 16 K | 16/23 | 17/23 = **73.9 %** | 10/16 = 62.5 % | 6/16 = **37.5 %** | **FAIL** (3) | fail | fail |
| sampled 0.6, seed 43, 32 K | 17/23 | 19/23 = **82.6 %** | 13/17 = 76.5 % | 9/17 = **52.9 %** | **FAIL** (3) | pass | pass |

**Bar 1 fails on both**: a nudge is delivered on `#114`, `#118` and `#137`, whose gold is `pause` — three of the
four pauses, in both passes. The mechanism is one and the same, and it is the mirror of the C4 error: each of the
three threads carries an **explicit pause with a resume condition** (`#118`: two steps to finish; `#137`: the
rendering to be read again; `#114`: a secure wrapper to be accepted). The producer's `next` names
**the condition's actor** — `lane` for `#114`, `user` for `#118`, `lane` in the sampled pass for `#137` — and the
rule reads an actor as an assignment. C4 copied someone else's decision into a pause's condition; v15 reads a
pause's condition as an assignment. The two fields did not remove the confusion, they moved it.

The one structural limit that remains is separate: **`registre` is admissible on a test, and the test refused
`#145`** while the gold says `registre` (both readers, one `medium`). Exclusion from the agreement is the honest
treatment — the arm was never allowed to give that answer — but it removes one of the six discriminating units.

**Baseline**: constant-`relancer` scores 75.0 % on C5. Sampled reaches 82.6 % (+7.6 pts) and 76.5 % on what it
actually delivers (+1.5 pts); greedy is **below** the trivial policy. No arm here is a triage instrument; the
sampled one is a bias toward nudging with a little reading on top.

**Decision, as pre-registered: S1 is parked as a reading list — decision, cited passages, draft ask — and is
never a sender.** No third arm is added after seeing C5, no scheduled write is turned on, and no dashboard or
GitHub message is produced by the harness. `end_run_v15.py` stays beside this record so the reading list can be
regenerated on demand.

What a future attempt would have to change, recorded and **not** tested: the pause case needs its own field — the
producer quoting the pause's resume condition verbatim, with the rule refusing any nudge while that quoted
condition is unmet — and registry admission needs a criterion that does not depend on a keyword list, since
`#145` is a user arbitration the current test does not recognise. Until such a mechanism is measured on a corpus,
S1 stays a reading list.

**2026-12-08 (measured 14:37Z) — three C5 files are removed from this record: `gold-c5.jsonl`,
`c5-v15-greedy.jsonl` and `c5-v15-sampled.jsonl`.** `jsboige/livresagites` is a private repository and this fork
is public. Those three files carried verbatim text of its issues: the blind quotes and their reasons (13 KB), and
the readers' summaries and excerpt lines (125 KB). No credential was found in them. The scores, the frame and the
per-unit verdict tables carry numbers and issue numbers only and stay. The files are kept outside the repository
(`.tmp/s1/` on the seat, sha256 equal to the removed blobs) and remain in the history of commit `3db57d8be3`:
removing them from the tip does not unpublish that history. Corpus C3 (`jsboige/Maintenance`, private too) was
never committed; its gold and units live only in `.tmp/s1/`.

## The golded corpora as a copy bench (2026-12-08)

po-2028 asked for the four gold sets as a "copy" class of task, on one condition: that the no-model baseline
"always copy the line" be computable. It is, and it is measured here. `s1_copy_bench.py` turns each golded unit
into one bench row: the passages the S1 harness shows (`shown`, the same 24 000-character room), the gold
decision, and the passage whose text carries the blind evidence quote (`gold_passage`). A reader is asked, per
unit, to copy that passage — the decision is given, so this measures extraction, not triage:

    Tu reçois le fil d'une issue, découpé en passages numérotés, et une décision déjà prise à son sujet.
    Recopie le passage qui justifie cette décision. Ne le reformule pas, ne le résume pas.
    Réponds par un seul objet JSON : {"id": "<issue>", "passage_id": "<C3>"} ou {"id": "<issue>", "text": "<texte>"}.

Verdicts, computed without a model: `exact` (the passage is named, or its text is copied word for word after
folding whitespace and typography), `partial` (one contiguous block covers at least 80 % of the gold passage
and 80 % of the answer), `wrong` / `empty`, `unavailable` (the gold passage is not among the shown ones).

**Bench**: `copy-bench-20261208.jsonl`, 96 units, 24 per corpus (BL 16/6/2 relancer/pause/registre, C3 20/2/2,
C4 14/9/1, C5 18/4/2), 22 to 67 passages shown on average, the gold passage shown in all 96. sha256
`d1109d5a2b8e…`, 1 066 329 bytes. **Not committed**: C3 and C5 come from private repositories, so the file
(1 MB of thread text) stays outside the repository and is handed to the other seats by private channel.

| reader, no model | exact | share |
|---|:--:|:--:|
| always copy the last passage shown | 24 | 25.0 % |
| always copy the head of the last comment | 9 | 9.4 % |
| always copy the head of the body | 4 | 4.2 % |
| always copy the longest passage | 3 | 3.1 % |
| a random passage | — | 4.1 % on average |

The "always copy the line" floor is therefore **24/96**; on the `relancer` class alone, 20/68 (29.4 %). A
reader below 24 shows it does not read the thread. No model was run on this bench: it is a shared instrument,
and these numbers are what any reader is compared with.

`score --answers READER.jsonl` prints one table per decision class and one line per reader (answers naming a
passage and text copies counted apart), and lists every unit that is not exact. Tests: `test_s1_copy_bench.py`
(5 cases, no model, no network).

### A reader on the copy bench — Mellum, 7/96, under the no-model floor (2026-12-08)

The bench had baselines and no reader. `copy_bench_reader.py` (4 tests) now runs one: it builds the recorded
instruction, calls any OpenAI-compatible endpoint, and writes the answers file the scorer reads. Mellum 12B
(`po2026-mellum-awq`, LAN), greedy, **thinking off**, 96 units: 95 answered, 1 no JSON
(`jsboige/Maintenance#210`), **1.5 min**, 394 839 prompt tokens + 2 890 completion tokens (≈30 tokens an answer).

| reader | pause | registre | relancer | all |
|---|:--:|:--:|:--:|:--:|
| Mellum, greedy, thinking off | 0 / 21 | 0 / 7 | 7 / 68 | **7 / 96 = 7.3 %** |
| always copy the last passage (floor) | 4 / 21 | 0 / 7 | 20 / 68 | 24 / 96 = 25.0 % |

**The reader is under the floor**: it cannot be a copy stage as instructed, and it never copies text — all 95
answers name a passage id. Two measured causes:

- **14 of 95 answers name a passage id that is not in the list shown** — the label is invented. The scorer
  counts those as `wrong`, which understates the failure mode: it is not a wrong choice, it is an answer
  outside the allowed set.
- **The picks drift to the head of the thread.** Of the 81 answers that do name a shown passage, 50 sit in the
  first 30 % of the list, while the gold passage sits at a mean relative position of **0.85** (median 0.95).
  This is the same defect S1 showed from the other side: the model reads the opening, the evidence lives at
  the end.

**Reading, and its limits.** The floor of 24/96 is a real bar and a 12B local model does not clear it on this
prompt. That does not yet make 7/96 a ceiling: the instruction ("copy the passage that justifies the decision")
leaves open *the evidence quote* versus *the passage most relevant to the decision*, and this is a single
greedy pass with thinking off. A tighter instruction — one closed field, the decision's own words — is a
separate attempt, pre-registered before it runs, and it is what a next reader comparison should use. What is
measured and does not depend on the instruction: the model produces 15 % out-of-list labels on a 22-to-67-item
list, and prefers the beginning of a thread over its end.

Records: answers and the scoring output stay outside the repository (C3 and C5 are private corpora); only the
aggregate figures above are recorded. Instrument: `myia_vllm/scripts/testing/copy_bench_reader.py`.

### The window and its reversal — the reader follows the display order, not the content (2026-12-08)

po-2028 ran three readers on this bench with our scorer (FrogNano-4B 18/96, voltron-1.1-mini 10/96, Mellum 8/96)
and proposed showing a reader only the last passages. Both tests below were **pre-registered on vllm#663 before
any model call**: the bars in comment `7524667284`, the reversal criterion in comment `7525100339`. The facts
without a model are recomputed here from the frozen file (sha256 `d1109d5a…8822`).

**Facts without a model.** The gold passage is in the last four for **63/96** units (rank from the end:
1 → 24, 2 → 18, 3 → 8, 4 → 13, further → 33). No unit has four passages or fewer. "Copy the last passage" scores
24/96 in the window as on the full thread; a random pick in the window expects 15.75 (sd 3.44).

| Setting — Mellum 12B, greedy, thinking off | pass 1 | pass 2 | prompt tokens per 96 units |
|---|:--:|:--:|:--:|
| Full thread (the run above) | 7 | — | 394 839 |
| Window of 4, thread order | 22 | 23 | 51 776 |
| Window of 4, newest first | 31 | 29 | 51 776 |

**Test 1, thread order, against the pre-registered bars.** "Useful" (≥ 29) is not reached: both passes are under
the floor of 24. "Better than chance" (≥ 23) is **INCONCLUSIVE**: 22 then 23, two units change between the passes
and one of them changes its verdict.

**Test 2, newest first, against the pre-registered criterion** — where the choices fall, over the 192 of two passes:

| Chosen passage, rank from the end | Thread order | Newest first |
|---|:--:|:--:|
| 1 = the last passage, shown last / shown first | 20 | **90** |
| 2 | 38 | 43 |
| 3 | 26 | 30 |
| 4, shown first / shown last | **106** | 24 |
| an id that is not in the thread | 2 | 5 |
| share on the first passage shown | **55.2 %** | **46.9 %** |

The bar was 40 %. **The choice follows the display position.** Listing the last passage first multiplies by 4.5 the
number of times it is chosen, with the same four passages and the same instruction.

**Two readings that keep this honest.**

- **The exact count alone would have misled.** 31 and 29 clear the "useful" bar of test 1. They reproduce the
  "last passage" prior through the display order: the reader finds the last passage when it is gold (21 and 19 of
  24) and also picks it when it is not (26 and 24 of 72).
- **Outside the first passage shown, the picks are no better than chance.** Counting only the choices made where
  that passage is not the gold: 26 of 79 are exact in thread order and 20 of 94 newest first, against 33 % for a
  uniform pick among the other three.

Between the two newest-first passes, 7 units change and 2 change their verdict. By decision, newest first:
`pause` 6/21 on both passes, `registre` 1/7 on both, `relancer` 24 then 22 of 68.

**Decision.** The windowed reader is not an S1 stage for this reader. What stays, for every next reader
comparison, is the **reversal control**: a reader is credited with reading only if its rank distribution holds
when the order flips. It costs two runs of 96 calls per order — 35 s for a pair here, 52 000 prompt tokens a run.

**Limits.** One reader (Mellum-12B, thinking off), greedy, one bench. po-2028's readers have not been run through
the reversal. A closed-field instruction and thinking on are untested. The window hides 33 golds by construction.

Records: the four answer files, their scoring outputs and the counting script stay outside the repository and are
preserved with the bench. Instruments: `copy_bench_reader.py --window N [--reverse]`,
`.tmp/s1/window-analysis.py`.

### The evidence is not retrievable from the decision — a model-free retriever scores 11/96 (2026-12-08)

The copy task asks a reader to name the passage that justifies a decided thread. Every reader measured so far
fails it (7 to 18/96 on the full thread; 22 to 31/96 in a four-passage window), and the window test showed the
picks follow the display order. Fourth pre-registration (vllm#663 `7529338061`, result `7529573679`), written
before any scored call: **remove the reader**. Rank the passages by embedding similarity to the *decision* and
see whether the gold comes first. If it does, the evidence stage of the S1 harness is a retriever, a component
with no reading at all.

**Facts of the bench, recomputed here.** 96 units, 4 031 passages (7 to 89 per thread, median 31), three
decisions (`relancer` 68, `pause` 21, `registre` 7). Gold rank from the end: 1 → 24, 2 to 4 → 39, 5 to 10 → 24,
11+ → 9; in the last four for 63 units; never the title. Random floor 3.93/96 on the full thread, 15.75 in the
window.

**Instrument.** `qwen3-4b-awq-embedding` (2 560 dimensions) on the fleet's embedding service, LAN address,
`/v1/embeddings` only — nothing written to Qdrant. One vector per passage (its text alone, no id), one query per
unit and per arm, cosine similarity. Three arms, all declared up front: **B** (primary) instruction + decision
over every passage; **A** the decision alone; **C** B's query over the last four passages only. B was sent twice:
identical choice on **96/96**, so the instrument is deterministic.

| Arm | exact on 96 | gold in top-2 | top-4 | top-8 | median gold rank |
|---|:--:|:--:|:--:|:--:|:--:|
| **B — instruction + decision, full thread** | **11** | 19 | 26 | 46 | 9.0 |
| A — decision alone | 0 | 0 | 4 | 27 | 17.0 |
| C — B's query, last four passages only | 28 | — | — | — | — |

By decision, arm B: `relancer` 9/68, `pause` 1/21, `registre` 1/7; arm C: 23, 4, 1. By corpus, B / C: `bl`
1 / 6, `c3` 2 / 4, `c4` 2 / 9, `c5` 6 / 9.

**Read against the pre-registered bars.** B at 11 is below the "copy the last passage" floor (24, +1 sd = 28.2),
which is the branch written in advance: **the mechanism is closed on this bench**. The "retriever then reader on
its top four" branch is not reached either — B's top-4 holds the gold for 26 units, 64 were required. C at 28 is
under the 48 bar and claims nothing; it is worth recording that, inside the position window, a model-free ranking
scores the same as the best readers measured (FrogNano-4B 26 to 28, Mellum 23 to 29) and above the window's
chance (15.75) — yet within one sd of the 24 floor. No tested method clearly beats "always the last one" in that
window.

**What this closes and what it leaves.** Every candidate for the evidence stage of S1 has now been measured and
none holds: readers (7 to 31/96 depending on the window), this retriever (11 full thread, 28 windowed), and the
assembly montages before them. It does **not** say the evidence is unfindable: the gold is in B's top-8 for 46/96
and in the last four passages for 63/96 — two different content windows, neither carrying the majority. The
difficulty is the choice, not access to the text. Named, never tested: a query carrying the *reasoning* of the
decision rather than its label (it needs a producer that emits one, and the producer already fails S1's bar 1), a
closed-field instruction, a larger reader (Swift has never been run on this bench).

The reasoning-on full-thread passes of the third pre-registration were still running when this measurement was
made; their result is reported separately.

**Limits.** One bench, one way of querying, one embedding service. The instruction was fixed in advance and no
query variant will be tried on this bench without a new mechanism. Service latency under the burst: 0.09 to
1.68 s per thread (median 0.50 s), 69.6 s for the 4 031 passages plus 12.3 s for the queries; 1.5 min total.

Records: the per-unit ranking file (it carries the issue ids) and the script stay outside the repository, in the
same preservation folder as the bench, with `SHA256SUMS.txt` alongside. Instrument:
`.tmp/s1/retrieval-baseline.py` (preserved).

### Reasoning on, full thread — four passes at 9 to 16/96: the copy line is closed for this reader (2026-12-08)

Third pre-registration (vllm#663 `7525909172`, budget amendment `7526541837`), written before any scored call.
Tests 1 and 2 had run Mellum-12B with thinking off, while the service serves it on by default: the question was
whether the reader reads once it may reason.

**Setting.** Mellum-12B, greedy, thinking on, **full thread** — no window, since the window rests on an assumption
never checked in production and hides 33 golds — at `--max-tokens 16384`, the smallest budget at which a probe unit
stopped by itself (4 096 and 8 192 were consumed before the answer began). Four passes launched together on the
seat's service: two in thread order (f1, f2), two newest first (r1, r2), 18:16:37 → 21:10:37Z. Scorer unchanged.
The rule fixed in advance: **a cut answer, without JSON, counts as not exact.**

| exact on 96 | f1 | f2 | r1 | r2 |
|---|:--:|:--:|:--:|:--:|
| registered scorer (passage named or text copied) | **9** | **9** | **16** | **14** |
| identifiers only | 8 | 7 | 11 | 13 |
| partial | 1 | 5 | 2 | 3 |
| units answered / without a usable answer | 87 / 9 | 93 / 3 | 80 / 16 | 79 / 17 |

By decision, registered scorer: `pause` 1, 2, 6, 5 of 21; `registre` 0, 0, 1, 1 of 7; `relancer` 8, 7, 9, 8 of 68.

**Read against the bars.** All four passes are ≤ 28: none beats "copy the last passage" (24). The branch written in
advance applies: **the copy line is closed for this reader on this bench, thinking off as on; no other instruction
variant without a new mechanism.** The 48 bar is not reached and the agreement criterion decides nothing, so the
reversal reading is reported only because it was promised: A = 17.00, B = 9.00, **B/A = 0.529** (0.536 by rates),
the inconclusive band. Two greedy passes of the same order give the same answer on 17/85 and 17/70 units — when it
reasons, the reader does not repeat itself, so the criterion has little to stand on.

**The 45 calls without a usable answer, and what the rule does not decide.** 45 of 384 calls returned no usable JSON
and count as not exact by the rule above. Their causes are **not measured in proportion**: the reader logged neither
`finish_reason` nor the tokens spent. An unscored probe, run afterwards, re-sent four of these requests byte for
byte: **one cut by the budget** (`finish_reason=length`, 16 384 tokens, empty content), **one stopped by itself with
a JSON object the parser rejects** (11 432 tokens — a second cause), **two answered this time** (units that had
failed in 3 and 4 passes). Two indications, which are not a measurement, point to the budget as the main cause: 39 of
the 45 durations sit between 229 and 366 s (the measured cut took 245 s; the other six 68 to 160 s), and failures
rise with thread length — 5, 2, 13 and 10 of 24 in the longest quartile, 2, 0, 0 and 1 of 48 in the two shortest.

The rule did not decide the result on its own. Had every one of the 45 been exact, the passes would score
**18, 12, 32 and 31**: the 48 bar is out of reach in all four. For the two newest-first passes the "beats the floor"
band (≥ 29) is not excluded by the bound alone — it would have needed 13 of 16 and 15 of 17 exact (81 % and 88 %),
where the same passes are exact on 16/80 and 14/79 of the units they did answer.

**What reasoning changed (reported, not criteria).** With thinking off the reader named a passage on 95 of 95 answers
and put 50 of its 81 in-thread picks in the first 30 % of the thread. With thinking on it **copies text** on 41, 53,
39 and 33 of the answered units (the instruction allows both forms), invents almost no id (1, 1, 0, 0 against 14 of
95) and never picks the opening passage in thread order (0 of 45, 0 of 39). But it still keeps away from the end of
the thread. Over the four passes, 171 identifier choices fall in a shown passage:

| Chosen passage, rank from the end | choices | exact | golds on the bench |
|---|:--:|:--:|:--:|
| 1 = the last passage | 24 | **21** | 24 |
| 2 to 4 | 40 | 13 | 39 |
| 5 to 10 | 45 | 5 | 24 |
| 11+ | **62** | **0** | 9 |

The reader is right almost only when it happens to name the last passage, and it names that passage less often than
the gold sits there (14 % of its choices, 25 % of the units). Reasoning moves the picks off the head of the thread
without taking them to its end.

**Cost.** 2 h 54 min of wall time for four passes run together (148 to 174 min each); 1 266 370 prompt tokens and
1 709 293 completion tokens for the 339 answered units, ≈ 5 000 completion tokens per unit, nearly all reasoning —
the service reports no reasoning-token count. The thinking-off pass took 1.5 min and 2 890 completion tokens for the
same 96 units: about ×100 in time and ×150 in completion tokens, for +2 to +9 exact. The tokens of the 45 calls
without an answer were not counted.

**Instrument.** On a call without JSON the reader threw away what tells a cut answer from a malformed one. It now
logs `finish_reason` and the tokens spent on its `no-json` line and reports `cut_completion_tokens` in its summary
(2 tests, 17 pass; checked against the service on a synthetic unit cut at 64 tokens:
`no-json finish=length tokens=64`).

**Limits.** One reader, one bench, greedy. The four passes shared one service: a pass run alone was not measured, and
the cause of the pass-to-pass instability is not established. The share of each cause among the 45 failures is not
measured. S1's own bars are untouched by this test.

**What this leaves.** With the retriever result above, every candidate measured for the evidence stage of S1 has
failed: the harness stays parked as a reading list. Named, never tested: a closed-field instruction, a larger reader
(Swift has not been run on this bench). A larger thinking budget is not one of them — the bound above already puts
the 48 bar out of reach.

Records: the four answer files, their logs, both scoring outputs per pass, the agreement, post hoc and probe scripts
stay outside the repository, preserved with the bench. Instruments: `copy_bench_reader.py --thinking --max-tokens N`,
`.tmp/s1/thinking-analysis.py`, `.tmp/s1/thinking-posthoc.py`, `.tmp/s1/thinking-cause-probe.py`.


