# S1 -- fifth blind corpus (C5): pre-registration

Written 2026-12-08 at about 08:05Z, before any C5 repository count, title, body or thread is read.
The v15 smoke test (four already-read Maintenance units) has run. Its result is an instrument test, not a
corpus result. No C5 collection exists.

## Why, and the stopping rule

C4 read out: no arm clears the bars. v15 replaces the one four-way question with two closed fields,
`reported` and `next`; the rule decides from `next` alone. BL-24, C3 and C4 are in sample for v15.
C5 is its **one pre-registered attempt**. If bar 1 fails, S1 is parked as a **reading list**, never an
emitter. Passing all three bars on C5 is necessary for any further delivery discussion, not sufficient
by itself to turn on scheduled writes.

## Frame and repository

Every repository of account `jsboige` that the calibration record has never named. The record has named
`jsboige/vllm`, `jsboige/roo-extensions`, `jsboige/Maintenance`, `jsboige/CoursIA`; those four are excluded.

One search call per remaining repository: `is:open author:jsboige updated:<2026-12-06`.
Choose the repository with the **most** matching open artifacts; ties alphabetical. An
`incomplete_results` answer is re-read page by page before its count is used. Units are the open,
dormant, account-authored artifacts of that repository.

## Proxy P and pool

The observable P is unchanged from C4: one case-insensitive regex over TITLE + BODY only:
`ASK[- ]?USER|GO (du |de l')?user|arbitrage|d[ée]cision (du |de l'|d'|du user)|en attente (du |de la |d'une |de r[ée]ponse)|attente (du user|d'une d[ée]cision|d'un arbitrage)|pause( explicite| dat[ée]e)?|WAIT_FOR|RESUME_WHEN|sans (r[ée]ponse|nouvelles)`.
P is never a decision.

1. POOL = 24 units with P and 24 without, seed **20261208** (kept across corpus draws), uniform within
   each half. A smaller half contributes all its units; the other is not increased.
2. Freeze the pool in full (body, every comment, every review) before any gold reading. Every unit is
   read by TWO independent `sol` readers, in two differently composed partitions. Agreement takes the
   lower confidence. Disagreement gets a third reader and a majority; three different answers are
   flagged and reported, not silently resolved.
3. C5 = every non-`relancer` unit of the pool gold, capped at 12 (seeded if more), completed to 24 with
   `relancer` units from the pool gold, same seed.
4. Enlarge ONCE by 24 more units (12 with P, 12 without, same seed) if the pool gold has fewer than 9
   non-`relancer`. If the enlarged pool still has fewer than 6, report a non-discriminating corpus and
   run no model pass.

The harness never reads a gold file. The base rate is CONSTRUCTED: agreement is a test, not a field-rate
estimate.

## Gold rule

`gold-rule.md` unchanged. One verbatim 60-600-character passage per unit, mechanically checked against
the frozen dump. Gold writers read only their assigned dumps and that rule: no model result, no NOTES,
no dashboard, no other gold file. A producer never verifies its own gold.

## v15 passes and bars

Before C5, the v15 smoke must establish: all four answers parse, registry admission is recorded,
proof/record/scorer are compatible, and no defect of the experiment runner invalidates a call. Any
smoke-only prompt/view correction and its reason must be written to the S1 record before C5 is run.

Two passes only, Mellum `po2026-mellum-awq`, `--repairs 1 --thinking --workers 4`:
greedy seed 42, max_tokens 16384; sampled temperature 0.6, seed 43, max_tokens 32768.
Results are opened only after both complete. No further arm is added after seeing C5 results.

Bars, unchanged:
1. **0 delivered relance on a gold non-`relancer` unit** (including `registre`).
2. Agreement >= 80%.
3. Evidence on the gold passage >= 50% of delivered triages, comment/passage-level as published.
Also reported: constant-`relancer` baseline, delivered counts, false pauses, and the registry unit(s).
