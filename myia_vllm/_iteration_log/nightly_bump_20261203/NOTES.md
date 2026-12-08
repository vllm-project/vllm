# Nightly image bump 2026-12-03 — `nightly-3d7020db` + fs-admission filter

Goal: move prod (Swift-1.5-Qwen3.8-27B, GPUs 0/1, TP=2) from
`vllm-openai-v0340-fsadmit:v1` (stock v0.34.0 + tierpin + fs-admission
filter) to `vllm-openai-nightly-3d7020db-fsadmit:v1` (stock upstream
nightly `3d7020db` + the same filter), as the user asked on 03/12 16:16Z
("préparer et exécuter une sync upstream et MAJ de l'image").

**Status: prepared and validated, NOT deployed.** The production window was
announced twice (global 17:44Z and 23:44Z) and did not happen. No gesture was
made: prod never restarted, image and `StartedAt` (15:48:03Z) unchanged.

## What is done and merged

| item | state |
|---|---|
| upstream sync of the fork | **merged** — PR #676, `main` = `4123ab51bc` (2 991 upstream commits) |
| image knobs in the prod profile | **merged** — PR #677, `main` = `cdc5080e52`: `VLLM_IMAGE_SWIFT15` and `COMPILE_CACHE_VOLUME_SWIFT15` |
| base image | `vllm/vllm-openai@sha256:4d062f862c8e…` (tag `nightly-3d7020db2ea8…`, published 2026-12-03T07:20:55Z), 36.5 GB |
| overlay image | `vllm-openai-nightly-3d7020db-fsadmit:v1` = base + the v0.34.0 fs-admission port (+251/−2 in `vllm/v1/kv_offload/tiering/manager.py`), `sha256:d97b0b882b33…` |
| base tar backup | `F:\Backups-Cloud\vllm_image_backups\vllm-openai_nightly-3d7020db.tar`, 10 005 732 864 B, sha256 `7f9d41f2a712…`, recorded in `SHA256SUMS.txt` (nightly tags are garbage-collected in ~5 days) |

## Validation (all CPU-only, throwaway containers, never the prod container)

| suite / check | verdict |
|---|---|
| `admission` (fs write-admission filter) | 10/10 PASS on the overlay; the filter-on tests FAIL on the stock nightly (upstream write-through cascades the first store) |
| `contract` (upstream step guarantee) | 3/3 PASS on both the stock nightly and the overlay |
| `deploy` (the **production profile**'s tier JSON still builds through upstream's factory, keys still name parameters upstream has) | 2/2 PASS on the stock nightly, the overlay **and** the v0.34.0 image prod runs |
| `tier` (our out-of-tree fs tier module) | 9/9 PASS on all three images |
| `upstream` suite | overlay = stock nightly + exactly 2 tests that assert the write-through the filter removes; both pass on the overlay with `MYIA_FS_ADMIT_MIN_HITS=0`. The stock-only failure `test_mp_hisparse_host_pool_is_shared_per_node[4]` is a flake (85/85 replayed alone) |
| the 38 engine flags of the prod profile | all present on the nightly, checked against the parser's own option table (hidden options included) built inside the image |
| the **full prod command line** | builds a valid engine config on the nightly: `dtype=nvfp4 prefix_caching=True prefix_match_unit=16 block_size=64 extensible_kv=False`, `kv_transfer: OffloadingConnector` — same verdict as v0.34.0 |
| stack delta | Python 3.12.3→3.14.10, transformers 5.22.2→5.24.1, compressed-tensors 0.17.0→0.20.1, flashinfer-python 0.7.3→0.7.6; torch 2.14.0+cu130 and CUDA 13.0 unchanged |

Unmeasured by design (window-only): the boot of our AWQ checkpoint on this base,
the KV capacity, the cost of the all-or-nothing `commit_hits` refusal, the
cold-compile boot time.

## Why the window did not happen

**First miss (17:44Z announcement, 18:25Z start) — my error.** The one-shot
crons were armed with `23 18 3 12 *` and `4 18 3 12 *`, i.e. hours written in
UTC, while cron expressions are evaluated in the **local** timezone (Europe/
Paris). Both jobs therefore matched an hour early, during a running session,
and were never delivered afterwards — a one-shot whose time passes while the
session is busy is not delivered later (measured: idle from 18:05Z to 23:38Z,
nothing fired). Lesson: cron expressions are local; do not rely on a one-shot
to fire during a session that is busy at the target time.

**Second miss (23:44Z announcement, 23:55Z start) — a correctness question I
could not close in minutes.** The fs tier is shared by both images and its
file names are content-addressed (a hash of the token-block chain, under a
per-model namespace). If the *bytes* of a KV block are interpreted differently
by the nightly than by v0.34.0, a long session resumed from disk would be
served corrupted KV — silently, with no error and no log line. Measured
evidence:

* the attention / KV-layout sources differ between the two images on **49**
  files, and the KV-offload tree on **105** (44 common files identical);
* the model-side parameters are identical (`block_size=64`, `nvfp4`,
  `prefix_match_unit=16`), but the attention backend, the GDN layers and the
  nvfp4 packing moved;
* the only precedent I have (the v0.32.0 → v0.34.0 bump of 19/11) carries
  **16 tokens** re-read from disk.

The isolation workaround ("give the nightly a fresh tier root") is blocked
tonight: `fstier_pruner.py` walks the tier at a **fixed depth**
(`root/ns/shard/mid/files`), so a sub-directory would be invisible to it and
never pruned, and the guest disk has only 68 GB free (the tier writes at
~17 GB/h).

## Byte compatibility — settled by reading, then measured (2026-12-03 23:5xZ)

`file_mapper.py` is byte-identical in both images. The namespace
`<model>_<sha256[:12]>` is computed from `{model_name, tokens_per_hash,
blocks_per_file, tp/pp/pcp/dcp, dtype, kv_cache_groups[{tokens_per_block,
layer_names}], inference_engine}` (plus `canonical_format`, only with the
canonical layout, which we do not use). **It carries no layout version.**

* v0.34.0 and the nightly compute the **same** descriptor —
  `ukisai_Swift-1.5-Qwen3.8-27b-W4A16-AWQ_ce4802f80511`, `tokens_per_hash=16`,
  `dtype=nvfp4`, `tp=2`, 4 groups, `tokens_per_block=1472`, the same 16
  attention layers (`layers.3` … `layers.63`). All 6,015 stored blocks (157 GB)
  live in that namespace. Without isolation the nightly opens v0.34.0's files
  by name.
* The page-geometry layer moved in between: `v1/kv_cache_interface.py` differs
  by 1,187 changed lines (`page_size_padded`, `blocks_per_page`, `row_bytes`,
  alignment), and `CANONICAL_FORMAT_VERSION` went 1 → 2.
* The nightly's 12 blocks are **27,131,904 B each**, the same length as
  v0.34.0's. Same namespace, same length: nothing would have flagged a
  mismatch.

So the inner layout's compatibility is **not established**, and a stale block
would have been read silently. **Upstream gap, not yet reported:** without the
canonical layout the tier namespace does not encode the KV byte format, so a
version bump reuses the previous version's blocks.

## Isolation that works: swap the root by rename

`fstier_pruner.py` walks `root/ns/shard/mid/files`, so a sub-directory root is
never pruned (the blocker of the previous section). But the **root itself** can
be swapped by `mv` while the engine is down, with no pruner change:
`/home/user/vllm/.kv-tier-fs` → `.kv-tier-fs.v0340-20261203T0000Z`, then a
fresh `.kv-tier-fs` (mode 0777). Instant and reversible; the guest disk had
171 GiB free.

## Window of 2026-12-04 00:05Z — ROLLED BACK

Announced on `global` at 23:57Z. Down ≈23:56Z, directory swap, the two knobs
set in `.env`, up at 23:57:08Z.

The nightly **boots and serves**: weights in 31 s, `FLASHINFER [kv_cache=nvfp4]`
on the 16 attention layers, `GDN_ATTN` ×48, Marlin ×256,
`TieringOffloadingSpec` created, `init engine` 316 s, healthy at 00:05Z (8 min
on a cold compile-cache volume), `health=200` in 4.7 ms, **GPU KV cache 776,671
tokens** (v0.34.0: 793,516, −2.1 %), concurrency 2.96×, `[shm-orphan purge]`
ran.

**Generation is degenerate.** Six probes, all `http=200`, all repeating one
token (`duct`): chat with thinking off; thinking on (120 "reasoning" tokens of
it); temperature 0.7; no template kwargs; raw `/v1/completions` (no chat
template); `/v1/messages` (Anthropic path). The output at temperature 0.7 is
**identical** to greedy, so the distribution is a point mass: degenerate
logits, not a parser artefact. A 62,753-token prompt prefilled in 37 s
(`cached_tokens=0`) and answered `Z000: Z`; its two replays had
`cached_tokens=62,752` and degraded the same way. The one correct answer was a
tool call (`get_weather {"city": "Lyon"}`, 27 tokens, 1.4 s) — not explained.

**Cause not established.** Candidates, none separated: the AWQ pack-quantized
load path (compressed-tensors 0.17.0 → 0.20.1, transformers 5.22.2 → 5.24.1),
the GDN kernels, the nvfp4 KV packing with FlashInfer 0.7.3 → 0.7.6, or an
interaction with one of our flags. The CPU validation could not see this: it
builds a config, it never runs a forward. The engine log of the probe window
was lost with the container (`compose down` removes it) — dump
`docker logs` **before** the next `down`.

Rollback at 00:11Z: announced, down, the two knobs removed from `.env`
(64 → 62 lines), the directories swapped back (v0.34.0's 6,015 blocks restored;
the nightly's 12 kept aside in
`.kv-tier-fs.nightly-3d7020db-20261204T0005Z`, 326 MB), up on
`vllm-openai-v0340-fsadmit:v1` and its warm compile-cache volume.

**The first v0.34.0 boot crashed (RC 0 → 1, 00:14:04Z)**, and not because of the
image: `RuntimeError: Insufficient space in /dev/shm for CPU KV offload shared
region in /dev/shm: 32758 MiB required, 32708 MiB free`. The nightly writes its
32 GiB RAM tier as **~29 numbered slices** `vllm_offload_<uuid>.mmap.1 … .N`
(1,112,408,064 B each), where v0.34.0 writes one `…mmap` (34.35 GB). The
entrypoint's orphan purge (PR #318) globs `vllm_offload_*.mmap`, so it removed
the unsuffixed base (1.1 GB) and **left the 29 slices = 31 GiB orphaned**; the
next boot missed by 50 MiB. Purged by hand with the documented recipe
(`find /dev/shm -maxdepth 1 -name 'vllm_offload_*' ! -newermt <container start>
-delete`): 63 G free, the restarted boot created its 34.35 GB region and came
up. **Our purge has the defect the nightly exposed: the glob must be
`vllm_offload_*`, not `vllm_offload_*.mmap`.** Note that a sharded tier also
changes the steady-state `/dev/shm` reading (many files, same total).

Also worth keeping: **the engine needs a real-generation gate, not `health=200`**
— at 00:06Z the nightly answered `/health` 200 in 4.7 ms and the host watchdog
posted its `RESTAURE` while the model was emitting garbage.

## Upstream check on the degeneration (2026-12-04 00:3xZ)

The REST bucket was back (core 2 572/5 000), so the upstream search for a duplicate
ran before any report. The closest match is **vllm#71026** — *"Qwen3.8-27B (qwen3_5,
hybrid GDN) greedy decode emits constant repeated garbage on sm120; MTP acceptance
stays at 0 %"* — same architecture family, same first token (`duct`), same
prefill-correct / decode-corrupt signature. **Read in full (body + 4 comments); it was
closed on 2026-12-02 as "a corrupted local checkpoint shard, not a vLLM bug"** (one of
18 shards differed from ModelScope; `mlp.down_proj.weight` of layer 21 carried NaN/Inf;
the same garbage reproduced with plain `transformers.generate()`).

Our case is **distinct**: the same files on disk serve correctly on v0.34.0 (`391` on
the six paths, coherent answers), so a corrupt checkpoint is excluded — the fault
appears only with the nightly's load path (compressed-tensors 0.17.0 → 0.20.1,
transformers 5.22.2 → 5.24.1). No other issue matches (searched: `Qwen3.8` × 80 issues,
degenerate/repeat × nightly, sm120/sm89 × GDN × AWQ).

**No upstream issue is opened yet**: the cause is not established, and a report that
says "nightly breaks AWQ" without separating it from our flags would be a claim above
what was measured. The isolation window of "Plan (revised) §2" comes first; the report
follows it if the minimal-flag window still degenerates.

## Tapis nb_coder — the belt was alive but empty (2026-12-04 00:3xZ)

The conveyor `conveyor-20261203-reprise` had been running all night (scheduler log
1 943 events, `live/scheduler.jsonl` written every 30 s) and **had produced 5 PRs**
(`verdict: pr-created`, #29788, #29790, #29795, #29797, #29798, between 01:37Z and
07:57Z). The 9 failures are `failure_class: run`, `rc=1`, `elapsed_s≈30` — a run-level
crash in 30 s, not a quality verdict.

It was idle only because **the queue was drained** (14 grains, `pending 0, active 0`),
and the gate was not the blocker: at 00:30Z the Swift capacity gate read **green**
(running 2, KV 54.9 %, host commit 72.54 %). The 00:30:14Z `gate-red` was transient
(right after the rollback's re-prefill rush).

Feeding it: the vivier is `nb_coder_reserve.py` (live, read-only) — `pool_a` = leaves
that are open, undelivered and unheld. Rebuilt at 00:35Z: **pool_a = 3**
(#29181, #29058, #29982), pool_b = 32, 30 lots. The first build failed with a
**transient 403** (secondary limit — `core` still had 2 572); the retry passed.

The 3 leaves were verified with the pinned `nb_coder_leaf_check` and appended to the
watched queue (`queue-reloaded digest 586d128d3b57 grains 17` at 00:36:49Z). The
reservation rule (CoursIA c0201) is applied per line: `#29181` is authored by
`coursia-lane-po-2028[bot]` → `claim_late: true`; `#29058` and `#29982` are ours
(`jsboige`) → claimed at launch. Backup of the queue kept beside it.

## Plan (revised)

1. The image bump does not proceed on this nightly. `main` keeps the overlay
   sources and the two env knobs: harmless, the defaults are unchanged.
2. Separate "nightly broken for this checkpoint" from "our flags": one window
   with the **stock** nightly and a minimal flag set (`--kv-cache-dtype auto`,
   no offload, no `prefix-match-unit`, a short `max-model-len`). If text is
   sane there, add our flags back one at a time. Daytime only, announced.
3. Any later attempt keeps the directory swap (the namespace is shared across
   versions), dumps the engine log before `down`, and gates on a **real
   completion checked for its content** — `health=200` proved nothing.
4. Report upstream once the REST bucket allows, after searching for an existing
   report (nightly ≥ 2026-12, Qwen3.5/3.8 hybrid GDN, degenerate output).

## Notes for the record

* The `deploy` suite is the one that pins the *deployed* configuration: it
  reads `medium-swift15-27b-fstier.yml` mounted read-only and asserts the
  profile's `--kv-transfer-config` blob still resolves to our out-of-tree tier
  class with parameters upstream still has. It passes on all three images.
* `MYIA_FS_ADMIT_MIN_HITS` is read once at manager construction, so any change
  to it needs a container recreate.
* On the nightly, `lookup()` no longer refreshes recency (recency moved to
  `on_request_access` / `on_request_finished`) and
  `kv_offload_tiering_write_bytes` changes meaning — measurement changes, not
  behaviour changes.
* The nightly dropped the "Mamba cache mode is set to 'align'" log line:
  alignment is now implicit (`mamba_block_size` defaults to `block_size`).
