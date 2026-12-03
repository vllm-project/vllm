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

## Plan (next cycles)

1. Close the byte-compatibility question offline: diff the code that produces
   and interprets the stored block bytes (`v1/kv_offload/tiering/spec.py`, the
   file mapper, the offloading worker's copy path, the nvfp4 KV packing) and
   establish whether the per-layer layout for *our* model config is identical.
   No prod risk, no window needed.
2. If compatible → run the window as announced (start + 25 min, abort at
   +25 min, warm rollback on the v0.34.0 image and its warm compile-cache
   volume).
3. If not compatible → either distinct namespaces per image (with the pruner
   taught the new layout) or the fs tier disabled for the bump, in both cases
   as a reviewed change, not at 00:30Z.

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
