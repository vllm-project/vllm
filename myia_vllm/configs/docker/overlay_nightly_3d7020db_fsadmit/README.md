# Overlay `nightly-3d7020db-fsadmit`

Stock upstream vLLM **nightly** `3d7020db` + our fs-tier write-admission
filter. No tiering-race fix is carried here: this base implements that
guarantee upstream.

```
base:  vllm/vllm-openai@sha256:4d062f862c8e905f99e5a0927d2833d042982e39e0ae2287b50e2500d0532cca
       (tag nightly-3d7020db2ea8e435eee38150c48bb758d9e34749, published 2026-12-03T07:20:55Z)
file:  vllm/v1/kv_offload/tiering/manager.py  (+251 / -2 lines)
```

## Why a nightly and not a release

Checked on Docker Hub (2026-12-03 ~17:00Z): `v0.35.0`, `v0.35.0rc0`,
`v0.34.1`, `v0.34.1rc0` and `v0.34.0rc4` all return **404**. Upstream
publishes only final releases and per-commit nightlies — no RC images. The
newest release image is still `v0.34.0` (the one prod runs today, behind
the `v0340-fsadmit` overlay).

`v0.35.0rc0` was cut on 2026-12-01; the previous cycle
(`v0.34.0rc0` 2026-11-08 → `v0.34.0` 2026-11-14) took **6 days** from RC0 to
final, so a `v0.35.0` image is plausibly a few days out — that is an
extrapolation, not an announced date.

**Nightly tags are garbage-collected in ~5 days.** The digest pins *this*
build, but a digest alone does not make it reproducible: the tag can vanish
and the layer can be re-pushed differently. The deployment therefore ships
with a `docker save` tar backup (same pattern as the Genesis tars on
`F:\Backups-Cloud\vllm_image_backups\`).

## What the filter changes

`MYIA_FS_ADMIT_MIN_HITS` (default **2**) gates the cascades to STORAGE
secondary tiers (the fs tier): a chunk is written to disk only once it has
been found in the primary/RAM tier at least that many times. A refused store
costs a recompute later — never wrong output.

Design, measurements and the v0.34.0 record: `../overlay_v0340_fsadmit/README.md`
and `myia_vllm/_iteration_log/v0320_fstier/NOTES.md`.

Switch:

| variable | default | effect |
|---|---|---|
| `MYIA_FS_ADMIT_MIN_HITS` | `2` | hits required before a chunk may be written to the fs tier. `0` = exact upstream write-through (rollback switch; read once at manager construction, so it needs a container recreate). |
| `MYIA_FS_ADMIT_GDN_LATEST` | `0` | documented no-op stub (logs only). |

Upstream added a **second** write-through path since v0.34.0 —
`_cascade_existing_chunks_to_request_level_tiers()` cascades chunks that are
already in the primary tier to tiers that asked for request-level policy.
Gating only the historical `complete_store()` cascade would leave that door
open, so **both** cascade sites are gated.

The filter's own code is imported from `../overlay_v0340_fsadmit/port.py`
(single source of truth); `port.py` in this directory only materializes it
onto this base.

## Why no tiering-race fix here

On v0.34.0 prod carries the `tierpin` overlay (`cpu/manager.py`): a fs→RAM
promotion could evict a RAM chunk that the same scheduler step had already
reported as a HIT, before the scheduler pinned it — `AssertionError: Chunk …
not found in cache`. Upstream reworked that path since v0.34.0:

* `vllm/distributed/kv_transfer/kv_connector/v1/offloading/scheduler.py`
  holds the manager's lock for the whole `schedule()` step
  (`_acquire_step()` / `_release_step()`, "Manager exclusion"), so another
  thread cannot evict a block the step already treated as present;
* since **#70759** ("[KV Offload] Replace get_load_source with commit_hits",
  merged 2026-12-02 13:37Z) the scheduler also re-checks every reported HIT
  through `manager.commit_hits()` before loading it. If a key was evicted in
  the meantime, the set is refused and the request is recomputed.

The manager alone is still unsafe (`_prepare_load` asserts on a missing
chunk) — the guarantee lives in the connector's protocol, which is why
`tests/test_step_commit_protection.py` pins it: a future base that drops
either half fails the suite.

**Behavioural difference vs `tierpin` (read from the code, NOT yet
measured):** `commit_hits()` is all-or-nothing. If one of a request's
reported HITs was evicted by a same-step promotion, the *whole* request is
refused and recomputed, where `tierpin` protected the HITs and recomputed
only the tail. Under our production regime (RAM tier saturated, queue
waiting) that can cost prefill. Only a window can measure it — watch
`prompt_tokens_cached_by_source_total`, the prefix-hit rate and the prefill
volume across the cutover.

Also note: `lookup()` does not refresh recency in the new base (recency is
maintained by `on_request_access` / `on_request_finished`, and the nightly LRU
is request-scoped), and `kv_offload_tiering_write_bytes` changes meaning
after the cutover (a fully-skipped store job reports `0` bytes where v0.34.0
reported no value). Both are measurement changes, not behaviour changes.

## Build

```bash
docker build -t vllm-openai-nightly-3d7020db-fsadmit:v1 \
  myia_vllm/configs/docker/overlay_nightly_3d7020db_fsadmit
```

The build **fails** unless the base's `tiering/manager.py` is byte-identical
to the blob this port was written against
(`sha256 bc05ea0e9826c7adb2ecee2d5bad1e25fe0e5806b9e376b8e795505661cdd449`),
and unless the upstream guarantee markers (`commit_hits`, "Manager exclusion")
are present in the installed tree. A base that moved underneath the port
fails loudly instead of silently losing the filter.

## Tests

All suites run **inside a throwaway CPU-only container** (never against the
production container, whose `mem_limit 48g` is already refusing allocations).
See the header of `tests/run_tests.sh` for the exact `docker run` line.

| suite | what it pins | expected verdict |
|---|---|---|
| `admission` | the fs write-admission filter (`tests/test_fs_admission.py`) | PASS on the overlay; the filter-on tests FAIL on the stock nightly (upstream write-through cascades the first store) |
| `contract` | upstream's own step guarantee (`tests/test_step_commit_protection.py`) | PASS on **both** the stock nightly and the overlay |
| `tier` | our fs tier module (`myia_vllm/kv_tier/test_lru_fs_tier.py`) | PASS on both |
| `upstream <label>` | upstream's `tests/v1/kv_offload` + `tests/v1/kv_connector/unit/offloading_connector` | **same failure set** on the stock nightly and on the overlay (the overlay must not move upstream's suite) |

The upstream suite is extracted from the very commit the port reads:

```bash
git -c core.autocrlf=false archive --format=tar -o nightly.tar \
  3d7020db2ea8e435eee38150c48bb758d9e34749 tests/v1/kv_offload tests/v1/kv_connector
tar --force-local -xf nightly.tar -C <scratch>/upstream_tests
git show 3d7020db…:tests/__init__.py    > <scratch>/upstream_tests/tests/__init__.py
git show 3d7020db…:tests/v1/__init__.py > <scratch>/upstream_tests/tests/v1/__init__.py
```

`tests/conftest.py` is deliberately not extracted: the top-level one pulls
the whole model-test stack.

## Deployment notes

* Image knob: `VLLM_IMAGE_SWIFT15=vllm-openai-nightly-3d7020db-fsadmit:v1`
  with profile `medium-swift15-27b-fstier.yml`.
* **A new compile-cache volume per image** — the nightly recompiles everything
  (cold boot well over the 4.5 min of the v0.34.0 image); keep the v0.34.0
  volume for the rollback.
* Rollback, image only: `VLLM_IMAGE_SWIFT15=vllm-openai-v0340-fsadmit:v1`
  (same profile, same compile-cache volume).
* The engine must be restarted to pick up the overlay ⇒ window announced on
  `global` before the gesture, gate battery after.
* Reproducibility: `docker save` the image to
  `F:\Backups-Cloud\vllm_image_backups\` and record the sha256 — a nightly
  tag alone is not reproducible.

## Validation status (2026-12-03)

| what | state |
|---|---|
| upstream sync of the fork | **done** — PR #676 merged, `main` = `4123ab51bc` |
| port against the nightly blob | **done** — `port.py --check` clean, +251/-2 |
| fs tier module fix (`_store_jobs` bookkeeping) | **done** — 7 tests pass on the v0.34.0 image; the same fix is valid on the nightly (the attribute was removed upstream in v0.34.0 by #63695) |
| nightly image pull | in progress at the time of writing |
| `admission` / `contract` / `upstream` suites on the nightly | **not run yet** (need the image) |
| production window | **not run** — requires a user GO and an announced window |
