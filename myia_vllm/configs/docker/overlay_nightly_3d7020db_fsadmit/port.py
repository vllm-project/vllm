"""Materialize the fs-tier write-admission filter onto the nightly base.

Self-contained, deterministic port of the filter that ships today in
``overlay_v0340_fsadmit`` (jsboige/vllm#198 Phase 1a, PR #202) onto a NEWER
upstream base: the nightly built from upstream commit
``3d7020db2ea8e435eee38150c48bb758d9e34749`` (2026-12-03), the newest image
published on Docker Hub (there is no v0.35.0 image yet).

What upstream changed between v0.34.0 and that commit, and why this port is
not a copy of the old one:

* ``vllm/v1/kv_offload/tiering/manager.py`` was rewritten (the CPU manager
  lost ``prepare_write``, protection moved to ``ref_cnt`` +
  ``mark_non_evictable``, and the scheduler now commits lookups through
  ``commit_hits()``: refuse-and-recompute instead of pinning). The filter
  itself does not depend on any of that: it only counts primary-tier lookup
  HITs and gates the cascades to STORAGE tiers.
* Upstream added a SECOND write-through path: ``_cascade_existing_chunks_to_
  request_level_tiers()`` cascades chunks that are already in the primary tier
  to tiers that asked for request-level policy. Gating only the historical
  ``complete_store()`` cascade would leave a door open to the fs tier, so
  BOTH sites are gated here.
* The class docstring, the import block and the constructor were rewritten,
  so every anchor is new.

The filter's own code (the counters, the admission rule, the GDN stub) is
imported from ``../overlay_v0340_fsadmit/port.py`` -- single source of truth,
no copy of the ~250 lines of filter code in this directory.

Every anchor must match exactly once; the result is compiled before writing.

Usage (from anywhere inside the repo checkout):
    python -X utf8 port.py           # (re)write the materialized files
    python -X utf8 port.py --check   # exit 1 if the committed files differ
"""

import difflib
import hashlib
import importlib.util
import pathlib
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent
SIBLING = HERE.parent / "overlay_v0340_fsadmit" / "port.py"
# Upstream commit the nightly image is built from. This is the exact content
# of the base's tiering/manager.py; the Dockerfile verifies the installed
# file against this blob's sha256 before copying the patched file over it.
BASE_COMMIT = "3d7020db2ea8e435eee38150c48bb758d9e34749"
BASE = "vllm/v1/kv_offload/"
TIERING = BASE + "tiering/manager.py"


def _sibling():
    """The fs-admit filter's own code, imported from the v0.34.0 overlay."""
    spec = importlib.util.spec_from_file_location("_fsadmit_v0340_port", SIBLING)
    if spec is None or spec.loader is None:
        raise SystemExit(f"cannot load the filter source at {SIBLING}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# --- the gate, shared by both cascade sites --------------------------------

ADMIT_STORE_GATE = '''\
    def _fs_admit_store_keys(
        self,
        tier: SecondaryTierManager,
        keys: Collection[OffloadKey],
        req_context: ReqContext,
    ) -> Collection[OffloadKey]:
        """Keys a store to ``tier`` may write.

        Upstream write-through for every medium except STORAGE (fs/SSD),
        which receives only the admitted subset. An empty result means the
        store is skipped entirely: a refused store costs a recompute later,
        never wrong output.
        """
        if self._fs_admit_min_hits <= 0 or tier.medium is not Medium.STORAGE:
            return keys
        return self._filter_fs_admitted(keys, req_context)

'''


def _admit_anchors(mod) -> list:
    """Anchors that apply the filter to the nightly's tiering manager."""
    methods = mod.ADMIT_METHODS
    marker = "    @override\n    def lookup(\n"
    if methods.count(marker) != 1:
        raise SystemExit("the filter source no longer ends with the lookup marker")
    methods = methods.replace(marker, ADMIT_STORE_GATE + marker)

    return [
        # class docstring: upstream reworded principle 1
        (
            "   that accept stores for the request\n"
            "2. Primary tier is the gateway",
            "   that accept stores for the request\n"
            "   [myia fs-admit overlay, issue #198] ...except chunks refused by\n"
            "   the frequency admission filter for STORAGE (fs/SSD) tiers: a\n"
            "   chunk is cascaded there only once it has been found in the\n"
            "   primary tier at least MYIA_FS_ADMIT_MIN_HITS times (default 2,\n"
            "   0 = upstream write-through). A refused cascade only costs a\n"
            "   recompute later, never wrong output.\n"
            "2. Primary tier is the gateway",
        ),
        # os is not imported upstream
        ("import threading\nimport time\n", "import os\nimport threading\nimport time\n"),
        # Medium is not imported upstream
        (
            "    LookupResult,\n    OffloadingEvent,\n",
            "    LookupResult,\n    Medium,\n    OffloadingEvent,\n",
        ),
        ("_TIER_POLL_JOIN_TIMEOUT_S = 5.0\n", mod.ADMIT_MODULE),
        (
            "        self.secondary_tiers = secondary_tiers or []\n"
            "\n"
            "        self._job_id_counter: int = 0\n",
            mod.ADMIT_INIT,
        ),
        (
            "                detector.stats,\n"
            "            )\n"
            "\n"
            "    @override\n"
            "    def lookup(\n",
            methods,
        ),
        # count the primary-tier HIT (the canonical "found in an upper tier"
        # event) -- same hook as on v0.34.0, same indentation.
        (
            "        if primary_hit is LookupResult.HIT:\n"
            "            return LookupResult.HIT\n",
            "        if primary_hit is LookupResult.HIT:\n"
            "            self._record_fs_admit_hit(key, req_context, exclude_tier_idx)\n"
            "            return LookupResult.HIT\n",
        ),
        # cascade site 1 (new upstream): request-level tiers, chunks already
        # present in the primary tier
        (
            "        for tier_idx in request_level_tiers:\n"
            "            tier = self.secondary_tiers[tier_idx]\n"
            "            if not self._should_store_to_tier(tier, len(ready_keys)):\n"
            "                continue\n"
            "            job_metadata = self.create_store_job(ready_keys, req_context, tier_idx)\n"
            "            tier.submit_store(job_metadata)\n",
            "        for tier_idx in request_level_tiers:\n"
            "            tier = self.secondary_tiers[tier_idx]\n"
            "            if not self._should_store_to_tier(tier, len(ready_keys)):\n"
            "                continue\n"
            "            # [myia fs-admit overlay, issue #198] STORAGE tiers receive\n"
            "            # only the admitted subset; other media keep upstream\n"
            "            # write-through.\n"
            "            tier_keys = self._fs_admit_store_keys(tier, ready_keys, req_context)\n"
            "            if not tier_keys:\n"
            "                continue\n"
            "            job_metadata = self.create_store_job(tier_keys, req_context, tier_idx)\n"
            "            tier.submit_store(job_metadata)\n",
        ),
        # cascade site 2: the historical complete_store() cascade
        (
            "                if not self._should_store_to_tier(tier, len(keys)):\n"
            "                    continue\n"
            "                job_metadata = self.create_store_job(keys, req_context, tier_idx)\n"
            "                tier.submit_store(job_metadata)\n",
            "                if not self._should_store_to_tier(tier, len(keys)):\n"
            "                    continue\n"
            "                # [myia fs-admit overlay, issue #198] STORAGE tiers\n"
            "                # receive only the admitted subset; other media keep\n"
            "                # upstream write-through.\n"
            "                tier_keys = self._fs_admit_store_keys(tier, keys, req_context)\n"
            "                if not tier_keys:\n"
            "                    continue\n"
            "                job_metadata = self.create_store_job(tier_keys, req_context, tier_idx)\n"
            "                tier.submit_store(job_metadata)\n",
        ),
    ]


def _show(commit: str, path: str) -> str:
    out = subprocess.check_output(["git", "-C", str(HERE), "show", f"{commit}:{path}"])
    return out.decode("utf-8")


def _apply(path: str, text: str, changes) -> str:
    for before, after in changes:
        if text.count(before) != 1:
            raise ValueError(f"Expected one anchor in {path}: {before!r}")
        text = text.replace(before, after)
    compile(text, path, "exec")
    return text


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def build() -> dict[str, str]:
    base = _show(BASE_COMMIT, TIERING)
    patched = _apply(TIERING, base, _admit_anchors(_sibling()))
    patch = "".join(
        difflib.unified_diff(
            base.splitlines(keepends=True),
            patched.splitlines(keepends=True),
            fromfile="a/" + TIERING + " (nightly " + BASE_COMMIT[:12] + ")",
            tofile="b/" + TIERING + " (overlay_nightly_3d7020db_fsadmit)",
        )
    )
    return {TIERING: patched, "PATCH.diff": patch}


def main() -> int:
    check = "--check" in sys.argv[1:]
    stale = []
    for rel, text in build().items():
        target = HERE / rel
        current = target.read_text(encoding="utf-8") if target.exists() else None
        if current == text:
            continue
        if check:
            stale.append(rel)
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("w", encoding="utf-8", newline="\n") as f:
            f.write(text)
        print(f"wrote {rel} sha256={_sha(text)[:12]}")
    if check:
        if stale:
            print("STALE: " + ", ".join(stale))
            return 1
        print("materialized files match port.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
