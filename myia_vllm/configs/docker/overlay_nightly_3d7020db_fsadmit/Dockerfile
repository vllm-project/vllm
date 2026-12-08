# Overlay image: the newest published vLLM base (nightly 3d7020db, upstream
# commit 3d7020db2ea8e435eee38150c48bb758d9e34749, 2026-12-03T07:20Z) plus
# the fs-tier write-admission filter (jsboige/vllm#198 Phase 1a, first shipped
# on v0.32.0 as overlay_v0320_fsadmit, PR #202; re-shipped on v0.34.0 as
# overlay_v0340_fsadmit, PR #589).
#
# There is NO v0.35.0 image on Docker Hub (checked 2026-12-03: v0.35.0 and
# v0.34.1 both 404), so this base is a NIGHTLY: it is pinned by digest here,
# but a nightly tag is garbage-collected in ~5 days. Keeping the tar backup
# is what makes the deployment reproducible; the digest alone is not.
#
# What the filter changes (README.md has the full design): cascades to
# STORAGE (fs/SSD) secondary tiers are frequency-gated -- a chunk is written
# to fs only once it has been found (lookup HIT) in the primary/RAM tier at
# least MYIA_FS_ADMIT_MIN_HITS times (default 2). A refused store costs a
# recompute later, never wrong output.
#
#   MYIA_FS_ADMIT_MIN_HITS=0 restores exact upstream write-through (rollback
#   switch, read once at manager construction: needs a container recreate).
#   MYIA_FS_ADMIT_GDN_LATEST=1 only logs (documented no-op stub).
#
# This overlay carries NO tiering-race fix: upstream reimplemented that
# guarantee in this base (the connector holds the manager's lock for the
# whole schedule() step, "Manager exclusion", and commit_hits() refuses a
# set whose keys were evicted). tests/test_step_commit_protection.py pins
# that behaviour, so a future base that drops it fails the suite.
#
# The build fails unless the base's tiering/manager.py is byte-identical to
# the blob this port was written against, and unless the upstream guarantee
# markers are present in the installed tree.

FROM vllm/vllm-openai@sha256:4d062f862c8e905f99e5a0927d2833d042982e39e0ae2287b50e2500d0532cca

COPY vllm/v1/kv_offload/tiering/manager.py /tmp/overlay/tiering_manager.py

RUN set -eu; \
    VLLM_DIR="$(python3 -c 'import os, vllm; print(os.path.dirname(vllm.__file__))')"; \
    TARGET="$VLLM_DIR/v1/kv_offload/tiering/manager.py"; \
    echo "bc05ea0e9826c7adb2ecee2d5bad1e25fe0e5806b9e376b8e795505661cdd449  $TARGET" | sha256sum -c -; \
    install -m 644 /tmp/overlay/tiering_manager.py "$TARGET"; \
    python3 -m py_compile "$TARGET"; \
    python3 -c "\
import os, vllm; \
d = os.path.dirname(vllm.__file__); \
t = open(os.path.join(d, 'v1/kv_offload/tiering/manager.py'), encoding='utf-8').read(); \
s = open(os.path.join(d, 'distributed/kv_transfer/kv_connector/v1/offloading/scheduler.py'), encoding='utf-8').read(); \
assert '_record_fs_admit_hit' in t, 'fs-admit filter missing'; \
assert '_filter_fs_admitted' in t, 'fs-admit filter missing (filter)'; \
assert '_fs_admit_store_keys' in t, 'fs-admit filter missing (gate)'; \
assert '_cascade_existing_chunks_to_request_level_tiers' in t, 'second cascade site missing'; \
assert 'commit_hits' in s, 'upstream refuse-and-recompute missing'; \
assert 'Manager exclusion' in s, 'upstream step region missing'; \
print('overlay asserts OK: fs-admit on the nightly base')"; \
    rm -f /tmp/overlay/tiering_manager.py; rmdir /tmp/overlay

LABEL org.myia.overlay="nightly-3d7020db-fsadmit" \
      org.myia.base="vllm/vllm-openai@sha256:4d062f862c8e905f99e5a0927d2833d042982e39e0ae2287b50e2500d0532cca" \
      org.myia.includes="fs-admit (issue #198, PR #202, PR #589) on upstream nightly 3d7020db"
