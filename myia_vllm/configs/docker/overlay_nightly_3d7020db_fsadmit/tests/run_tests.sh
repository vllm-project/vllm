#!/bin/bash
# Test runner for overlay_nightly_3d7020db_fsadmit. Runs INSIDE a throwaway
# CPU-only container (no --gpus): never against the production container.
#
#   run_tests.sh admission           # tests/test_fs_admission.py
#   run_tests.sh contract            # tests/test_step_commit_protection.py
#   run_tests.sh deploy              # tests/test_profile_tier_config.py
#   run_tests.sh tier                # our fs tier module (myia_vllm/kv_tier)
#   run_tests.sh upstream <label>    # upstream tests/v1/kv_offload (+ connector unit)
#
# Verdicts (2026-12-03, both images):
#   admission : PASS (10) on the overlay image, the filter-on tests FAIL on
#               the stock nightly (upstream write-through cascades the first
#               store -- the behaviour the overlay removes).
#   contract  : PASS (3) on BOTH the stock nightly and the overlay image -- it
#               pins upstream's own guarantee, which is why this overlay
#               carries no tiering-race fix.
#   deploy    : PASS (2) on BOTH the stock nightly, the overlay image and the
#               v0.34.0 image prod runs: the profile's tier JSON still builds.
#   tier      : PASS (9) on all three images.
#   upstream  : the overlay's failure set is the stock nightly's plus exactly
#               two tests that assert the write-through the overlay removes
#               (test_fs_tier.py::test_cascade_store_emits_fs_event_through_
#               tiering_manager, test_tiering_offloading.py::test_cascade_
#               store_feeds_backpressure_only_written_bytes); both pass on
#               the overlay with MYIA_FS_ADMIT_MIN_HITS=0. The rest of the
#               suite needs a GPU in this container (168 failed / 45 errors
#               on BOTH images) -- those are not verdicts.
#
# Host-side driver (Git Bash: MSYS_NO_PATHCONV=1 keeps container paths intact):
#   O=<repo>/myia_vllm/configs/docker/overlay_nightly_3d7020db_fsadmit
#   K=<repo>/myia_vllm/kv_tier
#   R=<scratch>/upstream_tests   (see below)
#   P=<repo>/myia_vllm/configs/docker/profiles   (suite `deploy` only)
#   MSYS_NO_PATHCONV=1 docker run --rm --entrypoint bash -e CUDA_VISIBLE_DEVICES= \
#     -v "$O:/work:ro" -v "$K:/opt/kv_tier:ro" -v "$R:/upstream:ro" -v <scratch>/out:/out \
#     -v "$P:/profiles:ro" \
#     [-e MYIA_FS_ADMIT_MIN_HITS=0] \
#     <image> /work/tests/run_tests.sh admission
#
# <scratch>/upstream_tests is extracted from the commit the port reads:
#   git -c core.autocrlf=false archive --format=tar -o nightly.tar \
#     3d7020db2ea8e435eee38150c48bb758d9e34749 tests/v1/kv_offload tests/v1/kv_connector
#   tar --force-local -xf nightly.tar -C <scratch>/upstream_tests
#   git show 3d7020db2ea8…:tests/__init__.py    > <scratch>/upstream_tests/tests/__init__.py
#   git show 3d7020db2ea8…:tests/v1/__init__.py > <scratch>/upstream_tests/tests/v1/__init__.py
# (tests/conftest.py is deliberately NOT extracted: the top-level one pulls
# the whole model-test stack.)
set -u
SUITE="${1:?suite: admission|contract|deploy|tier|upstream}"
LABEL="${2:-run}"
export CUDA_VISIBLE_DEVICES=""
python3 -c "import pytest" 2>/dev/null || pip install -q pytest >/dev/null 2>&1
echo "=== suite=$SUITE label=$LABEL MYIA_FS_ADMIT_MIN_HITS=${MYIA_FS_ADMIT_MIN_HITS:-<unset, default 2>}"
case "$SUITE" in
  admission|contract)
    cd /work/tests || exit 2
    if [ "$SUITE" = admission ]; then F=test_fs_admission.py; else F=test_step_commit_protection.py; fi
    python3 -m pytest -q -p no:cacheprovider -rfE "$F"
    ;;
  deploy)
    [ -f /profiles/medium-swift15-27b-fstier.yml ] || {
      echo "suite deploy needs myia_vllm/configs/docker/profiles mounted at /profiles" >&2
      exit 2
    }
    cd /work/tests || exit 2
    python3 -m pytest -q -p no:cacheprovider -rfE test_profile_tier_config.py
    ;;
  tier)
    cd /opt/kv_tier || exit 2
    python3 -m pytest -q -p no:cacheprovider -rfE test_lru_fs_tier.py
    ;;
  upstream)
    cd /upstream || exit 2
    python3 -m pytest -q -p no:cacheprovider -rfE tests/v1/kv_offload \
      tests/v1/kv_connector/unit/offloading_connector \
      --junitxml="/out/$LABEL.xml"
    ;;
  *)
    echo "unknown suite $SUITE" >&2
    exit 2
    ;;
esac
