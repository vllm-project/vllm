#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# Build and promote ROCm images via docker/docker-bake-rocm.hcl.
# Pushes only to $ROCM_CI_REPO and the BuildKit cache that goes with it.
#
# Usage: build.sh <stack> <mode>
#
# Modes:
#   keys     Print current Ks/Kr keys and whether their images exist (on-call debug).
#   base     Ensure stack, runtime and test-deps images exist; write their refs to Buildkite metadata.
#   ci       Build and push this build's per-commit test image.
#   release  Release image + wheels from source into the release repo (release pipeline, AWS agents).
#   release-base  Only the release stack and runtime (a serialized step, so one run builds a new key).
#   promote  Copy the stack, runtime and test-deps images a PR's CI built into the trusted repo
#            (after a trusted /ci run or approval), so main reuses them instead of rebuilding them.
#   check    Fail a PR to main whose new stack is not in the trusted repo yet (exit 3), or
#            whose merge base is behind a stack change on main (exit 4: merge main).
#
# Stack: rocm (TheRock ROCm 10). Force a stack rebuild: bump ARG REFRESH
#        in docker/Dockerfile.rocm_base
# ROCm tip-of-tree (ROCM_TOT=1, an untrusted scheduled build of main): base builds the stack from
#   TheRock's newest complete nightly (select_rocm_nightly.py; ROCM_TOT_DATE=YYYYMMDD pins one).
#
# Trust: ROCM_CI_REPO is set by ci-infra (CI) or release-pipeline.yaml (release).
#   Trusted main builds: rocm/vllm-ci
#   PR / fork builds:    rocm/vllm-dev    (pr<N>- tags and caches; trusted builds never read it,
#                                          except promote: images a trusted user vouched for)
#   Other untrusted:     rocm/vllm-dev    (br-<branch>-<hash>- tags: nightlies, branch builds; they
#                                          push these but never read them back, reuse only
#                                          rocm/vllm-ci images and cache, and write no cache)
#   Release pipeline:    its ECR repo     (never reads rocm/vllm-ci or its cache: it builds the
#                                          stack and runtime from source, with only its own ECR cache;
#                                          csrc objects come from the shared S3 sccache, as in CUDA)
# Every untrusted build has the same rocm/vllm-dev credentials, so the prefixes keep names apart but
# isolate nothing: any PR can overwrite another PR's tags and caches. Isolating PRs from each other
# would take per-namespace credentials (ci-infra). The per-commit test image ($REPO:build-<id>) is
# still pulled by tag, so a nightly's is PR-writable too until ci-infra pulls it by digest.
# ROCM_CI_TRUSTED_REPO / ROCM_CI_CACHE_REPO only point a local run at a sandbox registry.
set -euo pipefail

# ---------------------------------------------------------------------------
# Arguments and trust
# ---------------------------------------------------------------------------
STACK=$1
MODE=$2
REPO=${ROCM_CI_REPO:?ROCM_CI_REPO must be set (by ci-infra or release-pipeline.yaml)}
TRUSTED=${ROCM_CI_TRUSTED_REPO:-rocm/vllm-ci}
if [[ ${ROCM_TOT:-0} == 1 ]]; then   # a stack no trusted or release image may hold
  [[ $MODE != release* && $REPO != "$TRUSTED" ]] \
    || { echo "ROCM_TOT=1 builds only untrusted CI images, not $MODE into $REPO" >&2; exit 2; }
  [[ ${AITER_NIGHTLY:-0} != 1 && -z ${AITER_SPEC:-} ]] \
    || { echo "ROCM_TOT=1 cannot be combined with the AITER nightly (AITER_NIGHTLY, AITER_SPEC)" >&2; exit 2; }
fi

# promote and check run in every nightly, as optional steps: without a request (promote) or a PR
# to main (check), leave before the builder, the build context and the tag fetch.
MAIN=${BUILDKITE_PIPELINE_DEFAULT_BRANCH:-main}
if [[ $MODE == check && ( ${BUILDKITE_PULL_REQUEST:-false} == false
      || ${BUILDKITE_PULL_REQUEST_BASE_BRANCH:-$MAIN} != "$MAIN" ) ]]; then
  echo "Not a PR to $MAIN: nothing to check" >&2; exit 0
fi
if [[ $MODE == promote ]]; then
  [[ -n ${ROCM_PROMOTE_PR:-} ]] || { echo "No ROCm image cache request: nothing to promote" >&2; exit 0; }
  # Only a build created through the API (the cache workflow), not one a trigger step started:
  # Buildkite sets both, and a build's env cannot override them. This guards builds of main
  # commits only: a build of another commit runs its own build.sh.
  [[ ${BUILDKITE_SOURCE:-} == api && -z ${BUILDKITE_TRIGGERED_FROM_BUILD_ID:-} ]] \
    || { echo "promote runs only in a build created through the API" >&2; exit 2; }
  [[ $ROCM_PROMOTE_PR =~ ^[0-9]+$ && ${ROCM_PROMOTE_SHA:-} =~ ^[0-9a-f]{40}$ ]] \
    || { echo "ROCM_PROMOTE_PR or ROCM_PROMOTE_SHA is malformed" >&2; exit 2; }
  [[ $REPO == "$TRUSTED" ]] || { echo "promote only pushes to $TRUSTED" >&2; exit 2; }
fi

export STACK PUSH=true
export CACHE=${ROCM_CI_CACHE_REPO:-rocm/vllm-ci-cache}  # every CI build reads the trusted cache
export CACHE_TO=$CACHE:                     # ref prefix trusted builds write (HCL appends <stack>-<name>)
export BUILDKIT_PROGRESS=${BUILDKIT_PROGRESS:-plain}  # TTY progress redraws bloat CI logs

# PR builds write to a per-PR cache and prefix their image tags. The release pipeline's agents
# cannot write rocm/vllm-ci or its cache: release writes its images and its own cache to $REPO,
# so the next release reuses this one's all-arch compile.
PFX="" OWN=true
if [[ $MODE == release* ]]; then
  CACHE="" CACHE_TO=$REPO:cache-   # and reads only that cache: CI agents also run PR code
elif [[ $REPO != "$TRUSTED" ]]; then
  if [[ ${BUILDKITE_PULL_REQUEST:-false} != false ]]; then
    PFX="pr$BUILDKITE_PULL_REQUEST-" CACHE_TO=$REPO:cache-$PFX
  else   # not a PR (AITER nightly, branch or manual builds): one namespace per branch
    br=${BUILDKITE_BRANCH:-local}   # the hash keeps e.g. feat/x and feat-x apart
    PFX="br-$(printf %s "$br" | tr -c 'A-Za-z0-9.-' - | cut -c1-40)-$(printf %s "$br" | sha256sum | cut -c1-8)-"
    CACHE_TO="" OWN=false   # any PR can write rocm/vllm-dev: never read back from it
  fi
  # Only the compile stages' cache: everything else is cheap or in the trusted cache.
  export CACHE_CI=false
fi

# Stack Dockerfile — literal path used by ci-infra ci_selector (images.py).
case $STACK in
  rocm) SDF=docker/Dockerfile.rocm_base ;;
  *) echo "Unknown stack: $STACK" >&2; exit 2 ;;
esac

# ---------------------------------------------------------------------------
# BuildKit builder
# ---------------------------------------------------------------------------
# Prefer the host buildkitd (it has its own GC policy and cache). Fall back
# to a docker-container builder if no socket is present. Release RUN steps must reach EC2 IMDS
# for sccache's S3 credentials: their fallback builder uses the host network, under its own name.
B=vllm-rocm net=()
[[ $MODE == release* ]] && B=vllm-rocm-release net=(--driver-opt network=host)
if [[ $MODE != check ]]; then   # check only reads the registry
if ! docker buildx inspect "$B" >/dev/null 2>&1; then
  if [[ -S /run/buildkit/buildkitd.sock ]]; then
    drv=(--driver remote unix:///run/buildkit/buildkitd.sock)
  else
    drv=(--driver docker-container "${net[@]}" \
      ${BUILDKITD_CONFIG:+--buildkitd-config "$BUILDKITD_CONFIG"})
  fi
  # || inspect: tolerate a race where another job created it between the check and create.
  docker buildx create --name "$B" "${drv[@]}" >/dev/null \
    || docker buildx inspect "$B" >/dev/null
fi
export BUILDX_BUILDER=$B
docker buildx version
fi

# ---------------------------------------------------------------------------
# Build context — an export of HEAD
# ---------------------------------------------------------------------------
# Bake builds .rocm-src, not the checkout: the content keys below hash HEAD, and BuildKit keys
# COPY on file modes, which drift on shared agents. umask 022 gives every agent git's modes.
[[ $(git rev-parse HEAD) == $(git rev-parse "${BUILDKITE_COMMIT:-HEAD}^{commit}") ]] \
  || { echo "HEAD is not BUILDKITE_COMMIT ($BUILDKITE_COMMIT)" >&2; exit 1; }
if [[ $MODE != promote && $MODE != check ]]; then   # no context, no version
umask 022
rm -rf .rocm-src && mkdir .rocm-src
git archive HEAD | tar -x --no-same-permissions -C .rocm-src -f -
export CONTEXT=.rocm-src

# ---------------------------------------------------------------------------
# Git tags — required by the version stage
# ---------------------------------------------------------------------------
# setuptools_scm needs a reachable v* tag. Agents clone without tags, partially
# and with their objects in a host mirror (--reference) that the build context
# cannot see; --force updates tags that moved (e.g. a re-tag after a release
# candidate). The context has no .git: the version stage reads .git_archival.txt.
git fetch -q --force --tags --filter=tree:0 origin
git describe --tags --match 'v[0-9]*' >/dev/null 2>&1 \
  || git fetch -q --unshallow --filter=tree:0 origin
printf 'node: %s\nnode-date: %s\ndescribe-name: %s\n' "$(git rev-parse HEAD)" \
  "$(git log -1 --format=%cI)" "$(git describe --tags --long --abbrev=40 --match 'v[0-9]*')" \
  > .rocm-src/.git_archival.txt
fi

# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------

# digest <ref>
#   Print the sha256 digest of <ref>. Returns 1 if the tag does not exist.
#   The "Digest:" line of the plain output is parsed and validated (as the old CI
#   scripts did): --format output and stray stderr are not safe to splice into a ref.
#   Any other registry error, after retries, exits 75 (the steps retry it); in a $()
#   subshell that becomes the substitution's status, which ensure() and set -e pass on.
digest() {
  local out rc d try
  for try in 1 2 3; do
    rc=0
    out=$(docker buildx imagetools inspect "$1" 2>&1) || rc=$?
    d=$(awk '$1 == "Digest:" { print $2; exit }' <<<"$out")
    if ((rc == 0)) && [[ $d =~ ^sha256:[0-9a-f]{64}$ ]]; then echo "$d"; return 0; fi
    if ((rc != 0)) && grep -qiE 'manifest unknown|no such manifest|name unknown|not found|does not exist' <<<"$out"; then
      return 1
    fi
    ((try == 3)) || sleep 5
  done
  echo "registry error for $1 (exit $rc): $out" >&2
  exit 75
}

# label <ref> <key>  — read one image label
label() { docker buildx imagetools inspect "$1" \
            --format "{{index .Image.Config.Labels \"$2\"}}"; }

# bake <targets...>  — invoke docker buildx bake with the project HCL
bake()   { docker buildx bake -f docker/docker-bake-rocm.hcl "$@"; }

# infra_failure <bake-log>  — whether a failed bake hit a fault outside the recipe, which a
# retried step can get past: a package mirror still failing after apt's own retries.
infra_failure() {
  grep -aqE 'E: Failed to fetch [^ ]+ +(408|429|50[0-4]) ' "$1"
}

# meta <get|set> <key> [value]  — Buildkite build metadata
meta()   { buildkite-agent meta-data "$@"; }

# pushed <bake-metadata-file> <target>  — the digest that bake pushed for <target>
pushed() {
  local d
  d=$(awk -F'"' -v t="$2" '/^  "/ { k = $2 } k == t && $2 == "containerimage.digest" { print $4 }' "$1")
  [[ $d =~ ^sha256:[0-9a-f]{64}$ ]] && echo "$d"
}

# ---------------------------------------------------------------------------
# Content keys
# ---------------------------------------------------------------------------
# Ks (stack key): hash of the stack Dockerfile + tools/vllm-rocm/amdsmi + therock_wheels.py.
#   A Ks cache miss triggers a full stack rebuild (hours).
# Kr (runtime key): Ks + the portion of Dockerfile.rocm above the per-commit
#   marker + all pip requirement files.
#   A Kr cache miss triggers a runtime rebuild (minutes).

_trw=$( [[ $STACK == rocm ]] && echo tools/vllm-rocm/therock_wheels.py || true )
# keys_at <rev>  — print "Ks Kr" for the files at <rev>. In $(), set -e is off: failures are returned.
keys_at() {
  local rev=$1 Ks Kr
  # The layer format (compression, and mtimes as built: see the bake file) is part of every image's
  # identity: an image left in an older format would hand later builds a second copy of the same layers.
  Ks=$( { echo "layers: zstd-3, mtimes kept"; git ls-tree "$rev" -- "$SDF" tools/vllm-rocm/amdsmi/amdsmi_wrapper.patch tools/vllm-rocm/amdsmi/pyproject.toml ${_trw:+"$_trw"}; } | sha256sum | cut -c1-16) \
    || return 1
  Kr=$(
    {
      echo "$Ks"
      git show "$rev:docker/Dockerfile.rocm" | sed -n '1,/^# ==== per-commit stages/p' || exit 1
      git ls-tree "$rev" -- \
        requirements/common.txt \
        requirements/rocm.txt \
        requirements/test/rocm.txt \
        rust-toolchain.toml \
        tests/vllm_test_utils \
        tools/install_torchcodec_rocm.sh
    } | sha256sum | cut -c1-16
  ) || return 1
  echo "$Ks $Kr"
}
keys=$(keys_at HEAD) || { echo "cannot compute the image keys of HEAD" >&2; exit 1; }
read -r Ks Kr <<<"$keys"
# ROCm tip-of-tree: the nightly's build args, and keys that are never main's, so the build neither
# reuses nor waits for main's images (MAIN_TAGS keeps main's keys).
export ROCM_STACK_ARGS='{}'
if [[ ${ROCM_TOT:-0} == 1 && ( $MODE == base || $MODE == keys ) ]]; then
  tot_note=$(mktemp)
  ROCM_STACK_ARGS=$(python3 -I .buildkite/scripts/rocm/select_rocm_nightly.py \
    --annotation-file "$tot_note" ${ROCM_TOT_DATE:+--date "$ROCM_TOT_DATE"}) \
    || { rc=$?; rm -f "$tot_note"; exit $rc; }
  [[ $ROCM_STACK_ARGS =~ \"ROCM_SDK_VERSION\":\ \"[0-9.]+a([0-9]{8})\" ]] \
    || { echo "no nightly ROCM_SDK_VERSION in '$ROCM_STACK_ARGS'" >&2; rm -f "$tot_note"; exit 1; }
  Ks+=-tot${BASH_REMATCH[1]} Kr+=-tot${BASH_REMATCH[1]}
  [[ $MODE != base ]] \
    || buildkite-agent annotate --style info --context rocm-tot <"$tot_note" || true
  rm -f "$tot_note"
fi

# An untrusted base build whose keys are those of its merge base with main shares main's images.
# Main's own CI build makes them (main's base builds run one at a time: see the concurrency group
# in hardware_tests/amd.yaml), so such a build waits for them instead of building the same images
# in parallel. MAIN_TAGS lists those tags; it stays empty when main cannot be read.
MAIN_TAGS=""
if [[ $MODE == base && $REPO != "$TRUSTED" ]] \
    && git fetch -q --filter=tree:0 origin "$MAIN" \
    && mb=$(git merge-base HEAD FETCH_HEAD) && [[ -n $mb ]] \
    && keys=$(keys_at "$mb") && read -r mKs mKr <<<"$keys"; then
  MAIN_TAGS="stack-$STACK-$mKs runtime-$STACK-$mKr test-deps-$STACK-$mKr"
fi
echo "build.sh $STACK $MODE: repo=$REPO trusted=$TRUSTED Ks=$Ks Kr=$Kr"

# ---------------------------------------------------------------------------
# ensure <bake-target> <tag-suffix> [<sibling-suffix>]
# ---------------------------------------------------------------------------
# Resolve a content-keyed image without building if it already exists.
# Resolution order:
#   1. Trusted registry (rocm/vllm-ci:<tag>) — safe for any CI build to reuse. Not for release:
#      CI agents also run PR code, so release never ships an image it did not build itself.
#   2. This repo's own tag ($REPO:$PFX<tag>) — PR builds and the release pipeline write here.
#      Not for other untrusted builds (OWN=false): a PR could have pushed it.
#   3. Main's key (MAIN_TAGS, untrusted base builds): wait for main's build of it, within a deadline.
#   4. Otherwise: build via bake and push.
# A <sibling-suffix> means the image only counts as present when the sibling
# tag also exists (used by stack: must have both the image and -wheels); then
# both pinned refs are printed, space-separated.
ensure() {
  local target=$1 tag=$2 sibling=${3:-} ref d ds refs rc mf log hb=""
  refs=()
  [[ $MODE == release* || $REPO == "$TRUSTED" ]] || refs=("$TRUSTED:$tag")
  [[ $OWN == false ]] || refs+=("$REPO:$PFX$tag")

  for ref in "${refs[@]}"; do
    if d=$(digest "$ref") && { [[ -z $sibling ]] || ds=$(digest "$ref$sibling"); }; then
      echo "Reusing $ref@$d" >&2
      echo "$ref@$d${sibling:+ $ref$sibling@$ds}"
      return 0
    else
      rc=$?; ((rc == 1)) || return $rc   # a registry error is not a miss
    fi
  done

  if [[ " $MAIN_TAGS " == *" $tag "* ]]; then
    if ref=$(wait_for_trusted "$tag" "$sibling"); then
      echo "$ref"
      return 0
    else
      rc=$?; ((rc == 1)) || return $rc   # a registry error is not a miss
    fi
  fi

  # Not found — build and push.
  ref=$REPO:$PFX$tag
  echo "--- :docker: Building $target as $ref" >&2
  # A trusted base build marks the image it is building, so builds waiting for it know it is
  # coming. The mark is refreshed until the bake ends; its output stays out of $(ensure ...).
  if [[ $MODE == base && $REPO == "$TRUSTED" ]]; then
    heartbeat "$tag"
    local owner=$BASHPID
    ( while sleep "${ROCM_HEARTBEAT_SECONDS:-300}" && kill -0 "$owner" 2>/dev/null; do
        heartbeat "$tag"
      done ) >/dev/null 2>&1 &
    hb=$!
  fi
  # Explicit checks: $(ensure ...) runs in a subshell, where set -e does not apply.
  mf=$(mktemp)
  log=$(mktemp)
  rc=0
  TAG=$ref bake --metadata-file "$mf" "$target" 2>&1 | tee "$log" >&2 || rc=$?
  [[ -z $hb ]] || kill "$hb" 2>/dev/null || true
  if ((rc != 0)); then
    rm -f "$mf"
    if infra_failure "$log"; then
      rm -f "$log"; echo "building $ref hit an infrastructure fault; retry the step" >&2; return 75
    fi
    rm -f "$log"; echo "building $ref failed" >&2; return 1
  fi
  rm -f "$log"
  # The digests this bake pushed (base: stack-<stack>, stack-wheels), not the tags', which by now
  # may hold a concurrent build's push of the same key.
  if ! d=$(pushed "$mf" "${target/#base/stack-$STACK}") \
      || { [[ -n $sibling ]] && ! ds=$(pushed "$mf" stack-wheels); }; then
    rm -f "$mf"; echo "bake recorded no digest for $ref" >&2; return 1
  fi
  rm -f "$mf"
  # promote copies only images this job pushed, and a runtime or test-deps only if this job
  # also pushed the image it was built on: other PRs' CI can push to this PR's tags first, and
  # metadata outlives a retried job. A new stack voids what an earlier attempt recorded on another.
  local parent=none
  case $MODE/$target in
    base/base)
      { meta set "rocm-$STACK-runtime-built" none && meta set "rocm-$STACK-test-deps-built" none; } \
        || return 75
      parent= ;;
    base/runtime) parent=base ;;
    base/test-deps) parent=runtime ;;
  esac
  if [[ -z $parent ]] || grep -qsx "$parent" "$BUILT_HERE"; then
    meta set "rocm-$STACK-${target/#base/stack}-built" "$ref@$d${sibling:+ $ref$sibling@$ds}" || return 75
    echo "$target" >>"$BUILT_HERE"
  fi
  echo "$ref@$d${sibling:+ $ref$sibling@$ds}"
}

# heartbeat <tag>  — mark <tag> as being built: push $TRUSTED:building-<tag>, a label-only image
#   holding the current time. Best effort: a missed beat only makes waiting builds build it too.
HEARTBEAT_LABEL=ai.vllm.rocm.heartbeat
heartbeat() {
  printf 'FROM scratch\nLABEL %s=%s\n' "$HEARTBEAT_LABEL" "$(date +%s)" \
    | docker buildx build -q --provenance=false --output "type=registry,name=$TRUSTED:building-$1" - \
      >/dev/null 2>&1 || true
}

# wait_for_trusted <tag> [<sibling-suffix>]
#   Poll the trusted registry for <tag>; print its pinned ref(s) as ensure() does, or return 1 to
#   build it here. Waits only while main's build of <tag> is alive: its heartbeat is at most
#   ROCM_HEARTBEAT_STALE_MINUTES (default 15) old. Without one, it gives main's build
#   ROCM_TRUSTED_START_GRACE_MINUTES (default 10) to start, once per build: after a wait finds
#   main not building, later images get no grace. ROCM_TRUSTED_WAIT_MINUTES (default 300) bounds
#   all waits of a build together. It is reached only while main's mark stays fresh (a hung build,
#   or a planted mark), and a stack built after it may not fit the step's 540-min timeout.
WAIT_UNTIL=$(( $(date +%s) + ${ROCM_TRUSTED_WAIT_MINUTES:-300} * 60 ))
NO_MAIN_BUILD=$(mktemp -u)   # a file, not a variable: each ensure() runs in its own subshell
BUILT_HERE=$(mktemp -u)      # the targets this job built, likewise
trap 'rm -f "$NO_MAIN_BUILD" "$BUILT_HERE"' EXIT
wait_for_trusted() {
  local tag=$1 sibling=${2:-} ref=$TRUSTED:$1 d ds rc beat now start
  local stale=$(( ${ROCM_HEARTBEAT_STALE_MINUTES:-15} * 60 ))
  local grace=$(( ${ROCM_TRUSTED_START_GRACE_MINUTES:-10} * 60 ))
  [[ ! -e $NO_MAIN_BUILD ]] || grace=0
  start=$(date +%s)
  echo "--- :hourglass: $tag is main's; waiting for main's build to push $ref" >&2
  while (( $(date +%s) < WAIT_UNTIL )); do
    if d=$(digest "$ref") && { [[ -z $sibling ]] || ds=$(digest "$ref$sibling"); }; then
      echo "Main's build pushed $ref@$d" >&2
      echo "$ref@$d${sibling:+ $ref$sibling@$ds}"
      return 0
    else
      rc=$?; ((rc == 1)) || return $rc
    fi
    now=$(date +%s)
    beat=$(label "$TRUSTED:building-$tag" "$HEARTBEAT_LABEL" 2>/dev/null) || beat=""
    if ! { [[ $beat =~ ^[0-9]+$ ]] && (( now - beat <= stale )); } && (( now - start >= grace )); then
      echo "No build of $ref in progress (no heartbeat in the last $((stale / 60)) min); building it here" >&2
      : >"$NO_MAIN_BUILD"
      return 1
    fi
    sleep "${ROCM_TRUSTED_POLL_SECONDS:-120}"
  done
  echo "$ref did not appear in time; building it here" >&2
  return 1
}

# load — read stack/runtime refs from Buildkite metadata (written by base mode).
load() {
  STACK_IMAGE=$(meta get "rocm-$STACK-stack")
  STACK_WHEELS=$(meta get "rocm-$STACK-stack-wheels")
  RUNTIME=$(meta get "rocm-$STACK-runtime")
  TEST_DEPS=$(meta get "rocm-$STACK-test-deps")
  export STACK_IMAGE STACK_WHEELS RUNTIME TEST_DEPS
  for ref in "$STACK_IMAGE" "$STACK_WHEELS" "$RUNTIME" "$TEST_DEPS"; do
    [[ $ref =~ @sha256:[0-9a-f]{64}$ ]] || { echo "not a pinned image ref in the metadata: '$ref'" >&2; exit 1; }
  done
}

# ---------------------------------------------------------------------------
# Mode dispatch
# ---------------------------------------------------------------------------
case $MODE in

  keys)
    # Print current content keys and registry status (useful for on-call triage).
    at=$TRUSTED:
    [[ ${ROCM_TOT:-0} != 1 ]] || at=$REPO:$PFX
    for t in "stack-$STACK-$Ks" "runtime-$STACK-$Kr" "test-deps-$STACK-$Kr"; do
      d=$(digest "$at$t") || { (($? == 1)) || exit 75; d=MISSING; }
      echo "$t  $d"
    done
    ;;

  base)
    # Ensure the stack and runtime images exist; record their digests in metadata
    # so the ci mode can pull them without re-resolving.
    # The "base" bake group builds the stack and its -wheels sibling together.
    STACK_IMAGE=$(ensure base "stack-$STACK-$Ks" -wheels)
    STACK_WHEELS=${STACK_IMAGE#* } STACK_IMAGE=${STACK_IMAGE%% *}
    export STACK_IMAGE
    RUNTIME=$(ensure runtime "runtime-$STACK-$Kr")
    export RUNTIME
    TEST_DEPS=$(ensure test-deps "test-deps-$STACK-$Kr")

    meta set "rocm-$STACK-stack"        "$STACK_IMAGE"
    meta set "rocm-$STACK-runtime"      "$RUNTIME"
    meta set "rocm-$STACK-test-deps"    "$TEST_DEPS"
    meta set "rocm-$STACK-stack-wheels" "$STACK_WHEELS"
    echo "stack=$STACK_IMAGE runtime=$RUNTIME test-deps=$TEST_DEPS stack-wheels=$STACK_WHEELS"
    ;;

  ci)
    # Build and push the per-commit test image for GPU test steps.
    load
    export TAG=$REPO:build-$BUILDKITE_BUILD_ID
    # AITER nightly (AITER_NIGHTLY=1 from the schedule): the test stage installs the newest
    # AITER nightly that fits the image; an AITER_SPEC in the environment pins one instead.
    rm -rf .rocm-wheel .rocm-kernel-map
    bake ci
    # For the python-only install test (run-amd-test.sh downloads it); not in the image.
    buildkite-agent artifact upload ".rocm-wheel/vllm-*.whl"
    # CI test selection (VLLM_KERNEL_SYMBOL_MAP=1, set by ci-infra): the kernel symbol map of this
    # build's csrc, from the build cache. Optional: a missing map never fails the image build.
    if [[ ${VLLM_KERNEL_SYMBOL_MAP:-0} == 1 ]]; then
      if bake kernel-symbol-map && [[ -s .rocm-kernel-map/kernel_symbol_map.rocm.json.gz ]] \
          && (cd .rocm-kernel-map && buildkite-agent artifact upload kernel_symbol_map.rocm.json.gz); then
        :
      else
        echo "ROCm kernel symbol map export or upload failed; continuing without it" >&2
      fi
    fi
    ;;

  check)
    # The "ROCm image cache" step: a PR that changes the stack waits for promote to copy its
    # stack into $TRUSTED, so main need not rebuild it after the merge. A convenience gate, not a
    # security boundary.
    git fetch -q --filter=tree:0 origin "$MAIN" \
      && main=$(git rev-parse FETCH_HEAD) && mb=$(git merge-base HEAD "$main") && [[ -n $mb ]] \
      || { echo "cannot read main's merge base" >&2; exit 1; }
    keys=$(keys_at "$mb") || { echo "cannot compute the keys of $mb" >&2; exit 1; }
    read -r mKs _ <<<"$keys"
    note() {
      if [[ -n ${1:-} ]]; then
        echo "$2" >&2
        buildkite-agent annotate --style "$1" --context rocm-image-cache "$2" || true
      else
        buildkite-agent annotation remove --context rocm-image-cache >/dev/null 2>&1 || true
      fi
    }
    if [[ $Ks == "$mKs" ]]; then
      echo "This PR does not change the ROCm stack" >&2; note; exit 0
    fi
    # The lines that make Ks (rocm_key_format in run_ci_command.py reads the same ones).
    keyfmt() {
      # shellcheck disable=SC2016  # sed matches a literal $STACK
      git show "$1:.buildkite/scripts/rocm/build.sh" \
        | sed -n '/^case \$STACK in/,/^esac/p;/^_trw=/,/^  Kr=/p' | grep -v '^[[:space:]]*#'
    }
    if ! bf=$(keyfmt "$mb") || ! hf=$(keyfmt HEAD) || ! tf=$(keyfmt "$main"); then
      echo "cannot read build.sh's stack key lines" >&2; exit 1
    fi
    # promote keys the stack with main's build.sh, so a PR that changes them is never cached.
    if [[ $hf != "$bf" ]]; then
      note info "ROCm image cache: this PR changes how images are keyed: $MAIN rebuilds the stack after merge"
      exit 0
    fi
    keys=$(keys_at "$main") || { echo "cannot compute the keys of $main" >&2; exit 1; }
    read -r tKs _ <<<"$keys"
    if [[ $tKs == "$Ks" && $tf == "$bf" ]]; then
      echo "$MAIN already has this PR's stack" >&2; note; exit 0
    fi
    # Main changed the stack or its key too: the merge gets a stack that no build of this PR made.
    if [[ $tKs != "$mKs" || $tf != "$bf" ]]; then
      note error "ROCm image cache: $MAIN changed the ROCm stack since this branch did. Merge $MAIN into this branch (a maintainer's /ci run does it), so CI builds and caches the combined stack."
      exit 4
    fi
    if d=$(digest "$TRUSTED:stack-$STACK-$Ks") && d=$(digest "$TRUSTED:stack-$STACK-$Ks-wheels"); then
      echo "$TRUSTED has this PR's stack" >&2; note
      meta set rocm-stack-cached true || exit 75   # run_ci_command.py rechecks it when main moves
      exit 0
    else
      rc=$?; ((rc == 1)) || exit $rc   # a registry error is not a miss
    fi
    note warning "ROCm image not cached yet: a maintainer must comment /ci run, or a trusted reviewer must approve this commit and comment /ci run. If an untrusted build pushed this stack first, bump ARG REFRESH."
    exit 3
    ;;

  promote)
    # ROCM_PROMOTE_IMAGES are the digests #ROCM_PROMOTE_PR's CI build of
    # ROCM_PROMOTE_SHA pushed. Copy them here under the keys main's keys_at gives that commit;
    # main reuses each once it gets that key. Like main's own images, they are keyed on their
    # inputs, not on build.sh or the bake file: a recipe change that must rebuild the stack bumps
    # ARG REFRESH. The runtime and test-deps are copied only over a parent of #ROCM_PROMOTE_PR's,
    # never over one main built: an existing tag holding the recorded digest is an earlier
    # attempt's copy, so a retry finishes the chain instead of stopping at it.
    git fetch -q origin "${ROCM_PROMOTE_SHA:?}"
    keys=$(keys_at "$ROCM_PROMOTE_SHA") || { echo "cannot compute the keys of $ROCM_PROMOTE_SHA" >&2; exit 1; }
    read -r pKs pKr <<<"$keys"
    copied=0
    for tag in "stack-$STACK-$pKs-wheels" "stack-$STACK-$pKs" \
        "runtime-$STACK-$pKr" "test-deps-$STACK-$pKr"; do   # the stack tag completes the pair
      stacked=0; [[ $tag == stack-* ]] && stacked=1
      ref=$(tr ' ' '\n' <<<"${ROCM_PROMOTE_IMAGES:-}" \
        | grep -xE "rocm/vllm-dev:pr$ROCM_PROMOTE_PR-$tag@sha256:[0-9a-f]{64}") || ref=""
      if d=$(digest "$TRUSTED:$tag"); then
        if [[ -n $ref && $d == "${ref#*@}" ]]; then
          echo "$TRUSTED:$tag already holds #$ROCM_PROMOTE_PR's image" >&2; copied=1
        else
          echo "$TRUSTED:$tag already exists" >&2; copied=0
        fi
        continue
      else
        rc=$?; ((rc == 1)) || exit $rc   # a registry error is not a missing tag
      fi
      ((stacked || copied)) || { echo "Not copying $tag over an image main built" >&2; break; }
      if [[ -z $ref ]]; then
        ((stacked)) || { echo "#$ROCM_PROMOTE_PR's CI recorded no $tag; main builds it" >&2; break; }
        echo "#$ROCM_PROMOTE_PR's CI recorded no $tag" >&2; exit 1
      fi
      echo "--- :docker: Copying $ref to $TRUSTED:$tag" >&2
      docker buildx imagetools create --prefer-index=false -t "$TRUSTED:$tag" "$ref" || exit 75
      copied=1
    done
    ;;

  release|release-base)
    # Build and push the release image + wheels into $REPO. The stack and runtime come from this
    # repo only (built here once per key, from the same Dockerfiles and keys CI tests), never from
    # rocm/vllm-ci or its cache.
    STACK_IMAGE=$(ensure base "stack-$STACK-$Ks" -wheels)
    STACK_WHEELS=${STACK_IMAGE#* } STACK_IMAGE=${STACK_IMAGE%% *}
    export STACK_IMAGE   # before ensure runtime: a runtime built here must use this stack
    RUNTIME=$(ensure runtime "runtime-$STACK-$Kr")
    [[ $MODE == release ]] || exit 0
    export STACK_WHEELS RUNTIME
    export TAG=$REPO:$STACK-$BUILDKITE_COMMIT

    # Resolve the vLLM version from the commit (setuptools_scm).
    PUSH=false bake version
    VLLM_VERSION=$(cat .rocm-version/vllm-version.txt)
    export VLLM_VERSION

    # Skip if this exact version was already released (handles rc → final re-tags).
    if digest "$TAG" >/dev/null \
        && [[ $(label "$TAG" org.opencontainers.image.version) == "$VLLM_VERSION" ]]; then
      echo "Release image $TAG already exists with version $VLLM_VERSION — skipping." >&2
      exit 0
    fi

    # Wheels first: their all-arch csrc compile is the long part, and vllm-openai reuses it.
    bake wheels openai-smoke
    # Alias the runtime as the -base tag (the base-nightly consumer reference).
    docker buildx imagetools create -t "$TAG-base" "$RUNTIME"
    # Push the vllm-openai tag last — its presence marks the set as complete.
    bake vllm-openai
    ;;

  *)
    echo "Unknown mode: $MODE" >&2
    exit 2
    ;;
esac
