# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The ROCm image keys in .buildkite/scripts/rocm/build.sh must cover every
build-context file the keyed Dockerfile parts read, or editing that file would
ship a stale image."""

import datetime
import hashlib
import importlib.util
import os
import subprocess
import time
import urllib.error
from pathlib import Path

import pytest
import regex as re

ROOT = Path(__file__).parents[2]
MARKER = "# ==== per-commit stages: nothing below is part of the runtime key ===="


def context_sources(dockerfile: str) -> set[str]:
    text = dockerfile.replace("\\\n", " ")
    srcs = set()
    for args in re.findall(r"^\s*(?:COPY|ADD)\s+(.*)$", text, re.M):
        words = [w for w in args.split() if not w.startswith("--")]
        if "--from=" not in args and not words[0].startswith("http"):
            srcs.update(words[:-1])
    for opts in re.findall(r"--mount=type=bind,(\S*)", text):
        kv = dict(o.partition("=")[::2] for o in opts.split(","))
        if "from" not in kv:
            srcs.add(kv.get("source", kv.get("src", ".")))
    return srcs


def key_paths(name: str, stack: str = "") -> set[str]:
    script = (ROOT / ".buildkite/scripts/rocm/build.sh").read_text()
    # keys_at() computes both keys, indented in its body.
    block_match = re.search(rf"^\s*{name}=\$\(.*?sha256sum", script, re.M | re.S)
    assert block_match is not None, f"{name}= block not found in build.sh"
    pattern = r"\b(?:requirements|tools|tests)/[\w./-]+|\brust-toolchain\.toml\b"
    paths = set(re.findall(pattern, block_match.group(0)))
    # therock_wheels.py is injected into Ks via a helper variable (rocm stack only)
    if name == "Ks" and stack == "rocm":
        m = re.search(r"_[Tt][Rr][Ww]=.*?tools/[\w./-]+", script, re.S)
        if m:
            paths.update(re.findall(r"\b(?:requirements|tools)/[\w./-]+", m.group(0)))
    return paths


def test_runtime_key_covers_runtime_inputs():
    dockerfile = (ROOT / "docker/Dockerfile.rocm").read_text()
    assert dockerfile.count(MARKER) == 1
    assert context_sources(dockerfile.split(MARKER)[0]) <= key_paths("Kr")


def test_stack_key_covers_stack_inputs():
    dockerfile = (ROOT / "docker/Dockerfile.rocm_base").read_text()
    assert context_sources(dockerfile) <= key_paths("Ks", stack="rocm")


def run_build(
    tmp_path: Path, mode: str = "ci", existing: tuple[str, ...] = (), **env: str
) -> tuple[int, str, list[str]]:
    """build.sh <mode> against fake git, docker and buildkite-agent; returns (status,
    stderr, calls). `existing` are the image refs the registry already has, each
    optionally followed by its digest (`ref sha256:...`).
    FAILURE=bake|missing|upload breaks the kernel symbol map; FAILURE=registry
    makes every registry lookup fail, FAILURE=pushed only lookups of pushed refs,
    FAILURE=appear those of APPEARS refs once they appear, FAILURE=fetch-main and
    FAILURE=merge-base the lookup of main. FAKE_CLOCK=<file> makes every `date` call
    advance a minute; REAL_SLEEP=1 makes `sleep` real."""
    (tmp_path / "docker").symlink_to(ROOT / "docker")
    (tmp_path / ".buildkite").symlink_to(ROOT / ".buildkite")
    fake = tmp_path / "bin"
    fake.mkdir()
    calls = tmp_path / "calls"
    calls.touch()
    registry = tmp_path / "registry"
    registry.write_text("".join(f"{ref}\n" for ref in existing))
    (tmp_path / "registry.beats").touch()
    # The merge base with main has the checkout's files, except where CHANGED names a
    # file (Dockerfile.rocm_base or requirements/rocm.txt) this branch changed, and
    # BUILD_SH_EDIT, a sed script this branch applied to build.sh. Main's tip has them
    # too, except where MAIN_CHANGED names a file main changed: to MAIN_BLOB, or to a
    # blob of its own, and MAIN_BUILD_SH_EDIT.
    (fake / "git").write_text(
        """#!/bin/bash
case $1 in
  describe) echo v0.0.0-0-g0 ;;
  rev-parse) [[ $2 == HEAD ]] && echo "${HEAD_REV:-c1}" || echo "${2%%^*}" ;;
  log) echo 0 ;;
  archive) tar -ch docker ;;
  fetch) [[ $FAILURE == fetch-main && " $* " == *" main "* ]] && exit 1 ;;
  merge-base) [[ $FAILURE == merge-base ]] && exit 1; echo mb ;;
  show)
    edit=""
    [[ $2 == HEAD:*/build.sh ]] && edit=$BUILD_SH_EDIT
    [[ $2 == FETCH_HEAD:*/build.sh ]] && edit=$MAIN_BUILD_SH_EDIT
    if [[ -n $edit ]]; then sed "$edit" "${2#*:}"; else cat "${2#*:}"; fi ;;
  ls-tree)
    for f in "${@:4}"; do
      [[ $2 == HEAD && " $CHANGED " == *" $f "* ]] && echo "100644 blob changed $f"
      [[ $2 == FETCH_HEAD && " $MAIN_CHANGED " == *" $f "* ]] \
        && echo "100644 blob ${MAIN_BLOB:-main} $f"
    done ;;
esac
exit 0
"""
    )
    (fake / "docker").write_text(
        """#!/bin/bash
[[ $1 == buildx ]] || exit 0
case $2 in
  inspect) [[ -z $NO_BUILDER ]] || exit 1 ;;
  create) echo "builder ${*:3}" >> "$CALLS" ;;
  build)  # build.sh's heartbeat: a label-only image pushed to type=registry,name=<ref>
    args="$*"; name=${args##*name=}; name=${name%% *}
    echo "heartbeat $name" >> "$CALLS"
    echo "$name $(sed -n 's/^LABEL [^=]*=//p')" >> "$REGISTRY.beats" ;;
  imagetools)
    if [[ $3 == inspect && $4 == *:building-* ]]; then
      echo "beat? $4" >> "$CALLS"
      # BEAT_AGE: main's build of every image beat that many seconds ago.
      [[ -n $BEAT_AGE ]] && { echo $(( $(date +%s) - BEAT_AGE )); exit 0; }
      beat=$(awk -v r="$4" '$1 == r { b = $2 } END { print b }' "$REGISTRY.beats")
      [[ -n $beat ]] && echo "$beat" || exit 1
    elif [[ $3 == inspect ]]; then
      [[ $FAILURE == registry ]] && { echo "503 Service Unavailable" >&2; exit 1; }
      found=0 digest=sha256:$(printf '0%.0s' {1..64})
      while read -r ref d; do
        # A ref covers the refs it prefixes, except its -wheels sibling.
        [[ $4 == "$ref"* && ${4#"$ref"} != -wheels* ]] \\
          && { found=1; [[ -z $d ]] || digest=$d; }
      done < "$REGISTRY"
      # Refs starting with APPEARS exist from the APPEAR_AFTER-th lookup of one on
      # (main's build pushing them while this one waits).
      if [[ -n $APPEARS && $4 == "$APPEARS"* ]]; then
        n=$(( $(cat "$REGISTRY.n" 2>/dev/null || echo 0) + 1 )); echo $n > "$REGISTRY.n"
        (( n >= APPEAR_AFTER )) && found=1
        [[ $FAILURE == appear ]] && ((found)) && { echo "503" >&2; exit 1; }
      fi
      [[ $FAILURE == pushed ]] && ((found)) && { echo "503" >&2; exit 1; }
      ((found)) || { echo "$4: not found" >&2; exit 1; }
      echo "Digest: $digest"
    else
      echo "create ${@: -1}" >> "$CALLS"
      src=${@: -1} tag=${@: -2:1} d=${src##*@}
      # Without --prefer-index=false, buildx wraps the image in a new index.
      [[ " $* " == *" --prefer-index=false "* ]] || d=sha256:$(printf 'f%.0s' {1..64})
      echo "$tag $d" >> "$REGISTRY"
    fi ;;
  bake)
    echo "bake ${*:5}" >> "$CALLS"
    # BAKE_ERROR: the stack bake prints it and fails.
    [[ -n $BAKE_ERROR && ${@: -1} == base ]] && { echo "$BAKE_ERROR" >&2; exit 1; }
    echo "cache: ${CACHE:-own only}, to: ${CACHE_TO:-none}" >&2
    [[ -z $ROCM_STACK_ARGS ]] || echo "stack args: $ROCM_STACK_ARGS" >&2
    [[ $5 == --metadata-file ]] && for t in stack-rocm stack-wheels runtime test-deps
    do
      printf '  "%s": {\\n    "containerimage.digest": "sha256:%064d"\\n  },\\n' "$t" 1
    done > "$6"
    case ${@: -1} in
      base|runtime|test-deps) printf '%s\n' "$TAG" "$TAG-wheels" >> "$REGISTRY" ;;
      version) mkdir -p .rocm-version && echo 1.0 > .rocm-version/vllm-version.txt ;;
      ci) mkdir -p .rocm-wheel && touch .rocm-wheel/vllm-0.whl ;;
      kernel-symbol-map)
        [[ $FAILURE == bake ]] && exit 1
        mkdir -p .rocm-kernel-map && cd .rocm-kernel-map
        [[ $FAILURE == missing ]] || echo map > kernel_symbol_map.rocm.json.gz ;;
    esac ;;
esac
exit 0
"""
    )
    (fake / "buildkite-agent").write_text(
        """#!/bin/bash
[[ $1 == annotat* ]] && { echo "$*" >> "$CALLS"; exit 0; }
[[ $1 == meta-data && $2 == set ]] && echo "meta $3 $4" >> "$CALLS"
[[ $1 == meta-data && $2 == set && $FAILURE == meta ]] && exit 1
[[ $1 == meta-data ]] && { echo "ref@sha256:$(printf '0%.0s' {1..64})"; exit 0; }
echo "upload ${PWD##*/}/$3" >> "$CALLS"
[[ $FAILURE == upload && $3 == kernel_symbol_map.rocm.json.gz ]] && exit 1
exit 0
"""
    )
    # The ROCm tip-of-tree resolver (python3 -I <script> --annotation-file <f> ...).
    (fake / "python3").write_text(
        """#!/bin/bash
echo "resolver ${*:5}" >> "$CALLS"
echo nightly > "$4"
echo '{"ROCM_SDK_VERSION": "10.3.0a20261201"}'
"""
    )
    # Skip the registry retry delays.
    (fake / "sleep").write_text(
        '#!/bin/bash\n[[ -z $REAL_SLEEP ]] || exec /bin/sleep "$@"\n'
    )
    (fake / "date").write_text(
        """#!/bin/bash
[[ -n $FAKE_CLOCK ]] || exec /bin/date "$@"
n=$(cat "$FAKE_CLOCK" 2>/dev/null || echo 0); echo $((n + 1)) > "$FAKE_CLOCK"
echo $((1000000000 + n * 60))
"""
    )
    for tool in fake.iterdir():
        tool.chmod(0o755)
    # A map left by an earlier build in this checkout must never be uploaded.
    (tmp_path / ".rocm-kernel-map").mkdir()
    (tmp_path / ".rocm-kernel-map/kernel_symbol_map.rocm.json.gz").write_text("stale")
    run_env = {
        "PATH": f"{fake}:{os.environ['PATH']}",
        "ROCM_CI_REPO": "rocm/vllm-ci",
        "BUILDKITE_BUILD_ID": "b1",
        "BUILDKITE_COMMIT": "c1",
        "CALLS": str(calls),
        "REGISTRY": str(registry),
        "FAILURE": "",
        "CHANGED": "",
        "MAIN_CHANGED": "",
        "MAIN_BLOB": "",
        "BUILD_SH_EDIT": "",
        "MAIN_BUILD_SH_EDIT": "",
        "APPEARS": "",
        "APPEAR_AFTER": "3",
        "BEAT_AGE": "",
        "BAKE_ERROR": "",
        "FAKE_CLOCK": "",
        "REAL_SLEEP": "",
        "ROCM_TRUSTED_POLL_SECONDS": "0",
        "ROCM_TRUSTED_WAIT_MINUTES": "0",  # tests that wait set a deadline
        "ROCM_TRUSTED_START_GRACE_MINUTES": "0",
        **env,
    }
    result = subprocess.run(
        ["bash", str(ROOT / ".buildkite/scripts/rocm/build.sh"), "rocm", mode],
        cwd=tmp_path,
        env=run_env,
        capture_output=True,
        text=True,
    )
    return result.returncode, result.stderr, calls.read_text().splitlines()


run_ci_build = run_build


def built_tags(calls: list[str], stderr: str) -> list[str]:
    return [line.split(" as ", 1)[1] for line in stderr.splitlines() if " as " in line]


TRUSTED_KEYED = tuple(
    f"rocm/vllm-ci:{name}-rocm-" for name in ("stack", "runtime", "test-deps")
)


@pytest.mark.parametrize("mode", ["release", "release-base"])
def test_release_never_ships_images_from_the_ci_repo(tmp_path, mode):
    # The trusted CI repo has every key; release must still build its own into ECR.
    status, stderr, calls = run_build(
        tmp_path,
        mode,
        ROCM_CI_REPO="ecr/release",
        existing=TRUSTED_KEYED,
    )
    assert status == 0, stderr
    assert not any(
        "rocm/vllm-ci:" in line
        for line in stderr.splitlines()
        if line.startswith("Reusing")
    )
    assert [t.split(":")[1].rsplit("-", 1)[0] for t in built_tags(calls, stderr)] == [
        "stack-rocm",
        "runtime-rocm",
    ]
    assert all(t.startswith("ecr/release:") for t in built_tags(calls, stderr))
    assert ("bake vllm-openai" in calls) == (mode == "release")
    # Nor builds from the CI cache: CI agents also run PR code.
    assert "vllm-ci-cache" not in stderr and "cache: own only" in stderr


@pytest.mark.parametrize("pull_request", ["7", "false"])
def test_ci_builds_reuse_the_trusted_images(tmp_path, pull_request):
    status, stderr, calls = run_build(
        tmp_path,
        "base",
        ROCM_CI_REPO="rocm/vllm-dev",
        existing=TRUSTED_KEYED,
        BUILDKITE_PULL_REQUEST=pull_request,
    )
    assert status == 0, stderr
    assert not built_tags(calls, stderr)
    assert stderr.count("Reusing rocm/vllm-ci:") == 3


@pytest.mark.parametrize(
    ("pull_request", "branch", "prefix"),
    [
        ("7", "feature", "pr7-"),
        ("false", "main", "br-main-"),
        ("false", "releases/v1.2", "br-releases-v1.2-"),
    ],
)
def test_untrusted_builds_get_their_own_namespace(
    tmp_path, pull_request, branch, prefix
):
    status, stderr, calls = run_build(
        tmp_path,
        "base",
        ROCM_CI_REPO="rocm/vllm-dev",
        BUILDKITE_PULL_REQUEST=pull_request,
        BUILDKITE_BRANCH=branch,
    )
    assert status == 0, stderr
    tags = built_tags(calls, stderr)
    assert tags and all(t.startswith(f"rocm/vllm-dev:{prefix}") for t in tags)


@pytest.mark.parametrize(("pull_request", "prefix"), [("7", "pr7-"), ("false", "br-")])
def test_only_pr_builds_read_back_their_rocm_vllm_dev_namespace(
    tmp_path, pull_request, prefix
):
    # Any PR can push to rocm/vllm-dev, e.g. the br-main- tags a nightly would reuse.
    status, stderr, calls = run_build(
        tmp_path,
        "base",
        ROCM_CI_REPO="rocm/vllm-dev",
        existing=(f"rocm/vllm-dev:{prefix}",),
        BUILDKITE_PULL_REQUEST=pull_request,
    )
    assert status == 0, stderr
    is_pr = pull_request != "false"
    assert (stderr.count("Reusing rocm/vllm-dev:") == 3) == is_pr
    assert (len(built_tags(calls, stderr)) == 3) != is_pr
    assert ("to: none" in stderr) != is_pr
    assert is_pr or "cache: rocm/vllm-ci-cache" in stderr  # still reads main's cache


def test_ci_build_uploads_the_kernel_symbol_map_when_asked(tmp_path):
    status, stderr, calls = run_ci_build(tmp_path, VLLM_KERNEL_SYMBOL_MAP="1")
    assert status == 0, stderr
    assert calls == [
        "bake ci",
        "upload tmp_path/.rocm-wheel/vllm-*.whl".replace("tmp_path", tmp_path.name),
        "bake kernel-symbol-map",
        "upload .rocm-kernel-map/kernel_symbol_map.rocm.json.gz",
    ]


def test_ci_build_skips_the_kernel_symbol_map_by_default(tmp_path):
    status, stderr, calls = run_ci_build(tmp_path)
    assert status == 0, stderr
    assert "bake kernel-symbol-map" not in calls


@pytest.mark.parametrize("failure", ["bake", "missing", "upload"])
def test_a_kernel_symbol_map_failure_never_fails_the_image_build(tmp_path, failure):
    status, stderr, calls = run_ci_build(
        tmp_path, VLLM_KERNEL_SYMBOL_MAP="1", FAILURE=failure
    )
    assert status == 0, stderr
    assert "continuing without it" in stderr
    uploaded = "upload .rocm-kernel-map/kernel_symbol_map.rocm.json.gz" in calls
    assert uploaded == (failure == "upload")  # the stale map is never uploaded


@pytest.mark.parametrize("mode", ["base", "release", "release-base", "keys"])
def test_a_registry_error_fails_the_step_without_building(tmp_path, mode):
    # Not a miss: no bake, and nothing left running (run() waits for stderr's EOF).
    status, stderr, calls = run_build(
        tmp_path, mode, ROCM_CI_REPO="rocm/vllm-dev", FAILURE="registry"
    )
    assert status == 75, stderr
    assert "registry error" in stderr
    assert not any(call.startswith("bake") for call in calls)


def test_pushed_images_are_pinned_by_the_bake_digest_not_by_tag(tmp_path):
    # A tag lookup after the push could see a concurrent build's push of that key.
    status, stderr, _ = run_build(
        tmp_path, "base", ROCM_CI_REPO="rocm/vllm-dev", FAILURE="pushed"
    )
    assert status == 0, stderr


def test_build_refuses_a_checkout_that_is_not_the_commit(tmp_path):
    # The context and the keys come from HEAD: it must be the commit under test.
    status, stderr, calls = run_build(tmp_path, "base", HEAD_REV="c0")
    assert status == 1 and "HEAD is not BUILDKITE_COMMIT" in stderr
    assert not calls


@pytest.mark.skipif(
    Path("/run/buildkit/buildkitd.sock").exists(), reason="uses the host buildkitd"
)
@pytest.mark.parametrize("mode", ["base", "release"])
def test_only_release_builders_share_the_host_network(tmp_path, mode):
    # Release needs EC2 IMDS (sccache); CI builders also run PR code.
    _, stderr, calls = run_build(tmp_path, mode, NO_BUILDER="1")
    (builder,) = [call for call in calls if call.startswith("builder")]
    name = "vllm-rocm-release" if mode == "release" else "vllm-rocm"
    assert builder.startswith(f"builder --name {name} ")
    assert ("network=host" in builder) == (mode == "release"), stderr


def untrusted_base(tmp_path, **env):
    return run_build(
        tmp_path,
        "base",
        ROCM_CI_REPO="rocm/vllm-dev",
        BUILDKITE_PULL_REQUEST="7",
        **env,
    )


PPA_503 = (
    "E: Failed to fetch https://ppa.launchpadcontent.net/deadsnakes/ppa/ubuntu/"
    "python3.14_3.14.10-1_amd64.deb  503  Service Unavailable [IP: 185.125.189.187 443]"
)
VANISHED_TMP = (
    "lld: error: cannot open output file /tmp/a8w8-gfx942-497938.out: "
    "No such file or directory"
)


@pytest.mark.parametrize(
    ("error", "status"),
    [
        # A mirror still down after apt's own retries: a retried step may get past it.
        (PPA_503, 75),
        # Vanished compiler outputs look like a deterministic bug too: no retry.
        (VANISHED_TMP, 1),
        # A broken recipe fails the same way every time: no retry.
        ("E: Unable to locate package python3.99", 1),
        ("error: use of undeclared identifier 'foo'", 1),
    ],
)
def test_only_infrastructure_faults_retry_a_failed_stack_build(tmp_path, error, status):
    got, stderr, _ = untrusted_base(
        tmp_path, CHANGED="docker/Dockerfile.rocm_base", BAKE_ERROR=error
    )
    assert got == status, stderr
    assert error in stderr


def test_a_pr_with_mains_keys_waits_for_mains_images(tmp_path):
    # Main's base build pushes the stack while the PR waits; by then its runtime and
    # test-deps are there too.
    status, stderr, calls = untrusted_base(
        tmp_path, APPEARS="rocm/vllm-ci:", BEAT_AGE="60", ROCM_TRUSTED_WAIT_MINUTES="5"
    )
    assert status == 0, stderr
    assert not built_tags(calls, stderr)
    assert "waiting for main's build" in stderr
    assert stderr.count("Main's build pushed rocm/vllm-ci:stack-rocm-") == 1
    assert stderr.count("Reusing rocm/vllm-ci:") == 2
    # The stack's -wheels sibling is pinned too, as when the stack is found at once.
    (wheels,) = [c for c in calls if c.startswith("meta rocm-rocm-stack-wheels ")]
    assert re.fullmatch(
        r"\S+ \S+ rocm/vllm-ci:stack-rocm-\w+-wheels@sha256:\w+", wheels
    )


def test_a_pr_builds_mains_images_itself_when_they_never_come(tmp_path):
    # Main's build keeps beating but never pushes: the deadline ends the wait.
    status, stderr, calls = untrusted_base(
        tmp_path, BEAT_AGE="60", ROCM_TRUSTED_WAIT_MINUTES="0"
    )
    assert status == 0, stderr
    assert "did not appear in time" in stderr
    assert [t.split(":")[1].rsplit("-", 1)[0] for t in built_tags(calls, stderr)] == [
        "pr7-stack-rocm",
        "pr7-runtime-rocm",
        "pr7-test-deps-rocm",
    ]


def test_a_pr_that_changes_the_stack_builds_it_without_waiting(tmp_path):
    status, stderr, calls = untrusted_base(
        tmp_path, CHANGED="docker/Dockerfile.rocm_base", ROCM_TRUSTED_WAIT_MINUTES="5"
    )
    assert status == 0, stderr
    assert "waiting for main's build" not in stderr
    assert len(built_tags(calls, stderr)) == 3


def test_only_images_the_build_pushed_can_be_cached(tmp_path):
    # promote copies rocm-rocm-*-built: never an image this PR's CI reused, since
    # other PRs' CI can push to its tags first, nor one built on a parent it reused (a
    # retried job whose stack another PR replaced).
    stack = r"rocm/vllm-dev:pr7-stack-rocm-\w+"
    pin = r"@sha256:\w+"
    cases = {
        "built": [
            f"stack-built {stack}{pin} {stack}-wheels{pin}",
            rf"runtime-built rocm/vllm-dev:pr7-runtime-rocm-\w+{pin}",
            rf"test-deps-built rocm/vllm-dev:pr7-test-deps-rocm-\w+{pin}",
        ],
        "stack reused": [],
        "all reused": [],
    }
    existing = {
        "built": (),
        "stack reused": ("rocm/vllm-dev:pr7-stack-rocm-",),
        "all reused": ("rocm/vllm-dev:pr7-",),
    }
    for name, expected in cases.items():
        (tmp_path / name).mkdir()
        status, stderr, calls = run_build(
            tmp_path / name,
            "base",
            existing[name],
            ROCM_CI_REPO="rocm/vllm-dev",
            BUILDKITE_PULL_REQUEST="7",
            CHANGED="docker/Dockerfile.rocm_base",
        )
        assert status == 0, stderr
        built = [
            c.removeprefix("meta rocm-rocm-")
            for c in calls
            if re.match(r"meta rocm-rocm-[\w-]+-built ", c) and not c.endswith(" none")
        ]
        assert len(built) == len(expected), (name, built)
        for pattern, line in zip(expected, built):
            assert re.fullmatch(pattern, line), (name, built)
        if name == "stack reused":
            assert "Building runtime" in stderr


def test_a_pr_that_changes_requirements_waits_only_for_the_stack(tmp_path):
    status, stderr, calls = untrusted_base(
        tmp_path,
        CHANGED="requirements/rocm.txt",
        APPEARS="rocm/vllm-ci:stack-rocm-",
        BEAT_AGE="60",
        ROCM_TRUSTED_WAIT_MINUTES="5",
    )
    assert status == 0, stderr
    assert stderr.count("waiting for main's build") == 1
    assert [t.split(":")[1].rsplit("-", 1)[0] for t in built_tags(calls, stderr)] == [
        "pr7-runtime-rocm",
        "pr7-test-deps-rocm",
    ]


def test_trusted_builds_never_wait(tmp_path):
    status, stderr, calls = run_build(tmp_path, "base", ROCM_TRUSTED_WAIT_MINUTES="5")
    assert status == 0, stderr
    assert "waiting for main's build" not in stderr
    assert len(built_tags(calls, stderr)) == 3


@pytest.mark.parametrize("beat_age", ["", "3600"])
def test_without_a_live_build_of_mains_image_a_pr_builds_it_at_once(tmp_path, beat_age):
    # No heartbeat at all, or one an hour old: main is not building it.
    status, stderr, calls = untrusted_base(
        tmp_path, BEAT_AGE=beat_age, ROCM_TRUSTED_WAIT_MINUTES="300"
    )
    assert status == 0, stderr
    assert stderr.count("No build of rocm/vllm-ci:") == 3
    assert len(built_tags(calls, stderr)) == 3


def test_a_pr_gives_mains_build_time_to_start(tmp_path):
    # No heartbeat yet, but main's build pushes the images within the start grace.
    status, stderr, calls = untrusted_base(
        tmp_path,
        APPEARS="rocm/vllm-ci:",
        ROCM_TRUSTED_START_GRACE_MINUTES="10",
        ROCM_TRUSTED_WAIT_MINUTES="300",
    )
    assert status == 0, stderr
    assert "No build of" not in stderr
    assert not built_tags(calls, stderr)


def test_a_registry_error_while_waiting_fails_the_step_without_building(tmp_path):
    status, stderr, calls = untrusted_base(
        tmp_path,
        APPEARS="rocm/vllm-ci:",
        BEAT_AGE="60",
        FAILURE="appear",
        ROCM_TRUSTED_WAIT_MINUTES="5",
    )
    assert status == 75, stderr
    assert not built_tags(calls, stderr)


def test_trusted_builds_mark_what_they_build(tmp_path):
    status, stderr, calls = run_build(tmp_path, "base")
    assert status == 0, stderr
    beats = [c.split()[1] for c in calls if c.startswith("heartbeat ")]
    assert {b.split(":", 1)[1].rsplit("-", 1)[0] for b in beats} == {
        "building-stack-rocm",
        "building-runtime-rocm",
        "building-test-deps-rocm",
    }
    assert all(b.startswith("rocm/vllm-ci:building-") for b in beats)


@pytest.mark.parametrize(
    ("mode", "repo"),
    [
        ("base", "rocm/vllm-dev"),
        ("release", "ecr/release"),
        ("release-base", "ecr/release"),
    ],
)
def test_only_trusted_base_builds_mark(tmp_path, mode, repo):
    status, stderr, calls = run_build(
        tmp_path,
        mode,
        ROCM_CI_REPO=repo,
        BUILDKITE_PULL_REQUEST="7",
        CHANGED="docker/Dockerfile.rocm_base",
    )
    assert status == 0, stderr
    assert built_tags(calls, stderr)
    assert not any(c.startswith("heartbeat ") for c in calls)


@pytest.mark.parametrize("failure", ["fetch-main", "merge-base"])
def test_a_pr_that_cannot_read_main_builds_without_waiting(tmp_path, failure):
    status, stderr, calls = untrusted_base(
        tmp_path, FAILURE=failure, BEAT_AGE="60", ROCM_TRUSTED_WAIT_MINUTES="5"
    )
    assert status == 0, stderr
    assert "waiting for main's build" not in stderr
    assert len(built_tags(calls, stderr)) == 3


def test_a_pr_gives_main_the_start_grace_once_per_build(tmp_path):
    # Main is not building: after the stack's grace, the runtime and test-deps
    # build without waiting again.
    status, stderr, calls = untrusted_base(
        tmp_path,
        FAKE_CLOCK=str(tmp_path / "clock"),
        ROCM_TRUSTED_START_GRACE_MINUTES="5",
        ROCM_TRUSTED_WAIT_MINUTES="300",
    )
    assert status == 0, stderr
    polls = [c.split(":building-")[1].rsplit("-", 1)[0] for c in calls if "beat?" in c]
    assert polls.count("stack-rocm") > 1
    assert polls.count("runtime-rocm") == polls.count("test-deps-rocm") == 1
    assert len(built_tags(calls, stderr)) == 3


def test_the_heartbeat_does_not_hold_up_the_build(tmp_path):
    # The refresh loop must neither keep $(ensure ...) open nor outlive the bake.
    start = time.monotonic()
    status, stderr, _ = run_build(
        tmp_path, "base", REAL_SLEEP="1", ROCM_HEARTBEAT_SECONDS="20"
    )
    assert status == 0, stderr
    assert time.monotonic() - start < 15


# The fake git lists no files of the promoted commit: its Ks hashes only the
# layer format.
PROMOTE_KS = hashlib.sha256(b"layers: zstd-3, mtimes kept\n").hexdigest()[:16]
PIN = "@sha256:" + "a" * 64
PR_WHEELS = f"rocm/vllm-dev:pr7-stack-rocm-{PROMOTE_KS}-wheels{PIN}"
PR_STACK = f"rocm/vllm-dev:pr7-stack-rocm-{PROMOTE_KS}{PIN}"
# Its Kr: the Ks, then the Dockerfile through the per-commit marker (no listed files).
_ABOVE_MARKER = (ROOT / "docker/Dockerfile.rocm").read_text().split("\n")
_ABOVE_MARKER = _ABOVE_MARKER[
    : next(i for i, line in enumerate(_ABOVE_MARKER) if line.startswith(MARKER)) + 1
]
PROMOTE_KR = hashlib.sha256(
    "\n".join([PROMOTE_KS, *_ABOVE_MARKER, ""]).encode()
).hexdigest()[:16]
PR_RUNTIME = f"rocm/vllm-dev:pr7-runtime-rocm-{PROMOTE_KR}{PIN}"
PR_TEST_DEPS = f"rocm/vllm-dev:pr7-test-deps-rocm-{PROMOTE_KR}{PIN}"


def promote(tmp_path: Path, images: list[str], **env: str):
    return run_build(
        tmp_path,
        "promote",
        **{
            "ROCM_PROMOTE_PR": "7",
            "ROCM_PROMOTE_SHA": "a" * 40,
            "ROCM_PROMOTE_IMAGES": " ".join(images),
            "BUILDKITE_SOURCE": "api",
            **env,
        },
    )


def copied(calls: list[str]) -> list[str]:
    return [c.removeprefix("create ") for c in calls if c.startswith("create ")]


def test_promote_copies_the_stack_pair_the_pr_recorded(tmp_path):
    other_pr = f"rocm/vllm-dev:pr8-stack-rocm-{PROMOTE_KS}{PIN}"
    status, stderr, calls = promote(tmp_path, [PR_STACK, other_pr, PR_WHEELS])
    assert status == 0, stderr
    # -wheels first: the stack tag marks the pair complete.
    assert copied(calls) == [PR_WHEELS, PR_STACK]
    assert not any(call.startswith("bake") for call in calls)


def test_promote_copies_the_runtime_and_test_deps_over_the_stack_it_copied(
    tmp_path,
):
    images = [PR_TEST_DEPS, PR_RUNTIME, PR_STACK, PR_WHEELS]
    status, stderr, calls = promote(tmp_path, images)
    assert status == 0, stderr
    assert copied(calls) == [PR_WHEELS, PR_STACK, PR_RUNTIME, PR_TEST_DEPS]


@pytest.mark.parametrize(
    ("existing", "expected"),
    [
        ((f"stack-rocm-{PROMOTE_KS}-wheels", f"stack-rocm-{PROMOTE_KS}"), []),
        ((f"runtime-rocm-{PROMOTE_KR}",), [PR_WHEELS, PR_STACK]),
    ],
)
def test_promote_never_copies_over_an_image_main_built(tmp_path, existing, expected):
    status, stderr, calls = promote(
        tmp_path,
        [PR_WHEELS, PR_STACK, PR_RUNTIME, PR_TEST_DEPS],
        existing=tuple(f"rocm/vllm-ci:{tag}" for tag in existing),
    )
    assert status == 0, stderr
    assert copied(calls) == expected


def test_promote_without_a_request_does_nothing(tmp_path):
    # Nightlies run it: no builder, no build context, no tag fetch.
    status, stderr, calls = run_build(tmp_path, "promote", NO_BUILDER="1")
    assert status == 0, stderr
    assert "nothing to promote" in stderr
    assert calls == []
    assert not (tmp_path / ".rocm-src").exists()


def test_promote_finishes_a_chain_an_earlier_attempt_left(tmp_path):
    # An attempt copied the stack only: the retry must copy the rest rather than
    # take the stack tags for main's, so the copies must keep the PR's digests.
    (first := tmp_path / "first").mkdir()
    status, stderr, _ = promote(first, [PR_WHEELS, PR_STACK])
    assert status == 0, stderr
    (retry := tmp_path / "retry").mkdir()
    status, stderr, calls = promote(
        retry,
        [PR_WHEELS, PR_STACK, PR_RUNTIME, PR_TEST_DEPS],
        existing=tuple((first / "registry").read_text().splitlines()),
    )
    assert status == 0, stderr
    assert copied(calls) == [PR_RUNTIME, PR_TEST_DEPS]


def test_promote_a_registry_error_on_an_existing_tag_fails_the_step(tmp_path):
    status, stderr, calls = promote(
        tmp_path, [PR_WHEELS, PR_STACK, PR_RUNTIME], FAILURE="registry"
    )
    assert status == 75, stderr
    assert not copied(calls)


def test_promote_skips_tags_main_already_has(tmp_path):
    # Also when the PR's CI reused them instead of recording pr<N>- images.
    status, stderr, calls = promote(
        tmp_path,
        [],
        existing=(
            f"rocm/vllm-ci:stack-rocm-{PROMOTE_KS}-wheels",
            f"rocm/vllm-ci:stack-rocm-{PROMOTE_KS}",
        ),
    )
    assert status == 0, stderr
    assert not copied(calls)


@pytest.mark.parametrize(
    ("images", "env", "message"),
    [
        ([PR_STACK], {}, "recorded no"),
        ([PR_WHEELS, PR_STACK], {"ROCM_CI_REPO": "rocm/vllm-dev"}, "only pushes"),
        ([PR_WHEELS, PR_STACK], {"ROCM_PROMOTE_PR": "7 x"}, "malformed"),
        ([PR_WHEELS, PR_STACK], {"ROCM_PROMOTE_SHA": "a" * 39}, "malformed"),
        # Only the cache workflow's API build, not a trigger step a PR uploaded.
        ([PR_WHEELS, PR_STACK], {"BUILDKITE_SOURCE": "trigger_job"}, "the API"),
        ([PR_WHEELS, PR_STACK], {"BUILDKITE_SOURCE": "ui"}, "the API"),
        (
            [PR_WHEELS, PR_STACK],
            {"BUILDKITE_TRIGGERED_FROM_BUILD_ID": "b0"},
            "the API",
        ),
    ],
)
def test_promote_refuses_what_main_would_not_build(tmp_path, images, env, message):
    status, stderr, calls = promote(tmp_path, images, **env)
    assert status != 0 and message in stderr
    assert not copied(calls)


# The "ROCm image cache" step: a PR that changes the stack fails it until promote has
# copied its stack into rocm/vllm-ci.
STACK_CHANGE = "docker/Dockerfile.rocm_base"
PR_KS = hashlib.sha256(
    f"layers: zstd-3, mtimes kept\n100644 blob changed {STACK_CHANGE}\n".encode()
).hexdigest()[:16]


def check(tmp_path: Path, **env: str):
    return run_build(
        tmp_path,
        "check",
        **{
            "ROCM_CI_REPO": "rocm/vllm-dev",
            "BUILDKITE_PULL_REQUEST": "7",
            "BUILDKITE_PULL_REQUEST_BASE_BRANCH": "main",
            "CHANGED": STACK_CHANGE,
            "NO_BUILDER": "1",  # check never creates one
            **env,
        },
    )


def annotations(calls: list[str]) -> list[str]:
    return [c for c in calls if c.startswith("annotat")]


@pytest.mark.parametrize(
    "env",
    [
        {"BUILDKITE_PULL_REQUEST": "false"},
        {},
        # Only PRs to main can be cached.
        {"BUILDKITE_PULL_REQUEST": "7", "BUILDKITE_PULL_REQUEST_BASE_BRANCH": "v0.20"},
    ],
)
def test_check_passes_builds_that_are_not_prs_to_main(tmp_path, env):
    status, stderr, calls = run_build(
        tmp_path, "check", CHANGED=STACK_CHANGE, FAILURE="registry", **env
    )
    assert status == 0, stderr
    assert calls == []
    assert not (tmp_path / ".rocm-src").exists()


@pytest.mark.parametrize(
    "edit", ["s/layers: zstd-3/layers: zstd-5/", "s|rocm) SDF=docker/|rocm) SDF=x/|"]
)
@pytest.mark.parametrize("main_changed", ["", STACK_CHANGE])
def test_check_passes_a_pr_that_changes_how_the_stack_is_keyed(
    tmp_path, edit, main_changed
):
    # promote keys with main's build.sh: main rebuilds the stack after the merge.
    status, stderr, calls = check(
        tmp_path, BUILD_SH_EDIT=edit, MAIN_CHANGED=main_changed, FAILURE="registry"
    )
    assert status == 0, stderr
    (note,) = annotations(calls)
    assert "--style info" in note and "changes how images are keyed" in note


@pytest.mark.parametrize(
    "edit",
    [
        # promote gives the stack the PR's key: only main's runtime differs.
        "s|tools/install_torchcodec_rocm.sh|tools/other.sh|",
        "s|^  # The layer format|  # The format|",
    ],
)
def test_check_holds_a_pr_that_keeps_the_stack_key_format(tmp_path, edit):
    status, stderr, calls = check(tmp_path, BUILD_SH_EDIT=edit)
    assert status == 3, stderr


@pytest.mark.parametrize(
    ("env", "notes"),
    [
        # Requirements change the runtime only: main's stack is the PR's.
        (
            {"CHANGED": "requirements/rocm.txt"},
            ["annotation remove --context rocm-image-cache"],
        ),
        (
            {"MAIN_CHANGED": STACK_CHANGE, "MAIN_BLOB": "changed"},
            ["annotation remove --context rocm-image-cache"],
        ),
    ],
)
def test_check_passes_a_pr_whose_stack_main_already_has(tmp_path, env, notes):
    status, stderr, calls = check(tmp_path, FAILURE="registry", **env)
    assert status == 0, stderr
    assert annotations(calls) == notes


@pytest.mark.parametrize(
    "main",
    [
        {"MAIN_CHANGED": STACK_CHANGE},
        {"MAIN_CHANGED": "tools/vllm-rocm/therock_wheels.py"},
        {"MAIN_BUILD_SH_EDIT": "s/layers: zstd-3/layers: zstd-5/"},
    ],
)
def test_check_fails_a_pr_behind_a_stack_change_on_main(tmp_path, main):
    # Even when it is cached: the merge gets a stack no build of this PR made.
    status, stderr, calls = check(
        tmp_path,
        **main,
        existing=(
            f"rocm/vllm-ci:stack-rocm-{PR_KS}-wheels",
            f"rocm/vllm-ci:stack-rocm-{PR_KS}",
        ),
    )
    assert status == 4, stderr
    (note,) = annotations(calls)
    assert "--style error" in note and "Merge main into this branch" in note


def test_check_passes_a_pr_whose_stack_main_has(tmp_path):
    status, stderr, calls = check(
        tmp_path,
        existing=(
            f"rocm/vllm-ci:stack-rocm-{PR_KS}-wheels",
            f"rocm/vllm-ci:stack-rocm-{PR_KS}",
        ),
    )
    assert status == 0, stderr
    # A retry after promote clears the failed attempt's note.
    assert annotations(calls) == ["annotation remove --context rocm-image-cache"]
    # The bot checks it again when main changes the stack.
    assert "meta rocm-stack-cached true" in calls
    assert not any(c.startswith(("builder", "bake", "create")) for c in calls)
    assert not (tmp_path / ".rocm-src").exists()


def test_check_retries_when_it_cannot_mark_the_build(tmp_path):
    # Without the marker the bot would never check it again.
    status, stderr, _ = check(
        tmp_path,
        FAILURE="meta",
        existing=(
            f"rocm/vllm-ci:stack-rocm-{PR_KS}-wheels",
            f"rocm/vllm-ci:stack-rocm-{PR_KS}",
        ),
    )
    assert status == 75, stderr


@pytest.mark.parametrize(
    "existing",
    [
        (),
        # The PR's own untrusted images do not count, nor half of the stack pair.
        (f"rocm/vllm-dev:pr7-stack-rocm-{PR_KS}",),
        (f"rocm/vllm-ci:stack-rocm-{PR_KS}-wheels",),
        (f"rocm/vllm-ci:stack-rocm-{PR_KS}",),
    ],
)
def test_check_fails_a_pr_whose_stack_is_not_cached(tmp_path, existing):
    status, stderr, calls = check(tmp_path, existing=existing)
    assert status == 3, stderr
    (note,) = annotations(calls)
    assert "--style warning --context rocm-image-cache" in note
    assert "a trusted reviewer must approve this commit and comment /ci run" in note
    assert not any(c.startswith(("builder", "bake", "create")) for c in calls)


@pytest.mark.parametrize(
    ("env", "status"),
    [
        ({"FAILURE": "fetch-main"}, 1),
        ({"FAILURE": "merge-base"}, 1),
        ({"FAILURE": "registry"}, 75),
    ],
)
def test_check_fails_when_it_cannot_tell(tmp_path, env, status):
    got, stderr, calls = check(tmp_path, **env)
    assert got == status, stderr
    assert not annotations(calls)


def test_rocm_tot_builds_its_own_stack_from_the_nightly(tmp_path):
    # Main is building its images under main's keys: a ToT build must neither wait
    # for nor reuse them, and must bake the nightly's stack args.
    status, stderr, calls = run_build(
        tmp_path,
        "base",
        ROCM_CI_REPO="rocm/vllm-dev",
        BUILDKITE_PULL_REQUEST="false",
        BUILDKITE_BRANCH="main",
        ROCM_TOT="1",
        ROCM_TOT_DATE="20261201",
        BEAT_AGE="60",
    )
    assert status == 0, stderr
    assert "waiting for main's build" not in stderr
    tags = built_tags(calls, stderr)
    assert len(tags) == 3 and all(t.endswith("-tot20261201") for t in tags)
    assert stderr.count('stack args: {"ROCM_SDK_VERSION": "10.3.0a20261201"}') == 3
    assert "resolver --date 20261201" in calls
    assert "annotate --style info --context rocm-tot" in calls


@pytest.mark.parametrize(
    ("mode", "env"),
    [
        ("base", {"ROCM_CI_REPO": "rocm/vllm-ci"}),
        ("release", {"ROCM_CI_REPO": "ecr/release"}),
        ("base", {"AITER_NIGHTLY": "1"}),
        ("ci", {"AITER_SPEC": "amd-aiter==0.1.31"}),
    ],
)
def test_rocm_tot_refuses_trusted_release_and_aiter_nightly_builds(tmp_path, mode, env):
    status, stderr, calls = run_build(
        tmp_path, mode, **{"ROCM_CI_REPO": "rocm/vllm-dev", "ROCM_TOT": "1", **env}
    )
    assert status == 2 and "ROCM_TOT=1" in stderr, stderr
    assert calls == []


def _load_resolver():
    path = ROOT / ".buildkite/scripts/rocm/select_rocm_nightly.py"
    spec = importlib.util.spec_from_file_location("select_rocm_nightly", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    "lacking",
    [
        "rocm_sdk_device_gfx942-10.3.0a20261202",  # an SDK device wheel
        "amd_torch_device_gfx110x-2.13.0+rocm10.3.0a20261202",  # one torch pins
        "amd_torch_device_gfx110x-",  # a project torch newly pins: no page (404)
    ],
)
def test_rocm_nightly_is_the_newest_date_with_every_stack_wheel(monkeypatch, lacking):
    resolver = _load_resolver()
    arches, py = ("gfx942", "gfx1100"), "cp314-cp314-linux_x86_64.whl"
    files: dict[str, list[str]] = {}
    for day in ("20261201", "20261202"):
        sdk = f"10.3.0a{day}"
        names = [
            f"torch-2.13.0+rocm{sdk}-{py}",
            f"torch-2.13.0+rocm{sdk}-cp314-cp314-win_amd64.whl",
            f"torchvision-0.28.0+rocm{sdk}-{py}",
            f"torchaudio-2.11.0.3+rocm{sdk}-{py}",
            f"triton-3.9.0+git0a6e13e6.rocm{sdk}-{py}",
            f"rocm-{sdk}.tar.gz",
            *(
                f"rocm_sdk_{p}-{sdk}-py3-none-linux_x86_64.whl"
                for p in ("core", "libraries", "devel")
            ),
            *(f"rocm_sdk_device_{a}-{sdk}-py3-none-linux_x86_64.whl" for a in arches),
            *(f"amd_torch_device_{a}-2.13.0+rocm{sdk}-{py}" for a in arches),
            f"amd_torch_device_gfx110x-2.13.0+rocm{sdk}-{py}",
            *(f"amd_torchvision_device_{a}-0.28.0+rocm{sdk}-{py}" for a in arches),
        ]
        for name in names:
            if not name.startswith(lacking):
                project = name.partition("-")[0].replace("_", "-")
                files.setdefault(project, []).append(name.replace("+", "%2B"))

    def fetch_page(url):
        project = url.rstrip("/").rpartition("/")[2]
        if project not in files:
            raise urllib.error.HTTPError(url, 404, "Not Found", None, None)
        links = "".join(f'<a href="{f}">{f}</a>' for f in files.get(project, []))
        return url, f"<html><body>{links}</body></html>"

    def wheel_requires(url):
        name, version = url.rpartition("/")[2].replace("%2B", "+").split("-")[:2]
        sdk = version.partition("+rocm")[2]
        requires = [
            f'amd-{name}-device-{a} == {version}; extra == "device-{a}"' for a in arches
        ]
        if name == "torch":
            requires += [
                f"rocm[libraries]=={sdk}",
                f"triton==3.9.0+git0a6e13e6.rocm{sdk}",
            ]
            if sdk.endswith("20261202"):
                requires.append(
                    f'amd-torch-device-gfx110x == {version}; extra == "device-gfx1100"'
                )
        return requires

    monkeypatch.setattr(resolver, "fetch_page", fetch_page)
    monkeypatch.setattr(resolver, "wheel_requires", wheel_requires)
    dockerfile = """ARG PYTHON_VERSION=3.14
ARG TORCH_VERSION=2.13.0+rocm10.1.0
ARG TORCHVISION_VERSION=0.28.0+rocm10.1.0
ARG TORCHAUDIO_VERSION=2.11.0.3+rocm10.1.0
ARG PYTORCH_ROCM_ARCH="gfx942;gfx1100"
FROM ubuntu
"""
    stack, tried = resolver.select(
        resolver.Index(resolver.INDEX_URL, "cp314"),
        dockerfile,
        "",
        7,
        datetime.date(2026, 12, 2),
    )
    assert stack["ROCM_SDK_VERSION"] == "10.3.0a20261201"
    assert stack["TRITON_VERSION"] == "3.9.0+git0a6e13e6.rocm10.3.0a20261201"
    assert stack["ROCM_RUNTIME"] == "sdk"
    (skipped,) = tried
    assert skipped.startswith("10.3.0a20261202: no ")
    assert lacking.partition("-")[0].replace("_", "-") in skipped
