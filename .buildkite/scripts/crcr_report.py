#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Post one CRCR nightly (or release) callback per Buildkite job.

Separated from crcr-report.sh because the payload needs real JSON encoding: job
labels routinely contain quotes, colons and emoji, and hand-building JSON in
shell corrupts them silently.

CRCR's nightly contract (aws/lambda/cross_repo_ci_relay/callback/callback_handler.py):

    {"delivery_id": str,
     "event_type": "nightly",
     "workflow": {"status": "completed",   # nightly rejects any other status
                  "conclusion": str,
                  "run_id": int,
                  "run_attempt": int,
                  "name": str,
                  "job_name": str}}

On the test channel (TORCH_CHANNEL=test) the build ran against a PyTorch release
candidate, and each job is reported as a release run instead: event_type
"release", delivery_id the full SHA of the torch commit that was tested (read from
the installed wheel), and release_tag the vX.Y.Z-rcN (or vX.Y.Z) tag at that
commit. The relay rejects the report unless the tag points at that commit.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request

import regex as re

# Buildkite job states -> the conclusion vocabulary HUD already stores for
# GitHub Actions callbacks, so nightly rows aggregate with the rest.
_CONCLUSION = {
    "passed": "success",
    "failed": "failure",
    "broken": "failure",
    "canceled": "cancelled",
    "canceling": "cancelled",
    "timed_out": "timed_out",
    "timing_out": "timed_out",
    "skipped": "skipped",
    "not_run": "skipped",
}


# The relay rate-limits callbacks per repo over a sliding 60 s window
# (RATE_LIMIT_PER_MIN in pytorch/test-infra), and a nightly has far more jobs
# than that. Pace below the limit, and back off on a 429 for about a minute in
# total so the last retry lands in a new window.
_POST_INTERVAL_S = float(os.environ.get("CRCR_POST_INTERVAL_S", "0.65"))
_RATE_LIMIT_BACKOFF_S = (2, 4, 8, 16, 32)


_RELEASE_TAG = re.compile(r"^v(\d+)\.(\d+)\.(\d+)(?:-rc(\d+))?$")
PYTORCH_REPO = "https://github.com/pytorch/pytorch.git"


def release_tag_for(sha: str, ls_remote_output: str) -> str | None:
    """The release tag at commit `sha`, from `git ls-remote --tags` output.

    The newest candidate wins: a released wheel can be the build of the last
    candidate, and the relay files the run under whichever tag is reported.
    """
    best: tuple[tuple[int, ...], str] | None = None
    for line in ls_remote_output.splitlines():
        parts = line.split()
        if len(parts) != 2 or parts[0] != sha:
            continue
        name = parts[1].removeprefix("refs/tags/").removesuffix("^{}")
        m = _RELEASE_TAG.match(name)
        if not m:
            continue
        major, minor, patch, rc = m.groups()
        # The release's own tag sorts before its candidates.
        key = (int(major), int(minor), int(patch), int(rc) if rc else -1)
        if best is None or key > best[0]:
            best = (key, name)
    return best[1] if best else None


def resolve_release_tag(sha: str) -> str | None:
    out = subprocess.run(
        ["git", "ls-remote", "--tags", PYTORCH_REPO, "refs/tags/v*"],
        capture_output=True,
        text=True,
        timeout=120,
        check=True,
    ).stdout
    return release_tag_for(sha, out)


def post(url: str, token: str, body: dict, timeout: int = 30) -> tuple[int, str]:
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode(),
        method="POST",
        headers={
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, resp.read().decode("utf-8", "replace")[:200]
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read().decode("utf-8", "replace")[:200]
    except Exception as exc:  # network, DNS, TLS
        return 0, f"{type(exc).__name__}: {exc}"


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--resolve-release-tag",
        metavar="SHA",
        help="print the release tag at this pytorch commit and exit",
    )
    p.add_argument("--build-json")
    p.add_argument("--callback-url")
    p.add_argument("--oidc-token")
    p.add_argument(
        "--release-tag",
        help="report a release run of this tag; needs --torch-sha",
    )
    p.add_argument("--torch-sha", help="the pytorch commit that was tested")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()

    if args.resolve_release_tag:
        tag = resolve_release_tag(args.resolve_release_tag)
        if not tag:
            return 1
        print(tag)
        return 0
    for name in ("build_json", "callback_url", "oidc_token"):
        if not getattr(args, name):
            p.error(f"--{name.replace('_', '-')} is required")
    if bool(args.release_tag) != bool(args.torch_sha):
        p.error("--release-tag and --torch-sha go together")

    with open(args.build_json) as f:
        build = json.load(f)
    build_number = build.get("number")
    commit = build.get("commit", "")

    # Only script jobs are real work. Buildkite also returns waiter/trigger/
    # manual pseudo-jobs, which would otherwise show up in HUD as phantom
    # zero-duration entries.
    jobs = [
        j
        for j in build.get("jobs") or []
        if j.get("type") == "script" and j.get("state") in _CONCLUSION
    ]
    if not jobs:
        print("no terminal script jobs in this build; nothing to report")
        return 0

    ok = failed = 0
    for job in jobs:
        name = job.get("name") or job.get("command") or "<unnamed>"
        body = {
            # Stable per (build, job) so a re-run of this reporting step is
            # idempotent from HUD's point of view rather than double-counting.
            "delivery_id": f"buildkite-{build_number}-{job['id']}",
            "event_type": "nightly",
            "pytorch_head_sha": commit,
            "workflow": {
                "status": "completed",
                "conclusion": _CONCLUSION[job["state"]],
                "run_id": int(build_number),
                "run_attempt": 1,
                "name": build.get("pipeline", {}).get("slug", "ci"),
                "job_name": name,
                "url": job.get("web_url", ""),
                "started_at": job.get("started_at"),
                "completed_at": job.get("finished_at"),
            },
        }
        if args.release_tag:
            # HUD keys a row by delivery_id, workflow and job name, so the
            # shared delivery_id still gives one row per job.
            body["delivery_id"] = args.torch_sha
            body["event_type"] = "release"
            body["release_tag"] = args.release_tag
            body["pytorch_head_sha"] = args.torch_sha
        if args.dry_run:
            print(f"[dry-run] {_CONCLUSION[job['state']]:<10} {name[:70]}")
            ok += 1
            continue
        status, detail = post(args.callback_url, args.oidc_token, body)
        for delay in _RATE_LIMIT_BACKOFF_S:
            if status != 429:
                break
            time.sleep(delay)
            status, detail = post(args.callback_url, args.oidc_token, body)
        time.sleep(_POST_INTERVAL_S)
        if 200 <= status < 300:
            ok += 1
        else:
            failed += 1
            # Printed once per job on purpose: a 403 means the pipeline mapping
            # is missing, and a 200 {"status":"ignored"} means the repo is not
            # allowlisted -- two failures that otherwise look identical.
            print(f"  {status} for {name[:60]}: {detail}", file=sys.stderr)

    print(f"reported {ok} job(s), {failed} failed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
