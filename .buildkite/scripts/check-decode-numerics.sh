#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

# Run the specialized-decode coverage report and turn its result into a
# Buildkite annotation. It warns, it does not block: a package with no
# `DecodeNumerics` adapter is worth seeing on the PR and is not yet worth
# refusing. Making it blocking later is dropping the annotate call and letting
# the exit code through.
#
# This is a script rather than an inline block in the step because the AMD
# mirror passes step commands through a layer that expands `$rc` and rewrites
# quotes before the agent runs them, so a multi-line block holding shell
# variables does not survive the trip. Every other annotation in `.buildkite/`
# is written from a script for the same reason.

set -uo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

rc=0
python3 "$root/.buildkite/check-decode-numerics.py" || rc=$?

# Exit 2 is the check saying it could not scan anything, which means this image
# stopped shipping the model source. That is the step misreporting rather than
# a gap in a model, so it fails instead of warning.
if [[ $rc -eq 2 ]]; then
  exit 1
fi

if [[ $rc -ne 0 ]]; then
  buildkite-agent annotate --style warning --context decode-numerics <<'ANNOTATION' || true
An AMD specialized decode has no `DecodeNumerics` adapter, or an allowlist line has gone stale. See this job log for which package, and [the guide](https://github.com/vllm-project/vllm/blob/main/docs/contributing/model/specialized_decode_numerics.md) for how to write one.
ANNOTATION
fi
