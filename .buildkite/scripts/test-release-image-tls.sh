#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

set -euo pipefail

image="${1:?Usage: test-release-image-tls.sh IMAGE [--require-hybrid]}"
shift
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
docker run --rm --network none --entrypoint python3 \
  --mount "type=bind,source=${script_dir}/test-release-image-tls.py,target=/tmp/test-release-image-tls.py,readonly" \
  "$image" /tmp/test-release-image-tls.py "$@"
