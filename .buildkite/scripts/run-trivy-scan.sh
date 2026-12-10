#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# Scan a container image for fixable CRITICAL/HIGH CVEs with a pinned Trivy
# image, emit SARIF and table reports as artifacts, and publish a Buildkite
# build annotation when running in Buildkite.
#
# Usage:
#   run-trivy-scan.sh <target-name> <image-ref>
#
# Optional environment variables:
#   TRIVY_IMAGE       Pinned Trivy image ref (default: ghcr.io/aquasecurity/trivy:0.77.0@sha256:...)
#   TRIVY_SEVERITY    Comma-separated severities to report (default: CRITICAL,HIGH)
#   TRIVY_TIMEOUT     Trivy scan timeout (default: 20m0s)
#   TRIVY_PLATFORM    Optional platform override, e.g. linux/amd64
#   TRIVY_OUTPUT_DIR  Output directory for SARIF & table reports (default: artifacts/trivy)
#   TRIVY_CACHE_DIR   Optional persistent cache directory (fanal/ is pruned on exit;
#                     defaults to a job-scoped temp directory removed on exit)
#   TRIVY_MAX_ROWS    Max rows in the Markdown summary table (default: 25)
set -euo pipefail

if [[ $# -ne 2 ]]; then
  echo "Usage: $0 <target-name> <image-ref>" >&2
  exit 2
fi

TARGET_NAME=$1
IMAGE_REF=$2

if [[ -z "${TARGET_NAME}" || -z "${IMAGE_REF}" ]]; then
  echo "ERROR: target-name and image-ref must be non-empty" >&2
  exit 2
fi

if [[ "${IMAGE_REF}" =~ [[:space:]] ]]; then
  echo "ERROR: image-ref must not contain whitespace: '${IMAGE_REF}'" >&2
  exit 2
fi

TRIVY_IMAGE="${TRIVY_IMAGE:-ghcr.io/aquasecurity/trivy:0.77.0@sha256:6c905f47039ccead7e05e9c452b9a880e02d5a410d7eb6b70fa71fd9f7f54a36}"
TRIVY_SEVERITY="${TRIVY_SEVERITY:-CRITICAL,HIGH}"
TRIVY_TIMEOUT="${TRIVY_TIMEOUT:-20m0s}"
TRIVY_PLATFORM="${TRIVY_PLATFORM:-}"
TRIVY_OUTPUT_DIR="${TRIVY_OUTPUT_DIR:-artifacts/trivy}"
TRIVY_MAX_ROWS="${TRIVY_MAX_ROWS:-25}"

TARGET_SLUG=$(printf '%s' "${TARGET_NAME}" | tr '[:upper:]' '[:lower:]' | sed -E 's/[^a-z0-9._-]+/-/g; s/^-+//; s/-+$//')
if [[ -z "${TARGET_SLUG}" ]]; then
  TARGET_SLUG="image"
fi

mkdir -p "${TRIVY_OUTPUT_DIR}"
OUTPUT_ABS=$(cd "${TRIVY_OUTPUT_DIR}" && pwd)

JSON_FILE="trivy-${TARGET_SLUG}.json"
SARIF_FILE="trivy-${TARGET_SLUG}.sarif"
TABLE_FILE="trivy-${TARGET_SLUG}.txt"

JSON_PATH="${OUTPUT_ABS}/${JSON_FILE}"
SARIF_PATH="${OUTPUT_ABS}/${SARIF_FILE}"
TABLE_PATH="${OUTPUT_ABS}/${TABLE_FILE}"

OWNED_CACHE_DIR=0
if [[ -n "${TRIVY_CACHE_DIR:-}" ]]; then
  mkdir -p "${TRIVY_CACHE_DIR}"
  CACHE_ABS=$(cd "${TRIVY_CACHE_DIR}" && pwd)
else
  CACHE_ABS=$(mktemp -d "${TMPDIR:-/tmp}/trivy-cache.XXXXXX")
  OWNED_CACHE_DIR=1
fi

SUMMARY_FILE=$(mktemp "${TMPDIR:-/tmp}/trivy-summary.XXXXXX")

# shellcheck disable=SC2329  # invoked via trap
cleanup() {
  rm -f "${JSON_PATH}" "${SUMMARY_FILE}"
  if [[ "${OWNED_CACHE_DIR}" -eq 1 ]]; then
    rm -rf "${CACHE_ABS}"
  else
    # Keep the vulnerability DB warm (~150 MB) while pruning per-image layer
    # scan caches so persistent cache directories stay bounded.
    rm -rf "${CACHE_ABS}/fanal"
  fi
}
trap cleanup EXIT

DOCKER_RUN_ARGS=(
  --rm
  --user "$(id -u):$(id -g)"
  -v "${CACHE_ABS}:/trivy-cache"
  -v "${OUTPUT_ABS}:/out"
)

# Authenticate to AWS ECR Public when scanning ECR images so pulls avoid
# anonymous throttling without mounting /var/run/docker.sock into the container.
if [[ "${IMAGE_REF}" == public.ecr.aws/* ]] && command -v aws >/dev/null 2>&1; then
  ECR_PASSWORD=""
  if ECR_PASSWORD=$(aws ecr-public get-login-password --region us-east-1 2>/dev/null) && [[ -n "${ECR_PASSWORD}" ]]; then
    export TRIVY_USERNAME="AWS"
    export TRIVY_PASSWORD="${ECR_PASSWORD}"
    DOCKER_RUN_ARGS+=(-e TRIVY_USERNAME -e TRIVY_PASSWORD)
  else
    echo "NOTE: AWS ECR Public login unavailable; continuing with anonymous pull."
  fi
  unset ECR_PASSWORD
fi

SCAN_ARGS=(
  image
  --image-src remote
  --cache-dir /trivy-cache
  --no-progress
  --scanners vuln
  --severity "${TRIVY_SEVERITY}"
  --ignore-unfixed
  --exit-code 0
  --timeout "${TRIVY_TIMEOUT}"
  --format json
  --output "/out/${JSON_FILE}"
)

if [[ -n "${TRIVY_PLATFORM}" ]]; then
  SCAN_ARGS+=(--platform "${TRIVY_PLATFORM}")
fi

SCAN_ARGS+=("${IMAGE_REF}")

echo "=== Trivy Container CVE Scan: ${TARGET_NAME} ==="
echo "  Image:    ${IMAGE_REF}"
echo "  Trivy:    ${TRIVY_IMAGE}"
echo "  Severity: ${TRIVY_SEVERITY} (ignore-unfixed=true)"
echo "  Output:   ${TRIVY_OUTPUT_DIR}/${SARIF_FILE}, ${TRIVY_OUTPUT_DIR}/${TABLE_FILE}"

SCAN_STATUS=0
docker run "${DOCKER_RUN_ARGS[@]}" "${TRIVY_IMAGE}" "${SCAN_ARGS[@]}" || SCAN_STATUS=$?

# Never expose credentials to subsequent conversion/annotation steps.
unset TRIVY_USERNAME TRIVY_PASSWORD

if [[ "${SCAN_STATUS}" -eq 0 && -s "${JSON_PATH}" ]]; then
  docker run --rm --user "$(id -u):$(id -g)" \
    -v "${CACHE_ABS}:/trivy-cache" \
    -v "${OUTPUT_ABS}:/out" \
    "${TRIVY_IMAGE}" convert \
    --cache-dir /trivy-cache \
    --scanners vuln \
    --severity "${TRIVY_SEVERITY}" \
    --format sarif \
    --output "/out/${SARIF_FILE}" \
    "/out/${JSON_FILE}" || SCAN_STATUS=$?

  if [[ "${SCAN_STATUS}" -eq 0 ]]; then
    docker run --rm --user "$(id -u):$(id -g)" \
      -v "${CACHE_ABS}:/trivy-cache" \
      -v "${OUTPUT_ABS}:/out" \
      "${TRIVY_IMAGE}" convert \
      --cache-dir /trivy-cache \
      --scanners vuln \
      --severity "${TRIVY_SEVERITY}" \
      --format table \
      --output "/out/${TABLE_FILE}" \
      "/out/${JSON_FILE}" || SCAN_STATUS=$?
  fi
fi

ANNOTATION_STYLE=$(
  TARGET_NAME="${TARGET_NAME}" \
  IMAGE_REF="${IMAGE_REF}" \
  TRIVY_SEVERITY="${TRIVY_SEVERITY}" \
  TRIVY_OUTPUT_DIR="${TRIVY_OUTPUT_DIR}" \
  SARIF_FILE="${SARIF_FILE}" \
  TABLE_FILE="${TABLE_FILE}" \
  JSON_PATH="${JSON_PATH}" \
  SARIF_PATH="${SARIF_PATH}" \
  TABLE_PATH="${TABLE_PATH}" \
  SCAN_STATUS="${SCAN_STATUS}" \
  TRIVY_MAX_ROWS="${TRIVY_MAX_ROWS}" \
  SUMMARY_FILE="${SUMMARY_FILE}" \
  python3 - <<'PY'
import json
import os
from collections import Counter
from pathlib import Path

target_name = os.environ["TARGET_NAME"]
image_ref = os.environ["IMAGE_REF"]
severity_filter = os.environ["TRIVY_SEVERITY"]
output_dir = os.environ["TRIVY_OUTPUT_DIR"].rstrip("/")
sarif_file = os.environ["SARIF_FILE"]
table_file = os.environ["TABLE_FILE"]
json_path = Path(os.environ["JSON_PATH"])
sarif_path = Path(os.environ["SARIF_PATH"])
table_path = Path(os.environ["TABLE_PATH"])
scan_status = int(os.environ["SCAN_STATUS"])
max_rows = int(os.environ["TRIVY_MAX_ROWS"])
summary_file = Path(os.environ["SUMMARY_FILE"])

lines = [
    f"### :shield: Trivy Container CVE Scan: `{target_name}`",
    "",
    f"- **Image:** `{image_ref}`",
    f"- **Filter:** `{severity_filter}`, fixed vulnerabilities only (`--ignore-unfixed`)",
    "- **Mode:** Advisory (`--exit-code 0`, `soft_fail: true`)",
]

style = "info"

if scan_status != 0 or not json_path.is_file():
    style = "warning"
    lines.extend(
        [
            "",
            f"**Status:** Scan failed (exit code `{scan_status}`) before producing complete reports. Check job logs for details.",
        ]
    )
    summary_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(style)
    raise SystemExit(0)

data = json.loads(json_path.read_text(encoding="utf-8"))

repo_digests = (data.get("Metadata") or {}).get("RepoDigests") or []
if repo_digests:
    lines.append(f"- **Digest:** `{repo_digests[0]}`")

sev_rank = {"CRITICAL": 0, "HIGH": 1, "MEDIUM": 2, "LOW": 3, "UNKNOWN": 4}
seen = set()
findings = []
sev_counts = Counter()

for result in data.get("Results") or []:
    res_target = result.get("Target") or ""
    for vuln in result.get("Vulnerabilities") or []:
        sev = str(vuln.get("Severity") or "UNKNOWN").upper()
        vid = str(vuln.get("VulnerabilityID") or "UNKNOWN")
        pkg = str(vuln.get("PkgName") or "")
        installed = str(vuln.get("InstalledVersion") or "")
        fixed = str(vuln.get("FixedVersion") or "")
        key = (sev, vid, pkg, installed, fixed, res_target)
        if key in seen:
            continue
        seen.add(key)
        sev_counts[sev] += 1
        findings.append(key)

total = len(findings)
crit_count = sev_counts.get("CRITICAL", 0)
high_count = sev_counts.get("HIGH", 0)
if crit_count > 0:
    style = "warning"

requested_sevs = [
    s.strip().upper() for s in severity_filter.split(",") if s.strip()
]
breakdown = ", ".join(f"{s}: {sev_counts.get(s, 0)}" for s in requested_sevs)
lines.append(f"- **Findings:** {total} ({breakdown})" if breakdown else f"- **Findings:** {total}")

artifact_links = []
if table_path.is_file():
    artifact_links.append(f"[Table report](artifact://{output_dir}/{table_file})")
if sarif_path.is_file():
    artifact_links.append(f"[SARIF report](artifact://{output_dir}/{sarif_file})")
if artifact_links:
    lines.append(f"- **Artifacts:** {' · '.join(artifact_links)}")

if findings:
    findings.sort(
        key=lambda item: (sev_rank.get(item[0], 9), item[1], item[2], item[5])
    )
    shown = min(total, max_rows)
    lines.extend(
        [
            "",
            "<details>",
            f"<summary>Top {shown} of {total} fixable findings (sorted by severity)</summary>",
            "",
            "| Severity | Vulnerability | Package | Installed | Fixed | Target |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
    )
    def esc(val: str) -> str:
        return val.replace("|", "\\|").replace("\n", " ")

    for sev, vid, pkg, installed, fixed, res_target in findings[:max_rows]:
        lines.append(
            f"| {esc(sev)} | `{esc(vid)}` | `{esc(pkg)}` | `{esc(installed)}` | `{esc(fixed)}` | `{esc(res_target)}` |"
        )
    lines.extend(["", "</details>"])
else:
    lines.extend(["", "No fixable CRITICAL or HIGH vulnerabilities found."])

summary_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
print(style)
PY
)

cat "${SUMMARY_FILE}"

if [[ -n "${BUILDKITE:-}" ]] && command -v buildkite-agent >/dev/null 2>&1; then
  buildkite-agent annotate \
    --style "${ANNOTATION_STYLE}" \
    --context "trivy-cve-${TARGET_SLUG}" < "${SUMMARY_FILE}" \
    || echo "WARNING: buildkite-agent annotate failed" >&2
fi

exit "${SCAN_STATUS}"
