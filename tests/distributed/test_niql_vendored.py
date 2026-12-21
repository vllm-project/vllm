# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""csrc/niql is a copy of a pinned NIQL snapshot (csrc/niql/NIQL_VERSION) that is
never edited in this tree. Fail on a changed, missing or extra vendored file."""

import hashlib
from pathlib import Path

NIQL = Path(__file__).resolve().parents[2] / "csrc" / "niql"


def _manifest() -> dict[str, str]:
    """NIQL_VERSION's `files:` section: each vendored path and its sha256."""
    lines = (NIQL / "NIQL_VERSION").read_text().splitlines()
    manifest: dict[str, str] = {}
    for line in lines[lines.index("files:") + 1 :]:
        if line.strip():
            digest, path = line.split(maxsplit=1)
            manifest[path] = digest
    return manifest


def test_vendored_niql_matches_its_manifest():
    manifest = _manifest()
    on_disk = {
        p.relative_to(NIQL).as_posix()
        for p in NIQL.rglob("*")
        if p.is_file() and p.name != "NIQL_VERSION"
    }
    assert on_disk == set(manifest), (
        f"missing or extra: {sorted(on_disk ^ set(manifest))}"
    )
    edited = sorted(
        path
        for path, digest in manifest.items()
        if hashlib.sha256((NIQL / path).read_bytes()).hexdigest() != digest
    )
    assert not edited, f"edited vendored files: {edited}"
