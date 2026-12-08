"""Verify either the sealed release binary or a locally built DDTree binary."""

import hashlib
import json
from pathlib import Path


def check_image(name: str, blob: bytes, sealed_hash: str) -> bool:
    digest = hashlib.sha256(blob).hexdigest()
    if digest == sealed_hash:
        return True
    manifest = Path(__file__).with_name("native_ddtree_build.json")
    try:
        hashes = json.loads(manifest.read_text())
    except (OSError, ValueError):
        return False
    return isinstance(hashes, dict) and hashes.get(name) == digest
