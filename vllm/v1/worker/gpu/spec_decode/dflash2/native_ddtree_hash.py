"""Verify a DDTree binary against the manifest installed with the worker."""

import hashlib
import json
from pathlib import Path


def check_image(name: str, blob: bytes) -> bool:
    manifest = Path(__file__).with_name("native_ddtree_build.json")
    try:
        hashes = json.loads(manifest.read_text())
    except (OSError, ValueError):
        return False
    if not isinstance(hashes, dict):
        return False
    return hashes.get(name) == hashlib.sha256(blob).hexdigest()
