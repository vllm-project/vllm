# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import hashlib
import json
from pathlib import Path


def compute_lora_cache_key(
    lora_path: str, *, is_3d_lora_weight: bool = False
) -> str | None:
    """Fingerprint the local weights and config selected for a runtime load."""
    adapter = Path(lora_path)
    if not adapter.is_absolute():
        return None

    try:
        config = json.loads((adapter / "adapter_config.json").read_bytes())
        # Match the file precedence in LoRAModel.from_local_checkpoint.
        for filename in (
            "adapter_model.safetensors",
            "adapter_model.bin",
            "adapter_model.pt",
        ):
            path = adapter / filename
            if path.is_file():
                with path.open("rb") as weights:
                    digest = hashlib.file_digest(weights, "sha256").hexdigest()
                manifest = (filename, digest, config, is_3d_lora_weight)
                encoded = json.dumps(manifest, sort_keys=True, separators=(",", ":"))
                return hashlib.sha256(encoded.encode()).hexdigest()
    except (OSError, ValueError):
        return None
    return None
