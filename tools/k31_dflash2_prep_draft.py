#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Serving dir for the RadixArk K3.1 DFlash2 draft.

Usage: k31_dflash2_prep_draft.py SRC_DIR DST_DIR. Create a fresh directory
with the MLA serving config and symlinks to the original weights. Only the
draft attention layers consume the preview's window.
"""

import json
import os
import sys

DROPPED_KEYS = ("use_sliding_window", "layer_types", "max_window_layers")


def prepare_config(config: dict) -> dict:
    """The serving config of a preview checkpoint config, or ValueError."""
    dflash_config = config.get("dflash_config") or {}
    if (
        config.get("architectures") != ["DFlash2DraftModel"]
        or dflash_config.get("attention_mode") != "mla"
    ):
        raise ValueError(
            "expected a DFlash2DraftModel with dflash_config.attention_mode=mla, got "
            f"{config.get('architectures')} / {dflash_config.get('attention_mode')}"
        )
    if not dflash_config.get("target_layer_ids"):
        raise ValueError("config.json has no dflash_config.target_layer_ids")
    config = dict(config)
    config["dflash_config"] = dict(dflash_config)
    config["model_type"] = "k3_dflash2"
    config["architectures"] = ["K3DFlash2MLAModel"]
    config.pop("rope_scaling", None)  # duplicate of rope_parameters
    if config.get("sliding_window"):
        config["dflash_config"]["swa_window_size"] = config.pop("sliding_window")
    for key in DROPPED_KEYS:
        config.pop(key, None)
    return config


def weight_files(src: str) -> list[str]:
    """The weight files to link: the single file, or the index and its shards."""
    single = "model.safetensors"
    index = "model.safetensors.index.json"
    if os.path.exists(os.path.join(src, single)):
        return [single]
    if os.path.exists(os.path.join(src, index)):
        with open(os.path.join(src, index)) as f:
            shards = sorted(set(json.load(f)["weight_map"].values()))
        if not shards or any(
            os.path.basename(name) != name
            or not name.endswith(".safetensors")
            or not os.path.isfile(os.path.join(src, name))
            for name in shards
        ):
            raise ValueError("Expected local safetensors shards listed in the index.")
        return [index, *shards]
    raise ValueError(f"{src} has neither {single} nor {index}")


def main() -> None:
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    src, dst = os.path.abspath(sys.argv[1]), sys.argv[2]
    with open(os.path.join(src, "config.json")) as f:
        config = prepare_config(json.load(f))
    files = weight_files(src)

    os.makedirs(dst)
    with open(os.path.join(dst, "config.json"), "w") as f:
        json.dump(config, f, indent=2)
    for name in files:
        os.symlink(os.path.join(src, name), os.path.join(dst, name))


if __name__ == "__main__":
    main()
