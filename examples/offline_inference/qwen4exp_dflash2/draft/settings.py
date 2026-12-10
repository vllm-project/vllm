"""Build DFlash2 settings for the single-GPU Qwen3.8 integration checkout."""

import argparse
import json
import os
from pathlib import Path

DRAFT_MODEL = "incoai/Qwen3.8-Flash-Next-DFlash2"
DRAFT_REVISION = "a22a1744e85c17364dcc54a6a420af7135d4c7f6"
TREE_WIDTHS = {8: 2, 16: 4, 32: 6, 64: 10}


def draft_settings(
    *,
    width=8,
    head="nvfp4",
    body="nvfp4",
    tree="frozen",
    model=DRAFT_MODEL,
    factors=None,
):
    """Return the engine speculative_config and the draft-specific environment."""
    if width not in TREE_WIDTHS or head not in {
        "bf16",
        "nvfp4",
        "sph4-r128",
        "sph4-r256",
    }:
        raise ValueError(f"Unsupported verify width {width} or candidate head {head}")
    if body not in {"bf16", "nvfp4"} or tree not in {
        "frozen",
        "native",
        "device",
        "fused",
    }:
        raise ValueError(f"Unsupported body {body} or tree builder {tree}")
    if tree == "device" and width not in (8, 16):
        raise ValueError("The guarded device tree supports widths 8 and 16")
    if tree == "fused" and width != 8:
        raise ValueError("The single-CTA tree supports only width 8")
    native = tree == "native" and width != 8
    spec = {
        "method": "dflash",
        "model": model,
        "num_speculative_tokens": width - 1,
        "speculative_token_tree": f"dynamic:{width - 1}:7:{TREE_WIDTHS[width]}",
    }
    if model == DRAFT_MODEL:
        spec["revision"] = DRAFT_REVISION
    env = {
        "Q38_DDTREE_KC": "6" if width == 8 else "4",
        "Q38_SPH4": "",
        "Q38_HYBRID_DDTREE": "1"
        if width == 8 and tree in ("native", "device")
        else "0",
        "Q38_FUSED_DDTREE": "1" if tree == "fused" else "0",
        "Q38_V16_DEVICE_DDTREE": "1" if width == 16 and tree == "device" else "0",
        "Q38_NATIVE_DDTREE": "1" if native else "0",
    }
    if body == "nvfp4":
        spec["quantization"] = "nvfp4_w4a16"
    if head == "nvfp4":
        spec["draft_lm_head_quantization"] = "nvfp4"
    elif head.startswith("sph4-r"):
        rank = head.removeprefix("sph4-r")
        directory = Path(
            os.environ.get("Q38_SPH4_FACTORS_DIR", Path(__file__).with_name("factors"))
        )
        stem = f"sph4_dfl_r{rank}_s32768"
        if factors:
            table = Path(factors)
        else:
            table = directory / (stem + ".safetensors")
            if not table.exists() and (directory / (stem + ".pt")).exists():
                table = directory / (stem + ".pt")
        if not table.is_file():
            raise ValueError(
                f"Missing DFlash2 calibration table {table}. "
                "Fit it with prepare_sph4.py and supply its path."
            )
        if table.suffix == ".safetensors":
            from safetensors import safe_open

            with safe_open(table, framework="np") as reader:
                shape = reader.get_slice("P").get_shape()
        elif table.suffix == ".pt":
            import torch

            shape = torch.load(table, map_location="cpu", weights_only=True)["P"].shape
        else:
            raise ValueError("SPH4 factors must be a .safetensors or .pt file")
        if len(shape) != 2 or shape[1] != int(rank):
            raise ValueError(f"Expected rank {rank} factors, got shape {shape}")
        env["Q38_SPH4"] = str(table.resolve())
    return {"speculative_config": spec, "environment": env}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--width", type=int, default=8, choices=TREE_WIDTHS)
    parser.add_argument(
        "--head",
        default="nvfp4",
        choices=("bf16", "nvfp4", "sph4-r128", "sph4-r256"),
    )
    parser.add_argument("--body", choices=("bf16", "nvfp4"), default="nvfp4")
    parser.add_argument(
        "--tree", choices=("frozen", "native", "device", "fused"), default="frozen"
    )
    parser.add_argument("--model", default=DRAFT_MODEL)
    parser.add_argument("--factors", type=Path)
    print(json.dumps(draft_settings(**vars(parser.parse_args())), indent=2))


if __name__ == "__main__":
    main()
