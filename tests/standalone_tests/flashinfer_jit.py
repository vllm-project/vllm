# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Compile, load and run a FlashInfer kernel in the CUDA test image."""

import os
from tempfile import TemporaryDirectory


def check_rmsnorm(workspace: str) -> None:
    # FlashInfer reads the workspace at import time.
    os.environ["FLASHINFER_WORKSPACE_BASE"] = workspace

    import torch
    from flashinfer.jit.norm import gen_norm_module

    # Bypass the prebuilt kernel shipped in the image.
    spec = gen_norm_module()
    library = spec.jit_library_path
    if not library.is_relative_to(workspace) or library.exists():
        raise RuntimeError(f"Expected a fresh JIT output path, got {library}")
    spec.build()
    module = spec.load(library)

    torch.manual_seed(4)
    x = torch.randn(8, 4096, device="cuda", dtype=torch.float16)
    weight = torch.randn(4096, device="cuda", dtype=torch.float16)
    out = torch.empty_like(x)
    module.rmsnorm(out, x, weight, 1e-6, False)
    expected = torch.nn.functional.rms_norm(
        x.float(), (4096,), weight.float(), eps=1e-6
    )
    torch.testing.assert_close(out, expected.half(), rtol=1e-3, atol=1e-3)
    print(f"Compiled {library.name} from scratch and verified RMSNorm")


if __name__ == "__main__":
    with TemporaryDirectory() as workspace:
        check_rmsnorm(workspace)
