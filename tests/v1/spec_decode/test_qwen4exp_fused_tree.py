# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import ctypes
import hashlib
import json
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm.v1.worker.gpu.spec_decode import tree_dyn
from vllm.v1.worker.gpu.spec_decode.dflash2 import native_ddtree_hash
from vllm.v1.worker.gpu.spec_decode.dflash2.fused_ddtree import FusedV8Tree
from vllm.v1.worker.gpu.spec_decode.dflash2.hybrid_ddtree import HybridV8Tree
from vllm.v1.worker.gpu.spec_decode.dflash2.v16_device_ddtree import DeviceGuardV16


def buffers(device, width=8):
    rows = 3
    beam, topk = (2, 6) if width == 8 else (4, 4)
    ws = tree_dyn.DynamicTreeWorkspace(
        rows, width, 7, beam, topk, 1, torch.bfloat16, device
    )
    cix = torch.zeros_like(ws.par)
    topo = SimpleNamespace(
        **{
            name: torch.full(shape, -9, dtype=torch.int32, device=device)
            for name, shape in {
                "parent": (rows, width),
                "depth": (rows, width),
                "anc": (rows, width, 8),
                "children": (rows, width, width - 1),
            }.items()
        }
    )
    draft = torch.full((rows, width - 1), -9, dtype=torch.int64, device=device)
    return ws, cix, topo, draft


def test_image_requires_local_build_manifest(tmp_path, monkeypatch):
    monkeypatch.setattr(native_ddtree_hash, "__file__", str(tmp_path / "worker.py"))
    name = "example.cubin"
    image = b"image"
    manifest = tmp_path / "native_ddtree_build.json"
    check = native_ddtree_hash.check_image
    assert not check(name, image)
    for invalid in ("{", "[]", "{}"):
        manifest.write_text(invalid)
        assert not check(name, image)
    manifest.write_text(json.dumps({name: hashlib.sha256(image).hexdigest()}))
    assert check(name, image)
    assert not check(name, image + b"changed")
    assert not check("other.cubin", image)


def test_fused_tree_cpu_falls_back(monkeypatch):
    monkeypatch.setenv("Q38_FUSED_DDTREE", "1")
    ws, cix, _, _ = buffers("cpu")
    ids = torch.zeros(3, 7, 16, dtype=torch.int64)
    scores = torch.zeros(3, 7, 16, 16)
    assert FusedV8Tree.for_model(ws, ids, scores, cix) is None


@pytest.mark.parametrize(
    "builder, env, width",
    [
        (FusedV8Tree, "Q38_FUSED_DDTREE", 8),
        (HybridV8Tree, "Q38_HYBRID_DDTREE", 8),
        (DeviceGuardV16, "Q38_V16_DEVICE_DDTREE", 16),
    ],
)
@pytest.mark.parametrize("case", ["finite", "tie"])
def test_all_five_tables(case, builder, env, width, monkeypatch):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0):
        pytest.skip("Requires SM120 with the optional DDTree kernels")
    monkeypatch.setenv(env, "1")
    generator = torch.Generator().manual_seed(6)
    ids = torch.randint(0, 10000, (3, 7, 16), generator=generator).cuda()
    scores = torch.randn(3, 7, 16, 16, generator=generator).cuda()
    if case == "tie":
        scores.zero_()
    slot = torch.tensor([2], dtype=torch.int64, device="cuda")
    old, new = buffers("cuda", width), buffers("cuda", width)
    tree_dyn.ddtree_build(old[0], 1, ids, scores, slot, old[1])
    tree_dyn.dyn_select(old[0], 1, old[2], old[3])
    backend = builder.for_model(new[0], ids, scores, new[1])
    if backend is None:
        pytest.skip("Build the optional DDTree backend to compare tree outputs")
    assert not backend.try_build(2, ids, scores, slot, new[2], new[3])
    assert backend.try_build(1, ids, scores, slot, new[2], new[3])
    for name in ("parent", "depth", "anc", "children"):
        assert torch.equal(getattr(old[2], name), getattr(new[2], name))
        assert torch.all(getattr(new[2], name)[:2] == -9)
    assert torch.equal(old[3], new[3])
    assert torch.all(new[3][1:] == -9)


@pytest.mark.parametrize(
    "builder, width, guard, repair, arena_words, offsets, shared_bytes",
    [
        (
            HybridV8Tree,
            8,
            "q38_ddtree_build_kc6_guarded",
            b"q38_hybrid_repair",
            704,
            (128, 768, 1152, 1536, 1920, 2304, 2688),
            64,
        ),
        (
            DeviceGuardV16,
            16,
            "q38_ddtree_v16_guarded",
            b"q38_v16_repair",
            928,
            (128, 1024, 1536, 2048, 2560, 3072, 3584),
            128,
        ),
    ],
)
def test_guarded_launch_abi(
    builder, width, guard, repair, arena_words, offsets, shared_bytes, monkeypatch
):
    # Record both native calls without requiring a CUDA context or compiled images.
    driver, library = Mock(), Mock()
    for name in (
        "cuCtxGetCurrent",
        "cuModuleLoadData",
        "cuModuleGetFunction",
        "cuLaunchKernel",
    ):
        getattr(driver, name).return_value = 0
    guarded = getattr(library, guard)
    guarded.return_value = 0
    monkeypatch.setattr(ctypes, "CDLL", lambda _: driver)
    monkeypatch.setattr(torch.accelerator, "device_index", lambda _: nullcontext())
    stream = 123
    monkeypatch.setattr(
        torch.cuda, "current_stream", lambda _: SimpleNamespace(cuda_stream=stream)
    )
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    _, _, topo, draft = buffers("cpu", width)
    ids = torch.zeros(3, 7, 16, dtype=torch.int64)
    scores = torch.zeros(3, 7, 16, 16)
    slot = torch.tensor([2], dtype=torch.int64)
    backend = builder(ids, scores, library, b"image")
    backend.observe_flags = True

    assert driver.cuModuleGetFunction.call_args.args[-1] == repair
    assert not backend.try_build(2, ids, scores, slot, topo, draft)
    assert backend.try_build(1, ids, scores, slot, topo, draft)
    flag = backend.last_flag.data_ptr()
    assert backend.last_flag.numel() == arena_words
    outputs = [t.data_ptr() for t in (topo.parent, topo.depth, topo.anc, topo.children)]
    assert guarded.call_args.args == (
        width,
        ids.data_ptr(),
        scores.data_ptr(),
        slot.data_ptr(),
        *outputs,
        draft.data_ptr(),
        flag,
        stream,
    )
    args = driver.cuLaunchKernel.call_args.args
    assert args[1:9] == (1, 1, 1, 128, 1, 1, shared_bytes, stream)
    pointers = [ctypes.cast(p, ctypes.POINTER(ctypes.c_void_p))[0] for p in args[9]]
    assert pointers == [
        flag,
        ids.data_ptr(),
        scores.data_ptr(),
        slot.data_ptr(),
        *(flag + k for k in offsets),
        draft.data_ptr(),
        *outputs,
        None,
        None,
    ]
