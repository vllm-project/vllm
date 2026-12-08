# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Check the production TP2 QSA indexer's RoPE and compressed-key layout."""

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from vllm.platforms import current_platform

BF16 = torch.bfloat16
EPS = 1e-6
ROWS = 32
HEAD_DIM = 128
MAIN_QKV = 4608
QKV_INDEX = 5248
INDEX_COLUMNS = 8448


def indexer_workspace(workspace, rows):
    # Test-only views of the production qwen4_mono::Workspace. The regions
    # preceding projection and following scores have fixed capacity.
    projection_start = ROWS * (2 * 8192 + 272 + 2048) * 2
    projection_end = projection_start + ROWS * 6144 * 2
    scores_end = workspace.numel() - (ROWS * 8 * 65 * 258 + 2080) * 4
    scores_start = scores_end - ROWS * INDEX_COLUMNS * 4
    query_start = scores_start - ROWS * 4 * HEAD_DIM * 2
    projection = workspace[projection_start:projection_end].view(BF16)
    query = workspace[query_start:scores_start].view(BF16)
    scores = workspace[scores_start:scores_end].view(torch.float32)
    return (
        projection.view(ROWS, 6144)[:rows, MAIN_QKV : MAIN_QKV + 4 * HEAD_DIM],
        query.view(ROWS, 4, HEAD_DIM)[:rows],
        scores.view(ROWS, INDEX_COLUMNS)[:rows],
    )


def _weights(device, rope):
    def zeros(*shape):
        return torch.zeros(shape, dtype=BF16, device=device)

    def fp8(*shape):
        # 0x38 and 0xb8 encode +1 and -1 in E4M3FN.
        values = torch.randint(0, 2, shape, dtype=torch.uint8, device=device)
        return (0x38 + values * 0x80).view(torch.float8_e4m3fn)

    def scale(count):
        return torch.full((count,), 1 / 64, dtype=torch.float32, device=device)

    hc = [zeros(8192), zeros(272, 8192), zeros(8192, 256)]
    return [
        *hc,
        *hc,
        fp8(2048, 2048),
        scale(1),
        zeros(256, 2048),
        zeros(1, 2048),
        fp8(256, 2048, 512).transpose(1, 2),
        scale(256),
        fp8(256, 256, 2048).transpose(1, 2),
        scale(256),
        fp8(512, 2048),
        scale(1),
        fp8(2048, 256),
        scale(1),
        fp8(QKV_INDEX, 2048),
        scale(1),
        zeros(256),
        zeros(256),
        zeros(HEAD_DIM),
        zeros(HEAD_DIM),
        rope,
    ]


def _rms(value):
    value = value.float()
    return (value * torch.rsqrt(value.square().mean(-1, keepdim=True) + EPS)).to(BF16)


def _check_shape(layer, workspace, rope, device, rows, width):
    from vllm.models.qwen4_exp.xpu.ops.qsa_indexer import qsa_select_paged_decode
    from vllm.models.qwen4_exp.xpu.qsa_indexer import apply_qsa_rope

    requests = rows // width
    context = 2304
    pages = (context + 1023) // 1024
    request = torch.arange(requests, device=device, dtype=torch.int32)
    request = request.repeat_interleave(width)
    logical = torch.arange(context - width, context, device=device).repeat(requests)
    positions = torch.arange(rows, device=device)[None, :] + torch.tensor(
        [[9], [27], [45]], device=device
    )
    table = torch.arange(
        1, requests * pages + 1, device=device, dtype=torch.int32
    ).view(requests, pages)
    rings = torch.arange(1, requests + 1, device=device, dtype=torch.int32)[:, None]
    slots = (table[request, logical // 1024] * 1024 + logical % 1024).long()
    raw_slots = ((request + 1) * 8 + logical % 8).long()
    block = logical // 4
    compressed_slots = (table[request, block // 256] * 256 + block % 256).long()
    compressed_slots[logical % 4 != 3] = -1
    kv = torch.zeros((requests * pages + 1, 1, 1024, 512), dtype=BF16, device=device)
    raw = torch.randn((requests + 1, 8, 1, 140), dtype=BF16, device=device)
    raw_position = raw[..., HEAD_DIM:].view(torch.int64)
    raw_position.copy_(torch.tensor([[[[15, 25, 35]]]], device=device))
    compressed = torch.randn(
        (requests * pages + 1, 256, 1, HEAD_DIM), dtype=BF16, device=device
    )
    selection = torch.full((rows, 2052), -1, dtype=torch.int32, device=device)
    hidden = torch.randn((rows, 8192), dtype=BF16, device=device)
    combined = torch.empty_like(hidden)
    output = torch.empty((rows, 2048), dtype=BF16, device=device)
    injection = torch.empty((rows, 4), dtype=BF16, device=device)
    torch.xpu.synchronize(device)
    dist.barrier()
    layer.qsa(
        hidden,
        None,
        None,
        combined,
        output,
        injection,
        positions,
        [table, rings, table, slots, raw_slots, compressed_slots, logical, request],
        [kv, raw, compressed],
        selection,
        rows,
        False,
    )
    torch.xpu.synchronize()

    projected, query, scores = indexer_workspace(workspace, rows)
    reference_query = apply_qsa_rope(rope, positions, _rms(projected.reshape_as(query)))
    first_position = raw_position[1:, 4, 0].transpose(0, 1).contiguous()
    pooled = raw[1:, 4:8, :, :HEAD_DIM].float().mean(1).to(BF16)
    reference_key = apply_qsa_rope(rope, first_position, _rms(pooled))
    written = compressed_slots[width - 1 :: width]
    reference_cache = compressed.clone()
    reference_cache.view(-1, 1, HEAD_DIM)[written] = reference_key
    # Each path rounds to BF16 around RMSNorm and rotary multiplication.
    torch.testing.assert_close(query, reference_query, rtol=2**-7, atol=2**-9)
    torch.testing.assert_close(
        compressed.view(-1, 1, HEAD_DIM)[written],
        reference_key,
        rtol=2**-7,
        atol=2**-9,
    )

    visible = ((logical + 1) // 4).to(torch.int32)
    top = torch.empty((rows, 512), dtype=torch.int32, device=device)
    qsa_select_paged_decode(
        reference_query, reference_cache, table, visible, 2048, 4, width, top
    )
    for i in range(rows):
        keys = compressed[table[request[i]]].view(-1, HEAD_DIM)[: visible[i]]
        exact_input_scores = query[i].float().cpu() @ keys.float().cpu().T
        exact_input_scores = exact_input_scores.clamp_min(0).sum(0)
        torch.testing.assert_close(
            scores[i, : visible[i]].cpu(), exact_input_scores, rtol=1e-5, atol=5e-5
        )
        # Any incomplete trailing block appears after the 2048 selected tokens.
        selected = set((selection[i, :2048] // 4).tolist())
        expected = set(top[i].tolist())
        assert len(selected) == len(expected) == 512
        assert len(selected.intersection(expected)) / 512 >= 0.995


def _run_rank(rank, rendezvous):
    import vllm_xpu_kernels._xpu_C  # noqa: F401

    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.distributed.parallel_state import GroupCoordinator
    from vllm.model_executor.layers.rotary_embedding.mrope import MRotaryEmbedding
    from vllm.models.qwen4_exp.xpu.specialized_decode.peer import region

    torch.manual_seed(42 + rank)
    torch.set_num_threads(2)
    torch.xpu.set_device(rank)
    device = torch.device("xpu", rank)
    dist.init_process_group("gloo", init_method=rendezvous, world_size=2, rank=rank)
    group = GroupCoordinator([[0, 1]], rank, "gloo", use_device_communicator=False)
    try:
        with set_current_vllm_config(VllmConfig()):
            rope = MRotaryEmbedding(
                128,
                64,
                128,
                10000,
                True,
                BF16,
                mrope_section=[11, 11, 10],
                mrope_interleaved=True,
            ).to(device)
        ops = torch.ops.qwen4_mono
        # Load both short QSA variants before coordinating peer launches.
        resources = ops.kernel_resources(True)
        assert len(resources) == 4 and resources[0] >= 32, resources
        workspace = torch.empty(ops.workspace_bytes(), dtype=torch.uint8, device=device)
        control = torch.zeros(ops.control_words(), dtype=torch.int32, device=device)
        ipc = region(1, group)
        layer = torch.classes.qwen4_mono.Layer(
            ipc, 0, workspace, control, _weights(device, rope.cos_sin_cache), True, EPS
        )
        for rows, width in ((1, 1), (8, 1), (4, 4)):
            _check_shape(layer, workspace, rope, device, rows, width)
            health = int(ipc.health()[0]) & 0xFFFFFFFF
            assert health == 0, (
                f"rank {rank}, rows {rows}, width {width}, health=0x{health:08x}"
            )
    finally:
        group.destroy()
        dist.destroy_process_group()


@pytest.mark.skipif(
    not current_platform.is_xpu() or torch.xpu.device_count() < 2,
    reason="requires two XPU devices and the Qwen4 mono kernel",
)
def test_mono_qsa_indexer_matches_standard_rope(tmp_path):
    pytest.importorskip("vllm_xpu_kernels._xpu_C", exc_type=ImportError)
    if not hasattr(torch.ops.qwen4_mono, "supported"):
        pytest.skip("requires the Qwen4 mono extension")
    for rank in range(2):
        with torch.xpu.device(rank):
            if not torch.ops.qwen4_mono.supported():
                pytest.skip("requires two devices that support Qwen4 mono")
    mp.spawn(_run_rank, args=((tmp_path / "tp").as_uri(),), nprocs=2, join=True)
