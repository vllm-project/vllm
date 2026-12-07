# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for HY4 Flash Engram host-offloaded async prefetch overlap."""

from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch

from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphCapture
from vllm.config import CUDAGraphMode, VllmConfig, set_current_vllm_config
from vllm.distributed import (
    cleanup_dist_env_and_memory,
    init_distributed_environment,
    initialize_model_parallel,
)
from vllm.forward_context import set_forward_context
from vllm.models.hy_v4_flash.common import engram as engram_mod
from vllm.models.hy_v4_flash.common.engram import FlashEngram, FlashEngramLayout
from vllm.models.hy_v4_flash.common.model import HYV4FlashModelMixin
from vllm.platforms import current_platform


@pytest.fixture
def should_do_global_cleanup_after_test() -> bool:
    return current_platform.is_cuda_alike()


class _FakeStream:
    def __init__(self, name: str, log: list[tuple]) -> None:
        self.name = name
        self.log = log

    def wait_event(self, event: "_FakeEvent") -> None:
        self.log.append(("wait_event", self.name, event.name))


class _FakeEvent:
    def __init__(self, name: str, log: list[tuple]) -> None:
        self.name = name
        self.log = log

    def record(self, stream: _FakeStream) -> None:
        self.log.append(("record_event", self.name, stream.name))


def _make_config(
    layer_ids: list[int] | None = None,
    *,
    fp8: bool = False,
) -> SimpleNamespace:
    layer_ids = layer_ids or [1, 2, 4]
    return SimpleNamespace(
        hidden_size=16,
        hc_mult=2,
        vocab_size=64,
        engram_layer_ids=layer_ids,
        engram_max_ngram_size=3,
        engram_n_embed_per_ngram=16,
        engram_n_head_per_ngram=2,
        engram_pad_id=0,
        engram_seed=0,
        engram_fp8_embedding=fp8,
        engram_layer_head_vocab_sizes={lid: [[7, 11], [13, 17]] for lid in layer_ids},
    )


def _make_vllm_config(
    config: SimpleNamespace,
    *,
    cpu_offload: bool = True,
    max_num_batched_tokens: int = 8,
) -> SimpleNamespace:
    return SimpleNamespace(
        model_config=SimpleNamespace(hf_text_config=config),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=max_num_batched_tokens),
        engram_config=SimpleNamespace(
            cpu_offload=cpu_offload,
            disk_offload=False,
            embedding_across_dp=False,
            dp_shared_memory=False,
        ),
        load_config=SimpleNamespace(load_format="dummy"),
    )


def _patch_cpu_engram_env(
    monkeypatch: pytest.MonkeyPatch,
    log: list[tuple],
    *,
    main_stream: _FakeStream,
    prefetch_stream: _FakeStream,
    min_eager_rows: int = 0,
) -> None:
    """Patch CUDA stream/event/UVA hooks so FlashEngram runs on CPU."""
    active = {"stream": main_stream}
    event_counter = {"n": 0}

    monkeypatch.setattr(engram_mod, "_MIN_EAGER_PREFETCH_ROWS", min_eager_rows)
    monkeypatch.setattr(engram_mod, "is_uva_available", lambda: True)
    monkeypatch.setattr(
        engram_mod, "get_accelerator_view_from_cpu_tensor", lambda tensor: tensor
    )
    monkeypatch.setattr(engram_mod, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(engram_mod, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(engram_mod, "loads_dummy_weights", lambda _: True)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: active["stream"])
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)

    @contextmanager
    def _fake_stream_ctx(stream: _FakeStream):
        prev = active["stream"]
        active["stream"] = stream
        log.append(("enter_stream", stream.name))
        try:
            yield
        finally:
            active["stream"] = prev

    monkeypatch.setattr(torch.cuda, "stream", _fake_stream_ctx)

    def _new_event() -> _FakeEvent:
        event_counter["n"] += 1
        return _FakeEvent(f"ev{event_counter['n']}", log)

    monkeypatch.setattr(torch.cuda, "Event", _new_event)

    orig_empty = torch.empty

    def _cpu_empty(*args, **kwargs):
        kwargs.pop("pin_memory", None)
        return orig_empty(*args, **kwargs)

    monkeypatch.setattr(torch, "empty", _cpu_empty)

    def _fake_lookup_norm(
        table,
        scales,
        hashes,
        vocab_start,
        vocab_end,
        gamma,
        dtype,
        out=None,
        max_grid=None,
    ):
        log.append(("lookup_norm", active["stream"].name, out is not None, max_grid))
        num_tokens, heads = hashes.shape
        dim = table.shape[1]
        res = (
            torch.arange(1, num_tokens * heads * dim + 1, dtype=dtype).reshape(
                num_tokens, heads * dim
            )
            * 0.01
        )
        if out is None:
            return res
        out.copy_(res)
        return out

    def _fake_gated_update(
        hidden, proj, hashes, key_norm, query_norm, pre_gamma, hc_scale
    ):
        log.append(("gated_update", active["stream"].name))
        return hidden + proj[:, : hidden.shape[-1]].unsqueeze(1)

    monkeypatch.setattr(engram_mod, "lookup_norm", _fake_lookup_norm)
    monkeypatch.setattr(engram_mod, "gated_update", _fake_gated_update)
    monkeypatch.setattr(
        torch.Tensor,
        "record_stream",
        lambda self, stream: log.append(("record_stream", stream.name)),
    )


def test_init_engram_only_attaches_prefetch_after_start_layer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    log: list[tuple] = []
    main_stream = _FakeStream("main", log)
    prefetch_stream = _FakeStream("prefetch", log)
    _patch_cpu_engram_env(
        monkeypatch, log, main_stream=main_stream, prefetch_stream=prefetch_stream
    )

    config = _make_config(layer_ids=[1, 3, 5])
    vllm_config = _make_vllm_config(config, cpu_offload=True, max_num_batched_tokens=8)

    class _DummyModel(HYV4FlashModelMixin):
        def __init__(self) -> None:
            super().__init__()
            self.config = config
            self.start_layer = 2
            self.end_layer = 6
            self.layers = [SimpleNamespace() for _ in range(6)]

    model = _DummyModel()
    model.init_engram(
        vllm_config,
        "model",
        engram_prefetch_stream=prefetch_stream,  # type: ignore[arg-type]
    )

    assert model.local_engram_layer_ids == [3, 5]
    assert model.layers[2].engram_layer._prefetch_stream is None
    assert model.layers[2].engram_layer.staged_rows is None
    later = model.layers[4].engram_layer
    assert later._prefetch_stream is prefetch_stream
    assert later.staged_rows is not None
    assert tuple(later.staged_rows.shape) == (8, 32)
    assert "staged_rows" not in later.state_dict()


def test_prefetch_gating_for_offload_batch_size_and_graph_mode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    log: list[tuple] = []
    main_stream = _FakeStream("main", log)
    prefetch_stream = _FakeStream("prefetch", log)
    _patch_cpu_engram_env(
        monkeypatch,
        log,
        main_stream=main_stream,
        prefetch_stream=prefetch_stream,
        min_eager_rows=32,
    )

    config = _make_config(layer_ids=[2])
    layout = FlashEngramLayout(config)

    # cpu_offload=False never allocates staging or prefetches.
    no_offload = FlashEngram(
        _make_vllm_config(config, cpu_offload=False, max_num_batched_tokens=16),
        layout,
        layer_id=2,
        prefix="model.layers.1.engram_layer",
        prefetch_stream=prefetch_stream,  # type: ignore[arg-type]
    )
    assert no_offload.staged_rows is None
    assert not no_offload.can_prefetch(16, no_offload.proj_weight.dtype)

    engram = FlashEngram(
        _make_vllm_config(config, cpu_offload=True, max_num_batched_tokens=16),
        layout,
        layer_id=2,
        prefix="model.layers.1.engram_layer",
        prefetch_stream=prefetch_stream,  # type: ignore[arg-type]
    )
    dtype = engram.proj_weight.dtype
    # 4 local heads -> threshold 32 rows requires T >= 8 outside FULL capture.
    assert not engram.can_prefetch(0, dtype)
    assert not engram.can_prefetch(7, dtype)
    assert engram.can_prefetch(8, dtype)
    assert not engram.can_prefetch(17, dtype)
    other_dtype = torch.float16 if dtype != torch.float16 else torch.bfloat16
    assert not engram.can_prefetch(8, other_dtype)

    # Inside FULL graph capture, even T=1 prefetches (zero host replay cost).
    monkeypatch.setattr(engram_mod, "_is_full_graph_capture", lambda: True)
    assert engram.can_prefetch(1, dtype)


def test_flash_engram_prefetch_reuses_events_and_matches_inline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    log: list[tuple] = []
    main_stream = _FakeStream("main", log)
    prefetch_stream = _FakeStream("prefetch", log)
    _patch_cpu_engram_env(
        monkeypatch, log, main_stream=main_stream, prefetch_stream=prefetch_stream
    )

    config = _make_config(layer_ids=[2])
    vllm_config = _make_vllm_config(config, cpu_offload=True, max_num_batched_tokens=8)
    layout = FlashEngramLayout(config)
    engram = FlashEngram(
        vllm_config,
        layout,
        layer_id=2,
        prefix="model.layers.1.engram_layer",
        prefetch_stream=prefetch_stream,  # type: ignore[arg-type]
    )
    torch.manual_seed(0)
    engram.proj_weight.data.normal_(std=0.05)
    engram.proj_bias.data.zero_()

    hidden = torch.randn(4, 2, 16, dtype=engram.proj_weight.dtype)
    hashes = torch.randint(0, 40, (4, 4), dtype=torch.int32)

    inline_out = engram(hidden, hashes)
    assert log == [
        ("lookup_norm", "main", False, None),
        ("gated_update", "main"),
    ]

    engram._prefetch_max_grid = 15
    log.clear()
    staged = engram.prepare_embeddings(hashes, hidden.dtype)
    assert staged is not None
    assert engram.staged_rows is not None
    assert staged.data_ptr() == engram.staged_rows.data_ptr()
    log.append(("decoder_layer_compute", "main"))
    prefetched_out = engram(hidden, hashes, prefetched_x=staged)
    torch.testing.assert_close(prefetched_out, inline_out, rtol=0, atol=0)
    assert log == [
        ("record_event", "ev1", "main"),
        ("wait_event", "prefetch", "ev1"),
        ("record_stream", "prefetch"),
        ("enter_stream", "prefetch"),
        ("lookup_norm", "prefetch", True, 15),
        ("record_event", "ev2", "prefetch"),
        ("decoder_layer_compute", "main"),
        ("wait_event", "main", "ev2"),
        ("gated_update", "main"),
    ]


def test_lookup_norm_max_grid_caps_launch_grid(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vllm.models.hy_v4_flash.common import engram_ops

    launched: list[tuple[tuple[int, ...], int]] = []

    class _FakeKernel:
        def __getitem__(self, grid):
            def _launch(*args, **kwargs):
                launched.append((grid, args[5]))

            return _launch

    monkeypatch.setattr(engram_ops, "_lookup_norm_kernel", _FakeKernel())
    monkeypatch.setattr(
        engram_ops.triton,
        "next_power_of_2",
        lambda n: 1 << (n - 1).bit_length(),
        raising=False,
    )

    table = torch.zeros(32, 16, dtype=torch.bfloat16)
    hashes = torch.zeros(10, 4, dtype=torch.int32)
    gamma = torch.ones(4, 16, dtype=torch.bfloat16)

    engram_ops.lookup_norm(table, None, hashes, 0, 32, gamma, torch.bfloat16)
    engram_ops.lookup_norm(
        table, None, hashes, 0, 32, gamma, torch.bfloat16, max_grid=4
    )
    engram_ops.lookup_norm(
        table, None, hashes, 0, 32, gamma, torch.bfloat16, max_grid=64
    )
    assert launched == [((10,), 10), ((4,), 10), ((10,), 10)]

    with pytest.raises(AssertionError):
        engram_ops.lookup_norm(
            table, None, hashes, 0, 32, gamma, torch.bfloat16, max_grid=0
        )


@pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA required")
def test_lookup_norm_out_buffer_matches_allocated_cuda() -> None:
    from vllm.models.hy_v4_flash.common.engram_ops import lookup_norm

    table = torch.randn(64, 32, dtype=torch.bfloat16, device="cuda")
    hashes = torch.randint(0, 64, (16, 4), dtype=torch.int32, device="cuda")
    gamma = torch.rand(4, 32, dtype=torch.bfloat16, device="cuda") + 0.5

    ref = lookup_norm(table, None, hashes, 0, 64, gamma, torch.bfloat16)
    buf = torch.empty((32, 4 * 32), dtype=torch.bfloat16, device="cuda")
    out = lookup_norm(table, None, hashes, 0, 64, gamma, torch.bfloat16, out=buf[:16])
    assert out.data_ptr() == buf.data_ptr()
    torch.testing.assert_close(out, ref, rtol=0, atol=0)

    capped = lookup_norm(
        table, None, hashes, 0, 64, gamma, torch.bfloat16, out=buf[:16], max_grid=3
    )
    assert capped.data_ptr() == buf.data_ptr()
    torch.testing.assert_close(capped, ref, rtol=0, atol=0)

    fp8_table = (torch.randn(64, 32, device="cuda") * 20).to(torch.float8_e4m3fn)
    scales = (torch.rand(64, device="cuda") * 0.05).bfloat16()
    ref_fp8 = lookup_norm(fp8_table, scales, hashes, 0, 64, gamma, torch.bfloat16)
    capped_fp8 = lookup_norm(
        fp8_table,
        scales,
        hashes,
        0,
        64,
        gamma,
        torch.bfloat16,
        out=buf[:16],
        max_grid=3,
    )
    torch.testing.assert_close(capped_fp8, ref_fp8, rtol=0, atol=0)


@pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA required")
def test_flash_engram_cuda_uva_prefetch_and_cudagraph_parity() -> None:
    if not engram_mod.is_uva_available():
        pytest.skip("UVA required")

    with set_current_vllm_config(VllmConfig()):
        init_distributed_environment(
            world_size=1,
            rank=0,
            distributed_init_method="tcp://127.0.0.1:29591",
            local_rank=0,
        )
        initialize_model_parallel(tensor_model_parallel_size=1)
        try:
            config = _make_config(layer_ids=[2], fp8=True)
            vllm_config = _make_vllm_config(
                config, cpu_offload=True, max_num_batched_tokens=2048
            )
            layout = FlashEngramLayout(config)
            stream = torch.cuda.Stream()
            torch.set_default_dtype(torch.bfloat16)
            torch.set_default_device("cuda")
            try:
                engram = FlashEngram(
                    vllm_config,
                    layout,
                    layer_id=2,
                    prefix="model.layers.1.engram_layer",
                    prefetch_stream=stream,
                )
            finally:
                torch.set_default_device("cpu")
                torch.set_default_dtype(torch.float32)

            emb = engram.multi_head_embedding.embedding
            emb.weight.view(torch.uint8).fill_(0x38)
            emb.weight_scale_inv.fill_(0.25)
            torch.manual_seed(0)
            engram.proj_weight.normal_(0, 0.02)
            engram.proj_bias.zero_()
            engram.lookup_norm_weight.fill_(1.0)
            engram.key_norm_weight.fill_(1.0)
            engram.query_norm_weight.fill_(1.0)
            engram.hc_scale_weight.fill_(0.1)
            engram.unified_pre_gamma.fill_(1.0)

            num_emb = engram.multi_head_embedding.num_embeddings

            # Large eager batch crosses row threshold and matches inline bit-for-bit.
            hidden_lg = torch.randn(2048, 2, 16, device="cuda", dtype=torch.bfloat16)
            hashes_lg = torch.randint(
                0, num_emb, (2048, 4), device="cuda", dtype=torch.int32
            )
            ref_lg = engram(hidden_lg, hashes_lg)
            staged_lg = engram.prepare_embeddings(hashes_lg, hidden_lg.dtype)
            assert staged_lg is not None
            out_lg = engram(hidden_lg, hashes_lg, prefetched_x=staged_lg)
            torch.testing.assert_close(out_lg, ref_lg, rtol=0, atol=0)

            # Small batch: PIECEWISE skips prefetch (no extra break), FULL uses it.
            static_h = torch.randn(8, 2, 16, device="cuda", dtype=torch.bfloat16)
            static_ids = torch.randint(
                0, num_emb, (8, 4), device="cuda", dtype=torch.int32
            )
            out_buf = torch.empty_like(static_h)
            cap_stream = torch.cuda.Stream()

            def _capture(mode: CUDAGraphMode) -> BreakableCUDAGraphCapture:
                cap = BreakableCUDAGraphCapture()
                torch.accelerator.synchronize()
                with (
                    torch.cuda.stream(cap_stream),
                    set_forward_context(
                        None, VllmConfig(), cudagraph_runtime_mode=mode
                    ),
                    cap,
                ):
                    p = engram.prepare_embeddings(static_ids, static_h.dtype)
                    if mode == CUDAGraphMode.FULL:
                        assert p is not None
                    else:
                        assert p is None
                    out_buf.copy_(engram(static_h, static_ids, prefetched_x=p))
                torch.accelerator.synchronize()
                return cap

            pw_cap = _capture(CUDAGraphMode.PIECEWISE)
            full_cap = _capture(CUDAGraphMode.FULL)

            for seed in range(3):
                g = torch.Generator(device="cuda").manual_seed(100 + seed)
                static_h.copy_(
                    torch.randn(
                        8, 2, 16, generator=g, device="cuda", dtype=torch.bfloat16
                    )
                )
                static_ids.copy_(
                    torch.randint(
                        0,
                        num_emb,
                        (8, 4),
                        generator=g,
                        device="cuda",
                        dtype=torch.int32,
                    )
                )
                ref = engram(static_h, static_ids)
                pw_cap.replay()
                torch.testing.assert_close(out_buf, ref, rtol=0, atol=0)
                full_cap.replay()
                torch.testing.assert_close(out_buf, ref, rtol=0, atol=0)
        finally:
            cleanup_dist_env_and_memory()
