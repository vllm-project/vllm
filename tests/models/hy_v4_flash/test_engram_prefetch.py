# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for HY4 Flash Engram host-offloaded async prefetch overlap."""

from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch

from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphCapture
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

    def wait_stream(self, other: "_FakeStream") -> None:
        self.log.append(("wait_stream", self.name, other.name))

    def wait_event(self, event: "_FakeEvent") -> None:
        self.log.append(("wait_event", self.name, event.name))


class _FakeEvent:
    def __init__(self, name: str, log: list[tuple]) -> None:
        self.name = name
        self.log = log

    def record(self, stream: _FakeStream) -> None:
        self.log.append(("record_event", self.name, stream.name))


def _make_config(layer_ids: list[int] | None = None) -> SimpleNamespace:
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
        engram_fp8_embedding=False,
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
) -> dict[str, _FakeStream]:
    """Patch CUDA stream/event/UVA hooks so FlashEngram runs on CPU."""
    active = {"stream": main_stream}
    event_counter = {"n": 0}

    monkeypatch.setattr(engram_mod, "is_uva_available", lambda: True)
    monkeypatch.setattr(
        engram_mod, "get_accelerator_view_from_cpu_tensor", lambda tensor: tensor
    )
    monkeypatch.setattr(engram_mod, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(engram_mod, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(engram_mod, "loads_dummy_weights", lambda _: True)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: active["stream"])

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

    # `pin_memory=True` fails without a CUDA runtime; keep CPU tensors unpinned.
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
    return active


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
    # layer_id=3 -> idx=2 == start_layer: no preceding layer on this PP stage.
    first_engram = model.layers[2].engram_layer
    assert first_engram._prefetch_stream is None
    assert first_engram.staged_rows is None
    # layer_id=5 -> idx=4 > start_layer: preceded by layers 2 and 3.
    later_engram = model.layers[4].engram_layer
    assert later_engram._prefetch_stream is prefetch_stream
    assert later_engram.staged_rows is not None
    assert tuple(later_engram.staged_rows.shape) == (8, 32)
    # Staged buffer must be non-persistent so checkpoints stay clean.
    assert "staged_rows" not in later_engram.state_dict()


def test_cpu_offload_disabled_skips_prefetch_and_staging(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    log: list[tuple] = []
    main_stream = _FakeStream("main", log)
    prefetch_stream = _FakeStream("prefetch", log)
    _patch_cpu_engram_env(
        monkeypatch, log, main_stream=main_stream, prefetch_stream=prefetch_stream
    )

    config = _make_config(layer_ids=[2])
    vllm_config = _make_vllm_config(config, cpu_offload=False, max_num_batched_tokens=8)
    layout = FlashEngramLayout(config)
    engram = FlashEngram(
        vllm_config,
        layout,
        layer_id=2,
        prefix="model.layers.1.engram_layer",
        prefetch_stream=prefetch_stream,  # type: ignore[arg-type]
    )
    assert engram._prefetch_stream is None
    assert engram.staged_rows is None
    hashes = torch.randint(0, 40, (4, 4), dtype=torch.int32)
    assert engram.prepare_embeddings(hashes, engram.proj_weight.dtype) is None


def test_flash_engram_prefetch_stream_ordering_and_parity(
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

    # Inline reference (direct call without prepare_embeddings).
    inline_out = engram(hidden, hashes)
    assert log == [
        ("lookup_norm", "main", False, None),
        ("gated_update", "main"),
    ]

    # Prefetched path passes the background SM grid cap through to lookup_norm.
    engram._prefetch_max_grid = 39
    log.clear()
    staged = engram.prepare_embeddings(hashes, hidden.dtype)
    assert staged is not None
    assert engram.staged_rows is not None
    assert staged.data_ptr() == engram.staged_rows.data_ptr()

    # Simulate preceding decoder layer compute on main stream between fork and join.
    log.append(("decoder_layer_compute", "main"))

    prefetched_out = engram(hidden, hashes, prefetched_x=staged)
    torch.testing.assert_close(prefetched_out, inline_out, rtol=0, atol=0)
    assert log == [
        ("wait_stream", "prefetch", "main"),
        ("record_stream", "prefetch"),
        ("enter_stream", "prefetch"),
        ("lookup_norm", "prefetch", True, 39),
        ("record_event", "ev1", "prefetch"),
        ("decoder_layer_compute", "main"),
        ("wait_event", "main", "ev1"),
        ("gated_update", "main"),
    ]

    # Fallback guards: batch > max_num_batched_tokens or mismatched dtype skip prefetch.
    big_hashes = torch.randint(0, 40, (9, 4), dtype=torch.int32)
    assert engram.prepare_embeddings(big_hashes, hidden.dtype) is None
    other_dtype = torch.float16 if hidden.dtype != torch.float16 else torch.bfloat16
    assert engram.prepare_embeddings(hashes, other_dtype) is None


def test_flash_engram_prefetch_uses_breakable_cudagraph_eager_breaks(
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
    engram.proj_weight.data.zero_()
    engram.proj_bias.data.zero_()

    # Simulate an active BreakableCUDAGraphCapture without needing a CUDA device.
    recorded_eagers: list = []

    class _FakeCapture:
        _capturing = True

        def add_eager(self, fn):
            recorded_eagers.append(fn)
            return fn()

    monkeypatch.setattr(
        BreakableCUDAGraphCapture, "current", classmethod(lambda cls: _FakeCapture())
    )
    monkeypatch.setattr(
        "vllm.compilation.breakable_cudagraph._weak_ref_capture_arg", lambda x: x
    )

    hidden = torch.randn(3, 2, 16, dtype=engram.proj_weight.dtype)
    hashes = torch.randint(0, 40, (3, 4), dtype=torch.int32)

    staged = engram.prepare_embeddings(hashes, hidden.dtype)
    assert staged is not None
    _ = engram(hidden, hashes, prefetched_x=staged)

    # Exactly two eager breaks recorded: _start_prefetch and _finish_prefetch.
    assert len(recorded_eagers) == 2

    # Replay the recorded eager callables without re-entering Python forward().
    log.clear()
    recorded_eagers[0]()
    log.append(("replayed_graph_segment", "main"))
    recorded_eagers[1]()
    assert log == [
        ("wait_stream", "prefetch", "main"),
        ("record_stream", "prefetch"),
        ("enter_stream", "prefetch"),
        ("lookup_norm", "prefetch", True, None),
        ("record_event", "ev1", "prefetch"),
        ("replayed_graph_segment", "main"),
        ("wait_event", "main", "ev1"),
    ]


def test_lookup_norm_max_grid_caps_launch_grid(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vllm.models.hy_v4_flash.common import engram_ops

    launched: list[tuple[tuple[int, ...], int]] = []

    class _FakeKernel:
        def __getitem__(self, grid):
            def _launch(*args, **kwargs):
                # 6th positional arg is num_tokens.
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

    # Persistent grid-stride path (max_grid < num_tokens, non-divisible).
    capped = lookup_norm(
        table, None, hashes, 0, 64, gamma, torch.bfloat16, out=buf[:16], max_grid=3
    )
    assert capped.data_ptr() == buf.data_ptr()
    torch.testing.assert_close(capped, ref, rtol=0, atol=0)

    # FP8 table + scales with capped persistent grid.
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
