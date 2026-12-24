# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU tests of the GLM-5.4 specialized decode: switch, refusals, step routing and
the slot contract against vLLM's own layer sequence."""

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from vllm.config import CompilationMode, CUDAGraphMode
from vllm.models.glm_loop.amd.specialized_decode import decode as decode_mod
from vllm.models.glm_loop.amd.specialized_decode import tp as tp_mod
from vllm.models.glm_loop.amd.specialized_decode.spec import (
    capture_step_widths,
    specialized_decode_config,
)

HIDDEN = 32


def vllm_config(**overrides):
    cfg = SimpleNamespace(
        parallel_config=SimpleNamespace(
            tensor_parallel_size=8,
            pipeline_parallel_size=1,
            data_parallel_size=1,
            decode_context_parallel_size=1,
            prefill_context_parallel_size=1,
            use_ubatching=False,
            enable_expert_parallel=False,
            enable_eplb=False,
        ),
        lora_config=None,
        weight_transfer_config=None,
        model_config=SimpleNamespace(enable_sleep_mode=False),
        offload_config=SimpleNamespace(
            uva=SimpleNamespace(cpu_offload_gb=0),
            prefetch=SimpleNamespace(offload_group_size=0),
        ),
        compilation_config=SimpleNamespace(mode=CompilationMode.NONE),
        aux_output_config=SimpleNamespace(enable_return_routed_experts=False),
        speculative_config=SimpleNamespace(method="mtp", num_speculative_tokens=3),
        kernel_config=SimpleNamespace(monokernel=True),
        additional_config={},
    )
    for name, value in overrides.items():
        obj = cfg
        *path, last = name.split("__")
        for part in path:
            obj = getattr(obj, part)
        setattr(obj, last, value)
    return cfg


def test_switch():
    off = vllm_config(kernel_config__monokernel=False)
    assert specialized_decode_config(off) is None
    config = specialized_decode_config(vllm_config())
    assert (config.tp_size, config.q, config.widths) == (8, 4, (4, 8, 12, 16))
    config = specialized_decode_config(
        vllm_config(
            kernel_config__monokernel=False,
            additional_config={"decode_backend": "latency_specialized"},
            speculative_config=None,
        )
    )
    assert (config.q, config.widths) == (1, (4, 8, 12, 16))
    with pytest.raises(ValueError, match="decode_backend"):
        specialized_decode_config(
            vllm_config(
                kernel_config__monokernel=False,
                additional_config={"decode_backend": "fast"},
            )
        )


def test_ffn_switch():
    config = specialized_decode_config(vllm_config())
    assert (config.launch_rows, config.ffn) == ((4, 8, 12), False)
    extra = {"decode_ffn_launch": True}
    assert specialized_decode_config(vllm_config(additional_config=extra)).ffn
    with pytest.raises(ValueError, match="decode_ffn_launch"):
        extra = {"decode_ffn_launch": "yes"}
        specialized_decode_config(vllm_config(additional_config=extra))


def test_dual_attention_switch():
    assert not specialized_decode_config(vllm_config()).dual
    assert dual_config().dual and not dual_config().ffn
    with pytest.raises(ValueError, match="decode_dual_attention_launch"):
        extra = {"decode_dual_attention_launch": 1}
        specialized_decode_config(vllm_config(additional_config=extra))


@pytest.mark.parametrize(
    ("max_num_seqs", "requests", "want"),
    [
        # --max-cudagraph-capture-size 32: no 12-row graph of 3 requests
        (8, [1, 2, 4, 6, 8], [1, 2, 3, 4, 6, 8]),
        (2, [1, 2], [1, 2]),
        (8, [], []),
    ],
)
def test_every_served_width_has_a_graph(max_num_seqs, requests, want):
    compilation = SimpleNamespace(
        decode_cudagraph_capture_request_sizes=requests,
        cudagraph_capture_sizes=[4 * n for n in requests],
    )
    config = SimpleNamespace(
        compilation_config=compilation,
        scheduler_config=SimpleNamespace(max_num_seqs=max_num_seqs),
    )
    capture_step_widths(specialized_decode_config(vllm_config()), config)
    assert compilation.decode_cudagraph_capture_request_sizes == want
    assert compilation.cudagraph_capture_sizes == [4 * n for n in want]


def test_refusals_list_every_reason():
    with pytest.raises(ValueError) as err:
        specialized_decode_config(
            vllm_config(
                parallel_config__tensor_parallel_size=4,
                parallel_config__enable_eplb=True,
                speculative_config__method="eagle3",
            )
        )
    for reason in ("tensor parallel size", "EPLB", "only mtp"):
        assert reason in str(err.value)
    # 7 rows a request fill no step width
    seven_rows = vllm_config(speculative_config__num_speculative_tokens=6)
    with pytest.raises(ValueError, match="7 rows"):
        specialized_decode_config(seven_rows)


def step_context(rows=4, **overrides):
    metadata = SimpleNamespace(
        num_prefills=0,
        num_actual_tokens=rows,
        block_table=torch.zeros(1, 8, dtype=torch.int32),
        req_id_per_token=torch.zeros(rows, dtype=torch.int32),
    )
    context = SimpleNamespace(
        ubatch_slices=None,
        cudagraph_runtime_mode=CUDAGraphMode.NONE,
        attn_metadata={"layers.0": metadata},
        slot_mapping={"layers.0": torch.zeros(rows, dtype=torch.int64)},
    )
    for name, value in overrides.items():
        setattr(metadata if hasattr(metadata, name) else context, name, value)
    return context


@pytest.mark.parametrize(
    ("overrides", "why"),
    [
        ({}, None),
        ({"cudagraph_runtime_mode": CUDAGraphMode.FULL}, None),
        ({"cudagraph_runtime_mode": CUDAGraphMode.PIECEWISE}, "piecewise graph"),
        ({"ubatch_slices": [0]}, "microbatched"),
        ({"num_prefills": 1}, "not a pure decode step"),
        ({"num_actual_tokens": 3}, "not a pure decode step"),
        ({"block_table": torch.zeros(8, 1).int().T}, None),
        ({"block_table": torch.zeros(8, 2).int().T}, "block table layout"),
    ],
)
def test_step_refusal(overrides, why):
    context = step_context(4, **overrides)
    positions = torch.arange(4)
    args = (context, ["layers.0"])
    assert decode_mod.step_refusal(*args, positions, (4, 8)) == why
    assert decode_mod.step_refusal(*args, positions, (8,)) == "rows"
    # MRoPE positions are [3, rows]
    assert decode_mod.step_refusal(*args, positions.expand(3, 4), (4, 8)) == why


class FakeBuilder:
    """A builder's own request ids over the group's block table, as
    ROCMAiterMLASparseMetadataBuilder keeps them."""

    requires_block_table_width = False
    supports_update_block_table = False

    def __init__(self, spec, layer_names, vllm_config, device):
        self.requests = torch.zeros(64, dtype=torch.int32)

    def build(self, common_prefix_len, common, **kwargs):
        ends = common.query_start_loc_cpu.diff()
        rows = torch.arange(len(ends)).repeat_interleave(ends)
        self.requests[: len(rows)] = rows
        return SimpleNamespace(
            num_prefills=0,
            num_actual_tokens=common.num_actual_tokens,
            block_table=common.block_table_tensor,
            req_id_per_token=self.requests[: len(rows)],
        )

    def build_for_cudagraph_capture(self, common):
        return self.build(0, common)


LATER = range(54, 82)
INDEX_SLOTS = {0, 1, 2, *range(6, 54, 4), *range(82, 106, 4)}


def server_context(monkeypatch, for_capture=False):
    """Two 4-row requests at 100 and 200 tokens under vLLM's own grouping of this
    model's 106 slots: the full-attention KV cache group splits into index and shared
    layers, each with its metadata builder, and the later cycle's sliding-window layers
    are a second KV cache group."""
    from vllm.v1.core.kv_cache_planning import _get_packed_kv_cache_groups
    from vllm.v1.core.single_type_kv_cache_manager import (
        FullAttentionManager,
        SlidingWindowManager,
    )
    from vllm.v1.kv_cache_interface import (
        KVCacheConfig,
        KVCacheLayout,
        MLAAttentionSpec,
    )
    from vllm.v1.worker.gpu import attn_utils

    def mla_spec(width, **kwargs):
        return MLAAttentionSpec(
            block_size=64, num_kv_heads=1, head_size=width, dtype=torch.uint8, **kwargs
        )

    def layer_config(slot):
        spec = mla_spec(576, is_index_group_leader=slot in INDEX_SLOTS)
        if slot in LATER:
            return SlidingWindowManager.layer_config(spec, sliding_window=128)
        return FullAttentionManager.layer_config(spec)

    backend = SimpleNamespace(
        full_cls_name=lambda: ("tests", "Backend"),
        get_name=lambda: "BACKEND",
        get_builder_cls=lambda: FakeBuilder,
        get_supported_kernel_block_sizes_for_layers=lambda spec, names: [64],
    )
    configs = {}
    for slot in range(106):
        configs[f"layers.{slot}"] = layer_config(slot)
        if slot in INDEX_SLOTS:
            configs[f"layers.{slot}.k_cache"] = FullAttentionManager.layer_config(
                mla_spec(132)
            )
    layers = {
        name: SimpleNamespace(num_heads=8, get_attn_backend=lambda: backend)
        for name in configs
    }
    groups = _get_packed_kv_cache_groups(
        SimpleNamespace(
            cache_config=SimpleNamespace(
                get_resolved_kv_cache_layout=lambda: KVCacheLayout.BLHNC
            )
        ),
        configs,
    )
    assert groups is not None
    monkeypatch.setattr(attn_utils, "get_shared_kv_cache_layers", lambda config: {})
    monkeypatch.setattr(
        attn_utils,
        "get_layers_from_vllm_config",
        lambda config, kind, names=None: {
            name: layers[name] for name in (layers if names is None else names)
        },
    )
    monkeypatch.setattr(
        attn_utils,
        "get_kv_sharing_fast_prefill_eligible_layers",
        lambda config, drafts: set(),
    )
    monkeypatch.setattr(attn_utils, "get_attn_cg_support", lambda *args: None)
    monkeypatch.setattr(attn_utils, "get_num_ubatches", lambda config: 1)
    kv_config = KVCacheConfig(10, [], groups)
    attn_groups, _, _ = attn_utils.init_attn_backend(
        kv_config,
        SimpleNamespace(parallel_config=None),
        torch.device("cpu"),
        kernel_block_sizes=[64] * len(groups),
    )
    assert sorted(len(g) for g in attn_groups) == [1, 3]

    starts = torch.tensor([0, 4, 8], dtype=torch.int32)
    # blocks of every group in an order of their own
    order = torch.Generator().manual_seed(0)
    tables = [
        torch.randperm(8 * 16, generator=order).view(8, 16).to(torch.int32)
        for _ in groups
    ]
    positions = torch.tensor([96, 97, 98, 99, 196, 197, 198, 199])
    requests = torch.tensor([0] * 4 + [1] * 4)
    slot_mappings = torch.stack(
        [t[requests, positions // 64].long() * 64 + positions % 64 for t in tables]
    )
    context = step_context(8)
    context.attn_metadata = attn_utils.build_attn_metadata(
        attn_groups=attn_groups,
        num_reqs=2,
        num_tokens=8,
        query_start_loc_gpu=starts,
        query_start_loc_cpu=starts,
        max_query_len=4,
        seq_lens=torch.tensor([100, 200]),
        max_seq_len=200,
        block_tables=[table[:2] for table in tables],
        slot_mappings=slot_mappings,
        kv_cache_config=kv_config,
        for_cudagraph_capture=for_capture,
    )
    context.slot_mapping = attn_utils.build_slot_mappings_by_layer(
        slot_mappings, kv_config
    )
    return context, positions, requests


@pytest.mark.parametrize("for_capture", [False, True])
def test_step_with_the_servers_kv_cache_groups(monkeypatch, for_capture):
    context, _, _ = server_context(monkeypatch, for_capture)
    served = [f"layers.{slot}" for slot in range(106) if slot not in LATER]
    metadata = [context.attn_metadata[name] for name in served]
    assert len(served) == 78 and len({id(m) for m in metadata}) == 2
    assert all(m.req_id_per_token.tolist() == [0] * 4 + [1] * 4 for m in metadata)
    positions = torch.arange(8)
    assert decode_mod.step_refusal(context, served, positions, (4, 8)) is None
    # a layer of the other KV cache group is refused, not served from this one's table
    mixed = [*served, "layers.54"]
    why = decode_mod.step_refusal(context, mixed, positions, (4, 8))
    assert why == "layers with different block tables"
    # and served from its own
    window = [f"layers.{slot}" for slot in LATER]
    assert decode_mod.step_refusal(context, window, positions, (4, 8)) is None


def bare_launch(config):
    """An AttentionLaunch over the 106 slots without weights, kernels or scratch."""
    from vllm.models.glm_loop.amd.specialized_decode import attention

    launch = object.__new__(attention.AttentionLaunch)
    launch.config = config
    launch.parts = {
        w: attention.split_rows(w, config.launch_rows) for w in config.widths
    }
    launch.attn, launch.kinds, launch.source = {}, {}, {}
    launch.ordinal, launch.topk = {}, {}
    launch.counts = {attention.SHARED: 0, attention.INDEX: 0, attention.DUAL: 0}
    launch.strides = (stride, stride, stride) = (attention.PAGE * 576 * 4,) * 3
    arenas = [torch.zeros(4 * stride, dtype=torch.uint8) for _ in range(106)]
    buffer = None
    for slot in range(106):
        cache = arenas[slot].as_strided((4, 64, 576), (stride, 576, 1))
        attn = SimpleNamespace(
            layer_name=f"layers.{slot}",
            kv_cache=cache,
            loop_step_cache=None,
            indexer=None,
            skip_topk=slot not in INDEX_SLOTS,
            _get_rope_inputs=lambda p: (p, torch.zeros(1000, 64), None),
        )
        if slot in LATER:
            launch.source[slot] = slot - 28
            attn.loop_source_layer_name = f"layers.{slot - 28}"
            attn.topk_indices_buffer = launch.attn[slot - 28].topk_indices_buffer
        else:
            if slot in INDEX_SLOTS:
                buffer = object()
                index = arenas[slot].as_strided((4, 64, 132), (stride, 132, 1))
                k_cache = SimpleNamespace(
                    prefix=f"layers.{slot}.k_cache",
                    kv_cache=index,
                    uses_shuffled_layout=True,
                )
                attn.indexer = SimpleNamespace(k_cache=k_cache)
            attn.topk_indices_buffer = buffer
        kind = attention.kind_of(attn)
        launch.attn[slot], launch.kinds[slot] = attn, kind
        launch.ordinal[slot] = launch.counts[kind]
        launch.counts[kind] += 1
        launch.topk.setdefault(
            id(attn.topk_indices_buffer), torch.zeros(8, dtype=torch.int32)
        )
    launch.builds = [
        attention.Build(rows, kind, count * launch._repeats(rows))
        for rows in config.launch_rows
        for kind, count in launch.counts.items()
    ]
    launch.words = torch.zeros(len(launch.builds), 16, dtype=torch.int32)
    return launch


def dual_config():
    extra = {"decode_dual_attention_launch": True}
    return specialized_decode_config(vllm_config(additional_config=extra))


@pytest.mark.parametrize("for_capture", [False, True])
def test_dual_launch_inputs_from_the_servers_groups(monkeypatch, for_capture):
    """The later cycle's launches read this step's window from their own KV cache
    group's block table, and the source slot's cache, top-k and weights."""
    from aiter.ops.flydsl.kernels import tensor_shim

    from vllm.models.glm_loop.amd.specialized_decode import attention

    context, positions, requests = server_context(monkeypatch, for_capture)
    launch = bare_launch(dual_config())
    assert launch.counts == {"shared": 57, "index": 21, "dual": 28}
    assert launch.cache_strides() == launch.strides
    assert launch._cache_refusals(context) == []

    inputs = launch.begin_step(context, positions)
    single, own = context.attn_metadata["layers.53"], context.attn_metadata["layers.54"]
    assert not torch.equal(single.block_table, own.block_table)
    mapping = context.slot_mapping["layers.54"]
    assert inputs.window_slots.data_ptr() == mapping.data_ptr()
    assert not torch.equal(inputs.window_slots, inputs.slots)
    for row, (p, request) in enumerate(zip(positions, requests, strict=True)):
        count = int(inputs.window[row, -1])
        assert count == min(int(p) + 1, 128)
        keys = p - torch.arange(count)
        want = own.block_table[request, keys // 64] * 64 + keys % 64
        assert inputs.window[row, :count].tolist() == want.tolist()
        # the row itself comes first: the slot its new KV row goes to
        assert inputs.window[row, 0] == inputs.window_slots[row]
        assert (inputs.window[row, count:-1] == -1).all()

    calls = []
    monkeypatch.setattr(tensor_shim, "_run_compiled", lambda *args: calls.append(args))
    monkeypatch.setattr(attention.torch.cuda, "current_stream", lambda: None)
    weights = SimpleNamespace(index_table=None)
    for name in ("g_in", "g_q", "g_kv", "uk"):
        setattr(weights, name, torch.zeros(1))
    for name in ("qkv_a", "q_b", "kv_b", "o"):
        setattr(weights, name, attention.MX(torch.zeros(1), torch.zeros(1)))
    launch.weights = dict.fromkeys(range(106), weights)
    launch.kernels = {b: b for b in launch.builds}
    launch._scratch = {b: (1, 2, torch.zeros(1)) for b in launch.builds}
    x = torch.zeros(8, 32, dtype=torch.bfloat16)
    launch(57, inputs, x)
    launch(29, inputs, x)
    dual, source = calls
    assert (dual[0].kind, dual[0].rows, source[0].kind) == ("dual", 8, "shared")
    # rows' own slots, the bank they go to, the prefix bank, its keys, the window
    slots, indptr, own_kv, prefix_kv, keys = dual[5:10]
    assert slots == inputs.window_slots.data_ptr() != source[5]
    assert indptr == source[6] == inputs.indptr.data_ptr()
    assert own_kv == launch.attn[57].kv_cache.data_ptr()
    assert prefix_kv == launch.attn[29].kv_cache.data_ptr() == source[7] == source[8]
    assert keys == source[9]
    assert inputs.window.data_ptr() in dual
    # the second half of a wider step starts at its own rows of the window
    launch._launch(launch.builds[2], 57, inputs, 4, x, x, 0)
    assert calls[-1][0].kind == "dual"
    assert inputs.window.data_ptr() + 4 * 129 * 4 in calls[-1]


def test_dual_cache_refusals(monkeypatch):
    context, _, _ = server_context(monkeypatch)
    launch = bare_launch(dual_config())
    # a later slot on the single-bank slots' mapping
    context.slot_mapping["layers.60"] = context.slot_mapping["layers.0"]
    assert launch._cache_refusals(context) == ["layers.60: its own slot mapping"]
    context.slot_mapping["layers.60"] = context.slot_mapping["layers.54"]
    launch.strides = (*launch.strides[:2], launch.strides[2] + 576)
    assert "slot 54: KV" in launch._cache_refusals(context)[0]


def test_dual_slots_must_share_the_source():
    from vllm.models.glm_loop.amd.specialized_decode import attention

    names = (
        "fused_qkv_a_proj",
        "q_a_layernorm",
        "q_b_proj",
        "kv_a_layernorm",
        "kv_b_proj",
        "o_proj",
        "topk_indices_buffer",
    )
    shared = {name: object() for name in names}
    norm = object()
    offsets = torch.arange(0, -128, -1)
    first = SimpleNamespace(
        self_attn=SimpleNamespace(
            layer_name="a", indexer=None, skip_topk=True, **shared
        ),
        input_layernorm=norm,
    )

    def later(source="a", window=offsets, **own):
        attn = SimpleNamespace(
            layer_name="b",
            loop_source_layer_name=source,
            loop_window_offsets=window,
            **{**shared, **own},
        )
        return SimpleNamespace(self_attn=attn, input_layernorm=norm)

    def refusals(layer):
        return attention._source_refusals(5, layer, {1: first, 5: layer})

    assert refusals(later()) == []
    assert "no earlier source" in refusals(later(source="c"))[0]
    assert "['o_proj']" in refusals(later(o_proj=object()))[0]
    assert "window offsets" in refusals(later(window=offsets[:64]))[0]


def test_window_keys_of_short_and_padding_rows():
    from vllm.models.glm_loop.amd.specialized_decode.attention import window_keys

    table = torch.tensor([[5, 7, 2], [9, 1, 4]], dtype=torch.int32)
    positions = torch.tensor([0, 64, 0, 130])
    live = torch.tensor([True, True, False, True])
    requests = torch.tensor([0, 0, 1, 1], dtype=torch.int32)
    keys = window_keys(positions, live, table, requests)
    assert keys.shape == (4, 129) and keys.dtype == torch.int32
    assert keys[:, -1].tolist() == [1, 65, 0, 128]
    assert keys[0, :2].tolist() == [5 * 64, -1]
    assert keys[1, :65].tolist() == [7 * 64, *range(5 * 64 + 63, 5 * 64 - 1, -1)]
    assert (keys[2, :-1] == -1).all()
    # positions 130 down to 3
    assert keys[3, 0] == 4 * 64 + 2 and keys[3, 127] == 9 * 64 + 3


def test_split_rows():
    from vllm.models.glm_loop.amd.specialized_decode.attention import split_rows

    assert split_rows(12, (4, 8)) == ((0, 8), (8, 4))
    assert split_rows(8, (4, 8)) == ((0, 8),)
    assert split_rows(12, (4, 8, 12)) == ((0, 12),)
    assert split_rows(16, (4, 8, 12)) == ((0, 8), (8, 8))
    with pytest.raises(ValueError):
        split_rows(6, (4, 8))


def test_launch_tags_are_unique_in_a_step():
    """Launches of one build share mailboxes, so two of them must never carry one tag:
    a 16-row step launches the 8-row build twice a slot."""
    from vllm.models.glm_loop.amd.specialized_decode import attention

    config = specialized_decode_config(vllm_config())
    launch = object.__new__(attention.AttentionLaunch)
    launch.parts = {
        w: attention.split_rows(w, config.launch_rows) for w in config.widths
    }
    launch.kinds = dict.fromkeys(range(5), attention.SHARED)
    launch.attn = dict.fromkeys(range(5))
    launch.ordinal, launch.counts = {i: i for i in range(5)}, {attention.SHARED: 5}
    for rows in config.widths:
        seen = []
        launch._launch = lambda b, slot, inputs, first, x, out, n, seen=seen: (
            seen.append((b, n))
        )
        for slot in range(5):
            stream = torch.zeros(rows, 8, dtype=torch.bfloat16)
            launch(slot, SimpleNamespace(rows=rows), stream)
        assert len(set(seen)) == len(seen) == 5 * len(launch.parts[rows])
        assert all(0 <= n < b.count for b, n in seen)
        assert [n for _, n in seen] == list(range(len(seen)))
        assert {b.count for b, _ in seen} == {10 if rows in (8, 16) else 5}


class FakeMoE(nn.Linear):
    pass


class FakeAttention(nn.Linear):
    layer_name = "layers.0"

    def forward(self, positions, hidden_states):
        return super().forward(hidden_states)


class FakeLaterCycleAttention(FakeAttention):
    pass


class FakeLayer(nn.Module):
    """DeepseekV32DecoderLayer's sequence on one rank, with linear sublayers."""

    zero_mlp_output = False

    def __init__(self, mlp_cls, attn_cls=FakeAttention):
        super().__init__()
        self.input_layernorm = nn.LayerNorm(HIDDEN)
        self.post_attention_layernorm = nn.LayerNorm(HIDDEN)
        self.self_attn = attn_cls(HIDDEN, HIDDEN)
        self.mlp = mlp_cls(HIDDEN, HIDDEN)

    def forward(self, positions, hidden_states, residual):
        residual = hidden_states if residual is None else hidden_states + residual
        hidden_states = self.self_attn(positions, self.input_layernorm(residual))
        residual = hidden_states + residual
        return self.mlp(self.post_attention_layernorm(residual)), residual


class FakeLaunch:
    def __init__(self, layers, config):
        self.layers = layers
        self.fault_words = torch.zeros(3, dtype=torch.int32)
        self.binds, self.steps, self.slots, self.closed = 0, 0, [], False

    def bind(self, context):
        self.binds += 1

    def begin_step(self, *args):
        self.steps += 1
        return "inputs"

    def close(self):
        self.closed = True


class FakeAttentionLaunch(FakeLaunch):
    def __call__(self, slot, inputs, stream):
        assert inputs == "inputs"
        self.slots.append(slot)
        layer = self.layers[slot]
        return layer.self_attn(None, layer.input_layernorm(stream))


class FakeFfn(FakeLaunch):
    def __call__(self, slot, attn_partial, residual, out):
        assert out.data_ptr() not in (attn_partial.data_ptr(), residual.data_ptr())
        self.slots.append(slot)
        h = residual + attn_partial
        layer = self.layers[slot]
        out.copy_(h + layer.mlp(layer.post_attention_layernorm(h)))


@pytest.fixture
def one_rank(monkeypatch):
    def add_norm(hidden_states, residual, norm):
        residual = hidden_states + residual
        return norm(residual), residual

    monkeypatch.setattr(decode_mod, "DeepseekV2MoE", FakeMoE)
    monkeypatch.setattr(
        decode_mod, "GlmLoopROCmLaterCycleAttention", FakeLaterCycleAttention
    )
    monkeypatch.setattr(decode_mod, "fused_allreduce_rms_norm", add_norm)
    monkeypatch.setattr(tp_mod, "get_tp_group", lambda: SimpleNamespace(world_size=1))
    monkeypatch.setattr(decode_mod, "is_forward_context_available", lambda: True)
    monkeypatch.setattr(decode_mod, "get_forward_context", step_context)


@pytest.mark.parametrize("dual", [False, True])
@pytest.mark.parametrize("build_ffn", [None, FakeFfn])
@torch.no_grad()
def test_slots_match_stock_layers(one_rank, build_ffn, dual):
    torch.manual_seed(0)
    layers = [
        FakeLayer(nn.Linear),
        FakeLayer(FakeMoE),
        FakeLayer(FakeMoE, FakeLaterCycleAttention),
        FakeLayer(FakeMoE),
    ]
    config = dual_config() if dual else specialized_decode_config(vllm_config())
    decode = decode_mod.SpecializedDecode(
        layers, config, FakeAttentionLaunch, build_ffn
    )
    assert len(decode.layer_groups) == 1 + dual
    x = torch.randn(4, HIDDEN)
    stock, residual = x, None
    for layer in layers:
        stock, residual = layer(None, stock, residual)
    stock = stock + residual

    positions = torch.arange(4)
    step = decode.plan(positions, 4)
    h, residual = x, None
    streams = []
    for slot in range(len(layers)):
        h, residual = step.layer(slot, positions, h, residual)
        stream = h if residual is None else h + residual
        streams.append((h, h.clone()))
    torch.testing.assert_close(stream, stock)
    # a later launch leaves every earlier output alone (the loop keeps cycle inputs)
    assert all(torch.equal(now, then) for now, then in streams)
    assert decode.attention.slots == ([0, 1, 2, 3] if dual else [0, 1, 3])
    assert decode.attention.steps == 1
    if build_ffn is not None:
        assert decode.ffn.slots == [1, 2, 3] and decode.ffn.steps == 1

    # an unserved width still binds the caches, and runs vLLM's layers
    assert decode.plan(torch.arange(5), 5) is None
    assert decode.attention.binds == 2 and decode.attention.steps == 1
    decode.close()
    assert decode.attention.closed and decode.plan(positions, 4) is None


def test_build_failure_refuses(one_rank):
    def fail(layers, config):
        raise RuntimeError("no kernel")

    config = specialized_decode_config(vllm_config())
    with pytest.raises(ValueError, match="RuntimeError: no kernel"):
        decode_mod.SpecializedDecode(
            [FakeLayer(FakeMoE)], config, FakeAttentionLaunch, fail
        )


def test_ffn_is_not_built_after_a_failed_attention_build(one_rank):
    """The FFN build is collective: no rank may reach it alone."""

    def fail(layers, config):
        raise RuntimeError("no memory")

    built = []
    config = specialized_decode_config(vllm_config())
    with pytest.raises(ValueError, match="no memory"):
        decode_mod.SpecializedDecode(
            [FakeLayer(FakeMoE)], config, fail, lambda *args: built.append(args)
        )
    assert not built


def moe_layer(seed=0):
    from vllm.model_executor.layers.fused_moe.experts.aiter_mxfp8_moe import (
        AiterMxfp8Experts,
    )

    gen = torch.Generator().manual_seed(seed)

    def code(*shape):
        return torch.randint(0, 120, shape, generator=gen, dtype=torch.uint8)

    def linear(n, k):
        return SimpleNamespace(
            weight=SimpleNamespace(data=code(n, k).view(torch.float8_e4m3fn)),
            weight_scale=SimpleNamespace(data=code(n, k // 32)),
        )

    def tensor(t):
        return SimpleNamespace(data=t)

    experts = SimpleNamespace(
        num_expert_group=1,
        topk_group=1,
        scoring_func="sigmoid",
        global_num_experts=256,
        top_k=8,
        quant_method=SimpleNamespace(experts_cls=AiterMxfp8Experts),
        **{
            name: tensor(code(4))
            for name in (
                "w13_weight",
                "w13_weight_scale",
                "w2_weight",
                "w2_weight_scale",
            )
        },
    )
    return SimpleNamespace(
        mlp=SimpleNamespace(
            experts=SimpleNamespace(routed_experts=experts),
            shared_experts=SimpleNamespace(
                gate_up_proj=linear(512, 6144), down_proj=linear(6144, 256)
            ),
            gate=SimpleNamespace(
                weight=tensor(torch.randn(256, 6144, generator=gen).bfloat16()),
                e_score_correction_bias=tensor(torch.randn(256, generator=gen)),
            ),
            routed_scaling_factor=2.5,
        ),
        post_attention_layernorm=SimpleNamespace(
            weight=tensor(torch.ones(6144, dtype=torch.bfloat16)),
            variance_epsilon=1e-5,
        ),
        zero_mlp_output=False,
    )


class FakePackage:
    """`amd_kernels.moe.ffn_mxfp8_h6144_i256_e256_top8`'s host API."""

    def __init__(self, fail=False):
        self.calls, self.fail = [], fail
        package = self

        class State:
            def __init__(self, device, rank, *, tp, group):
                self.health = torch.zeros(8, dtype=torch.int32)
                self.steps = 0

            def step_begin(self):
                self.steps += 1

            def failed(self):
                return package.fail

            def failures(self):
                return ["router waits"]

        self.FfnState = State

    def FfnWeights(self, **kwargs):  # noqa: N802
        return SimpleNamespace(**kwargs)

    def shuffle_shared(self, *tensors):
        return tensors

    def unsupported_reason(self, device, **kwargs):
        return None

    def ffn(self, state, weights, attn_partial, residual, *, slot, out, **kwargs):
        self.calls.append((slot, len(out), weights))
        out.copy_(attn_partial + residual)


@pytest.fixture
def ffn_module(monkeypatch, one_rank):
    from vllm.models.glm_loop.amd.specialized_decode import ffn

    monkeypatch.setattr(ffn.torch.accelerator, "synchronize", lambda: None)
    monkeypatch.setattr(ffn, "_RETIRED", [])
    return ffn


def ffn_config():
    return specialized_decode_config(
        vllm_config(additional_config={"decode_ffn_launch": True})
    )


def test_ffn_launch_weights_and_slots(monkeypatch, ffn_module):
    package = FakePackage()
    monkeypatch.setattr(ffn_module, "_package", lambda: package)
    a, b = moe_layer(0), moe_layer(1)
    launch = ffn_module.FfnLaunch({3: a, 26: b, 54: b}, ffn_config())
    # every width compiled, then run once
    assert [rows for _, rows, _ in package.calls] == [4, 8, 12, 16] * 2
    assert launch.weights[26] is launch.weights[54] is not launch.weights[3]
    w, shared = launch.weights[3], a.mlp.shared_experts
    stock = (shared.gate_up_proj, shared.down_proj)
    want = [t.data.view(torch.uint8) for x in stock for t in (x.weight, x.weight_scale)]
    assert all(torch.equal(x, y) for x, y in zip(w.shared, want, strict=True))
    assert w.w13 is a.mlp.experts.routed_experts.w13_weight.data
    assert w.w_gate.data_ptr() == a.mlp.gate.weight.data.data_ptr()

    x = torch.ones(8, 6144, dtype=torch.bfloat16)
    out = torch.empty_like(x)
    launch(54, x, x, out)
    assert package.calls[-1] == (54, 8, launch.weights[26]) and (out == 2).all()
    assert not launch.fault_words.any()
    launch.state.health[0] = 1
    assert launch.fault_words.any()
    launch.close()
    assert [launch.state] == ffn_module._RETIRED


def test_ffn_launch_refusals(monkeypatch, ffn_module):
    grouped, fused = moe_layer(), moe_layer()
    grouped.mlp.experts.routed_experts.topk_group = 4
    fused.mlp.shared_experts = None
    for layer, why in ((grouped, "topk_group"), (fused, "separate shared expert")):
        with pytest.raises(ValueError, match=why):
            ffn_module.FfnLaunch({3: layer}, ffn_config())
    monkeypatch.setitem(__import__("sys").modules, "amd_kernels.moe", None)
    with pytest.raises(ValueError, match="needs an amd_kernels"):
        ffn_module.FfnLaunch({3: moe_layer()}, ffn_config())
    monkeypatch.setattr(ffn_module, "_package", lambda: FakePackage(fail=True))
    with pytest.raises(ValueError, match="router waits"):
        ffn_module.FfnLaunch({3: moe_layer()}, ffn_config())
    assert len(ffn_module._RETIRED) == 1


@torch.no_grad()
def test_fault_word_stops_the_step(one_rank):
    decode = decode_mod.SpecializedDecode(
        [FakeLayer(FakeMoE)],
        specialized_decode_config(vllm_config()),
        FakeAttentionLaunch,
    )
    decode.after_step()
    decode.attention.fault_words[1] = 1
    with pytest.raises(RuntimeError, match="timed out"):
        decode.after_step()
