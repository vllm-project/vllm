# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Check ReplaySSM layout selection and block allocation."""

from dataclasses import replace
from types import SimpleNamespace as NS

import pytest
import torch

from vllm.model_executor.layers.mamba.mamba_utils import (
    MambaStateDtypeCalculator,
    MambaStateShapeCalculator,
)
from vllm.sampling_params import SamplingParams
from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.kv_cache_planning import (
    _pool_bytes_per_block,
    get_kv_cache_config_from_groups,
    get_kv_cache_groups,
)
from vllm.v1.core.replayssm_layout import (
    LoadHistory,
    Plan,
    candidates,
    choose_layout,
    profile_path,
    select_plan,
    workload,
)
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager, MambaManager
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheLayout,
    MambaSpec,
    create_kv_cache_views,
)
from vllm.v1.request import Request


def fixture(ring, bs=384, enabled=True):
    config = NS(
        cache_config=NS(
            replayssm_groups=3 if enabled else 0,
            get_resolved_kv_cache_layout=lambda: KVCacheLayout.BLNHC,
            use_replayssm=True,
            prefix_cache_retention_interval=0,
        ),
        additional_config={"auto_replayssm": enabled},
        scheduler_config=NS(disable_hybrid_kv_cache_manager=False),
        attention_config=NS(hisparse_config=None),
    )
    spec = MambaSpec(
        shapes=MambaStateShapeCalculator.gated_delta_net_state_shape(
            1, 16, 48, 128, 128, 4, 1, ring
        ),
        dtypes=MambaStateDtypeCalculator.gated_delta_net_state_dtype(
            torch.bfloat16, "auto", "bfloat16", True
        ),
        block_size=bs,
        mamba_type=MambaAttentionBackendEnum.GDN_ATTN,
    )
    spec = replace(spec, page_size_padded=(spec.page_size_bytes + 15) // 16 * 16)
    state = MambaManager.layer_config(
        spec, enable_prefix_caching=True, num_speculative_blocks=0
    )
    attn = FullAttentionManager.layer_config(
        AttentionSpec(
            block_size=bs, num_kv_heads=4, head_size=256, dtype=torch.bfloat16
        )
    )
    layers = {f"m{i}": state for i in range(48)}
    layers.update({f"a{i}": attn for i in range(17)})
    return config, layers


@pytest.mark.parametrize("ring", [4, 8])
@pytest.mark.parametrize("reverse", [True, False])
def test_plan_and_storage(ring, reverse):
    config, layers = fixture(ring)
    if reverse:
        layers = dict(reversed(layers.items()))
    groups = get_kv_cache_groups(config, layers)
    assert sorted(len(g.layer_names) for g in groups) == [16, 16, 16, 17]
    assert sorted(k for g in groups for k in g.layer_names) == sorted(layers)
    stride = _pool_bytes_per_block(config, groups)
    assert stride == 16 * layers["m0"].spec.page_size_bytes
    # Write a distinct pattern to each live view to catch overlap.
    cache = get_kv_cache_config_from_groups(config, groups, 5)
    raw = torch.zeros(5 * stride, dtype=torch.int8)
    live = []
    for block, tensor in enumerate(cache.kv_cache_tensors, 1):
        spec = layers[tensor.layers[0]].spec
        views = create_kv_cache_views(raw, spec, 5, KVCacheLayout.BLNHC, tensor)
        for i, view in enumerate(views):
            view[block].fill_(i + block)
            live.append((view[block], i + block))
            if isinstance(spec, MambaSpec):
                states = spec.split_states(view)
                assert len(states) == 6
                assert states[1].data_ptr() % 16 == 0
                assert tuple(s.dtype for s in states) == spec.dtypes
                assert all(s.stride(0) * s.element_size() == stride for s in states)
    assert len(live) == 65
    assert all(v.eq(value).all() for v, value in live)
    assert not raw[:stride].any()


@pytest.mark.parametrize("ring", [4, 8])
@pytest.mark.parametrize("delta", [-1, 0, 1])
def test_capacity_and_release(ring, delta):
    config, layers = fixture(ring)
    groups = get_kv_cache_groups(config, layers)
    stride = _pool_bytes_per_block(config, groups)
    budget = 33 * stride + delta
    assert budget <= 928 * 1024**2
    blocks = budget // stride
    cfg = get_kv_cache_config_from_groups(config, groups, blocks)
    kv = KVCacheManager(cfg, 4608, 384, 384, enable_caching=True)
    free = kv.block_pool.get_num_free_blocks
    live = []
    for i in range(9):
        params = SamplingParams(max_tokens=48, ignore_eos=True)
        params.update_from_generation_config({}, 2)
        request = Request(
            request_id=str(i),
            prompt_token_ids=[i + 1] * 256,
            sampling_params=params,
            pooling_params=None,
        )
        before = free()
        if kv.allocate_slots(request, 256, delay_cache_blocks=True) is None:
            assert before == free()
            break
        live.append(request)
    assert len(live) == (7 if delta < 0 else 8)
    kv.free(live.pop(0))
    assert kv.allocate_slots(request, 256, delay_cache_blocks=True) is not None
    for r in [*live, request]:
        kv.free(r)
    assert free() == blocks - 1


def test_opt_in():
    config, layers = fixture(8, enabled=False)
    assert len(get_kv_cache_groups(config, layers)) == 5


def geometry(n=48, ring=8):
    config, layers = fixture(ring, bs=448)
    cache = config.cache_config
    cache.replayssm_groups = 0
    cache.block_size = cache.mamba_block_size = 448
    cache.mamba_page_size_padded = 448 * 4096
    cache.DEFAULT_BLOCK_SIZE = 64
    cache.kv_cache_layout = None
    cache.user_specified_block_size = False
    cache.kv_cache_memory_bytes = 928 << 20
    cache.enable_extensible_kv_cache = False
    cache.enable_prefix_caching = True
    cache.num_gpu_blocks_override = cache.kv_offloading_size = (
        cache.prefix_match_unit
    ) = None
    config.model_config = NS(
        model="demo",
        revision=None,
        max_model_len=4608,
        supports_kv_cache_grouping=False,
    )
    config.additional_config = {
        "auto_replayssm": True,
        "replayssm_load": [[256, 48, 8]],
    }
    config.max_in_flight_tokens = 4096
    config.parallel_config = NS(world_size=1, data_parallel_size=1, max_dcp_size=1)
    config.speculative_config = NS(method="mtp", num_speculative_tokens=1)
    config.scheduler_config.max_num_seqs = 25
    config.kv_transfer_config = None
    state = layers["m0"]
    state = replace(state, spec=replace(state.spec, page_size_padded=448 * 4096))
    layers = {f"m{i}": state for i in range(n)} | {
        k: v for k, v in layers.items() if k.startswith("a")
    }
    return config, layers


class Executor:
    def __init__(self, config, layers, sizes=range(64, 449, 64), stale=False):
        self.cfg = config
        self.layers = layers
        self.sizes = sizes
        self.stale = stale
        self.applied = []

    def collective_rpc(self, method, args):
        if method.__name__ == "legal_sizes":
            return [self.sizes]
        self.applied.append(args)
        return [None]

    def get_kv_cache_layer_configs(self):
        if self.stale:
            return [self.layers]
        cache = self.cfg.cache_config
        return [
            {
                k: replace(
                    lc,
                    spec=replace(
                        lc.spec,
                        block_size=cache.block_size,
                        page_size_padded=cache.mamba_page_size_padded
                        if k.startswith("m")
                        else None,
                    ),
                )
                for k, lc in self.layers.items()
            }
        ]


@pytest.mark.parametrize(
    "mib,prompt,out,demand,expected",
    [
        (928, 256, 48, 8, (384, 3)),
        (896, 256, 48, 8, (320, 4)),
        (816, 256, 48, 8, (448, 0)),
        (816, 256, 48, 7, (384, 3)),
        (1024, 256, 48, 8, (448, 0)),
        (928, 256, 48, 4, (448, 0)),
        (928, 256, 176, 8, (448, 0)),
        (928, 256, 128, 8, (384, 3)),
        (928, 256, 129, 8, (448, 0)),
    ],
)
def test_choices(mib, prompt, out, demand, expected):
    cfg, layers = geometry()
    cfg.cache_config.kv_cache_memory_bytes = mib << 20
    cfg.additional_config["replayssm_load"] = [[prompt, out, demand]]
    ex = Executor(cfg, layers)
    (updated,) = choose_layout(cfg, ex, [layers], [["LBNHC", "BLNHC"]])
    assert (cfg.cache_config.block_size, cfg.cache_config.replayssm_groups) == expected
    assert all(lc.spec.block_size == expected[0] for lc in updated.values())


@pytest.mark.parametrize(
    "reason",
    [
        "user_specified_block_size",
        "kv_cache_memory_bytes",
        "num_gpu_blocks_override",
        "use_replayssm",
        "enable_prefix_caching",
        "enable_extensible_kv_cache",
        "missing_backend",
        "multi_rank",
        "transfer",
        "unsupported_k",
        "mixed_layers",
        "stale",
        "unsupported_size",
    ],
)
def test_fallback(reason):
    cfg, layers = geometry()
    c = cfg.cache_config
    supported = [["LBNHC", "BLNHC"]]
    ex = Executor(cfg, layers)
    if reason == "missing_backend":
        supported = [["LBNHC"]]
    elif reason == "multi_rank":
        cfg.parallel_config.world_size = 2
    elif reason == "transfer":
        cfg.kv_transfer_config = object()
    elif reason == "unsupported_k":
        cfg.speculative_config.num_speculative_tokens = 2
    elif reason == "mixed_layers":
        a = layers["a1"]
        layers["a1"] = replace(a, spec=replace(a.spec, num_kv_heads=8))
    elif reason == "stale":
        ex.stale = True
    elif reason == "unsupported_size":
        ex.sizes = [448]
    else:
        setattr(c, reason, not getattr(c, reason))
    (result,) = choose_layout(cfg, ex, [layers], supported)
    assert result is layers and c.block_size == 448 and c.replayssm_groups == 0
    assert c.kv_cache_layout is None and c.mamba_page_size_padded == 448 * 4096
    assert len(ex.applied) == (2 if reason == "stale" else 0)


def test_layer_counts_and_valid_sizes():
    cfg, layers = geometry(36)
    ex = Executor(cfg, layers)
    choose_layout(cfg, ex, [layers], [["LBNHC", "BLNHC"]])
    assert cfg.cache_config.replayssm_groups == 2
    cfg, layers = geometry()
    ex = Executor(cfg, layers, [64, 128, 256, 320, 448])
    choose_layout(cfg, ex, [layers], [["LBNHC", "BLNHC"]])
    assert cfg.cache_config.block_size == 320


def test_exhaustive_oracle():
    for ring in [4, 8]:
        for n, m in [(17, 48), (16, 32), (24, 57), (12, 39)]:
            _, layers = geometry(m, ring)
            a, s = layers["a0"].spec, layers["m0"].spec
            plans = list(candidates(range(64, 449, 64), a, s, n, m))
            native = Plan(448, (m + n - 1) // n, n * 448 * 4096)
            for mib in range(640, 1281, 32):
                budget = mib << 20
                for rows in [
                    [[256, 48, 8]],
                    [[20, 100, 12], [420, 60, 4], [500, 256, 7]],
                ]:
                    best = select_plan(native, plans, rows, budget, 25, 4608, 1)

                    def score(p, rows=rows, budget=budget):
                        return p.score(rows, budget, 25, 1)

                    valid = [
                        p
                        for p in plans
                        if budget // p.stride
                        >= max(25, 1 + (4608 + p.size - 1) // p.size + 3 * p.groups)
                    ]
                    assert score(best) == max(map(score, [native] + valid))
                    if score(best) == score(native):
                        assert best is native


def test_persistence(tmp_path):
    cfg, _ = geometry()
    cfg.additional_config = {
        "auto_replayssm": True,
        "replayssm_profile_dir": str(tmp_path),
    }
    path = profile_path(cfg)
    hist = LoadHistory(path)
    assert workload(cfg) == []
    hist.samples.extend([(256, 48, 8)] * 300)
    hist.save()
    assert workload(cfg) == [[256, 48, 8]] * 256
    cfg.model_config.revision = "other"
    assert workload(cfg) == []
    cfg.model_config.revision = None
    for junk in (
        "null",
        "[1]",
        "[[1,2,true]]",
        "[[4200,500,8]]",
        "[[2,3,0]]",
        "[",
        " " * 33000,
    ):
        path.write_text(junk)
        assert workload(cfg) == []
