# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Choose a KV cache layout for GDN ReplaySSM before allocating blocks."""

import json
import math
import os
from collections import deque
from contextlib import suppress
from dataclasses import dataclass, replace
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile

from vllm import envs
from vllm.logger import init_logger
from vllm.utils.math_utils import cdiv, round_up
from vllm.v1.core.kv_cache_planning import (
    _bucket_layers,
    _get_kv_cache_bytes_per_block,
    _get_kv_cache_groups_uniform_page_size,
    get_kv_cache_groups,
)
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager, MambaManager
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheLayout, MambaSpec

logger = init_logger(__name__)
MAX_SAMPLES = 256


def profile_path(config):
    extra = config.additional_config
    if not isinstance(extra, dict) or extra.get("auto_replayssm") is not True:
        return None
    if "replayssm_load" in extra:
        return None
    directory = extra.get("replayssm_profile_dir", envs.VLLM_CACHE_ROOT)
    if not isinstance(directory, str) or not directory:
        return None
    model = config.model_config
    key = (str(model.model), model.revision, model.max_model_len)
    digest = sha256(repr(key).encode()).hexdigest()[:24]
    return Path(directory) / f"replayssm-v1-{digest}.json"


class LoadHistory:
    """Record request lengths and peak queue depth between idle periods."""

    def __init__(self, path):
        self.path = path
        self.samples = deque(maxlen=MAX_SAMPLES)
        self.peak = 0

    def save(self):
        if not self.samples:
            return
        temp = None
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile(mode="w", dir=self.path.parent, delete=False) as f:
                temp = Path(f.name)
                json.dump(list(self.samples), f)
            os.replace(temp, self.path)
        except OSError:
            logger.warning("Cannot save ReplaySSM history", exc_info=True)
        finally:
            if temp is not None:
                with suppress(OSError):
                    temp.unlink(missing_ok=True)


def workload(config):
    rows = config.additional_config.get("replayssm_load")
    path = profile_path(config)
    if rows is None and path is not None:
        try:
            with path.open("rb") as f:
                data = f.read(32769)
                if len(data) > 32768:
                    return []
                rows = json.loads(data)
        except (OSError, ValueError, RecursionError):
            return []
    if not isinstance(rows, list) or not 0 < len(rows) <= MAX_SAMPLES:
        return []
    for row in rows:
        if (
            not isinstance(row, (tuple, list))
            or len(row) != 3
            or not all(type(v) is int and v > 0 for v in row)
            or row[0] + row[1] > config.model_config.max_model_len
        ):
            return []
    return rows


@dataclass(frozen=True)
class Plan:
    size: int
    groups: int
    stride: int

    def score(self, rows, budget, limit, checkpoints):
        # Block zero is reserved. A request that crosses a page can hold
        # both the previous and current state, plus prefill checkpoints.
        available = max(0, budget // self.stride - 1)
        waves = 0
        for prompt, generated, demand in rows:
            pages = cdiv(prompt + generated, self.size)
            states = 1 + int(pages > 1) + min((prompt - 1) // self.size, checkpoints)
            capacity = min(limit, available // (pages + self.groups * states))
            # Seven slots still take two rounds to serve eight requests.
            waves += cdiv(demand, capacity) if capacity else demand + 1
        return -waves


def select_plan(native, candidates, rows, budget, limit, window, checkpoints):
    """Keep the default on ties. Otherwise prefer larger blocks."""

    def score(plan):
        return plan.score(rows, budget, limit, checkpoints)

    best = native
    best_score = score(native)
    for plan in candidates:
        blocks = budget // plan.stride
        required = cdiv(window, plan.size) + plan.groups * (2 + checkpoints)
        if blocks < limit or blocks - 1 < required:
            continue
        value = score(plan)
        if value > best_score or (
            value == best_score
            and best is not native
            and (plan.size, -plan.groups, -plan.stride)
            > (best.size, -best.groups, -best.stride)
        ):
            best = plan
            best_score = value
    return best


def legal_sizes(worker, native, alignment):
    from vllm.config import set_current_vllm_config
    from vllm.platforms import current_platform

    config = worker.vllm_config
    with set_current_vllm_config(config):
        backends = current_platform._find_non_ssm_backends(config)
        if not backends:
            return []
        return [
            b
            for b in range(alignment, native + 1, alignment)
            if all(backend.supports_block_size(b) for backend in backends)
        ]


def apply_plan(cache, size, page, groups):
    cache.block_size = cache.mamba_block_size = size
    cache.mamba_page_size_padded = page
    cache.replayssm_groups = groups


def configure_worker(worker, size, page, groups):
    apply_plan(worker.vllm_config.cache_config, size, page, groups)


def candidates(sizes, attn, state, num_attn, num_state):
    page = round_up(state.unpadded_page_size_bytes, 16)
    for size in sizes:
        a = replace(attn, block_size=size)
        s = replace(state, block_size=size, page_size_padded=page)
        align = math.lcm(a.get_block_stride_alignment(), s.get_block_stride_alignment())
        if a.page_size_bytes % 16:
            continue
        for groups in range(1, num_state + 1):
            widest = max(num_attn * a.page_size_bytes, cdiv(num_state, groups) * page)
            yield Plan(size, groups, round_up(widest, align))


def choose_layout(config, executor, layers, supported):
    cache = config.cache_config
    spec = config.speculative_config
    budget = cache.kv_cache_memory_bytes
    if (
        not budget
        or cache.user_specified_block_size
        or cache.num_gpu_blocks_override is not None
        or envs.VLLM_KV_CACHE_LAYOUT is not None
        or cache.kv_cache_layout is not None
        or not cache.use_replayssm
        or not cache.enable_prefix_caching
        or cache.enable_extensible_kv_cache
        or config.kv_transfer_config is not None
        or config.scheduler_config.disable_hybrid_kv_cache_manager
        or config.model_config.supports_kv_cache_grouping
        or config.attention_config.hisparse_config is not None
        or config.parallel_config.world_size != 1
        or len(layers) != 1
        or config.parallel_config.data_parallel_size != 1
        or cache.kv_offloading_size is not None
        or cache.prefix_match_unit is not None
        or spec is None
        or spec.num_speculative_tokens != 1
        or spec.method != "mtp"
        or len(supported) != 1
        or "BLNHC" not in supported[0]
    ):
        logger.info("ReplaySSM auto: native (configuration or backend)")
        return layers

    rows = workload(config)
    if not rows:
        logger.info("ReplaySSM auto: native (no valid history)")
        return layers

    buckets = _bucket_layers(layers[0])
    if len(buckets) != 2:
        return layers
    by_type = {next(iter(b.values())).manager_cls: b for b in buckets}
    if set(by_type) != {FullAttentionManager, MambaManager}:
        return layers
    aa, ss = by_type[FullAttentionManager], by_type[MambaManager]
    attn = next(iter(aa.values())).spec
    state_lc = next(iter(ss.values()))
    state = state_lc.spec
    params = state_lc.manager_config.params
    if (
        type(attn) is not AttentionSpec
        or attn.page_size_padded is not None
        or not isinstance(state, MambaSpec)
        or state.mamba_type.name != "GDN_ATTN"
        or len(state.shapes) != 6
        or params.num_speculative_blocks
        or not params.enable_prefix_caching
        or attn.block_size != state.block_size
        or attn.page_size_bytes != state.page_size_bytes
        or any(lc.spec != attn for lc in aa.values())
        or any(lc.spec != state for lc in ss.values())
    ):
        logger.info("ReplaySSM auto: native (incompatible layer geometry)")
        return layers

    groups = _get_kv_cache_groups_uniform_page_size(layers[0])
    if sum(g.manager_cls is FullAttentionManager for g in groups) != 1:
        return layers
    native = Plan(
        attn.block_size,
        len(groups) - 1,
        _get_kv_cache_bytes_per_block(groups, KVCacheLayout.LBNHC),
    )
    alignment = math.lcm(
        cache.DEFAULT_BLOCK_SIZE, params.prefill_checkpoint_alignment or 1
    )
    (sizes,) = executor.collective_rpc(legal_sizes, args=(native.size, alignment))
    limit = config.scheduler_config.max_num_seqs
    best = select_plan(
        native,
        candidates(sizes, attn, state, len(aa), len(ss)),
        rows,
        budget,
        limit,
        config.model_config.max_model_len,
        params.num_prefill_checkpoint_blocks,
    )
    logger.info(
        "ReplaySSM auto: layers=%d/%d budget=%d samples=%d sizes=%s "
        "native=%s selected=%s rounds=%d->%d",
        len(aa),
        len(ss),
        budget,
        len(rows),
        sizes,
        native,
        best,
        -native.score(rows, budget, limit, params.num_prefill_checkpoint_blocks),
        -best.score(rows, budget, limit, params.num_prefill_checkpoint_blocks),
    )
    if best is native:
        return layers

    original = (attn.block_size, state.page_size_padded, 0)
    args = (best.size, round_up(state.unpadded_page_size_bytes, 16), best.groups)
    executor.collective_rpc(configure_worker, args=args)
    apply_plan(cache, *args)
    updated = executor.get_kv_cache_layer_configs()
    # The backend may adjust the requested page size.
    expected = {
        name: replace(
            lc.spec,
            block_size=best.size,
            page_size_padded=args[1] if name in ss else None,
        )
        for name, lc in layers[0].items()
    }
    if {name: lc.spec for name, lc in updated[0].items()} == expected:
        actual = get_kv_cache_groups(config, updated[0])
        stride = _get_kv_cache_bytes_per_block(actual, KVCacheLayout.BLNHC)
        need = 1 + sum(g.max_allocated_blocks_per_request(config) for g in actual)
        if (
            stride == best.stride
            and len(actual) == best.groups + 1
            and need * stride <= budget
        ):
            cache.kv_cache_layout = "BLNHC"
            return updated
    logger.warning("ReplaySSM auto: restoring native layout after worker mismatch")
    executor.collective_rpc(configure_worker, args=original)
    apply_plan(cache, *original)
    return layers
