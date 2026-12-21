# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""W4A16 linear for AWQ checkpoints on Hopper with QuACK's `gemm_w4a16`.

Covers uint4 weights with zero points, group size 128 and BF16 activations
(AWQ checkpoints are FP16, so this needs `--dtype bfloat16`; at the
default FP16 dtype AWQ models stay on Machete). Tile configs
come from a per-(N, K, device) table under
`layers/quantization/utils/configs`. A shape without a table falls through
to the next kernel (Machete), so a missing table never makes a model slower.
"""

import functools
import json
import os

import torch

import vllm.envs as envs
from vllm.logger import init_logger
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    unpack_quantized_values_into_int32,
)
from vllm.model_executor.parameter import BasevLLMParameter, permute_param_layout_
from vllm.platforms import current_platform
from vllm.scalar_type import scalar_types
from vllm.utils.platform_utils import get_device_name_as_file_name
from vllm.utils.torch_utils import direct_register_custom_op

from .MPLinearKernel import MPLinearKernel, MPLinearLayerConfig

logger = init_logger(__name__)

_GROUP_SIZE = 128
# quack-kernels 0.6.5 caches the split-k workspace per exact M and never frees
# it. Split-k is only allowed up to this M, and split-k calls round M up to a
# CUDA graph size (`_split_k_rows`), so at most 19 workspaces per shape exist
# even when batches run eagerly. (A bounded, grow-only cache is proposed in
# QuACK; once released, the rounding and this limit can go.)
# The workspace is also process-global and not per stream (0.6.5 keys it on
# N, M and the tiles, not K): two split-k calls with the same key must not run
# concurrently on different streams. This kernel is only selected for shapes
# with a table, and the shipped tables are for dense Qwen3 models, which run
# every linear on one compute stream (DBO micro-batches share it). Before adding
# tables for a model that overlaps AWQ linears on two streams (MoE shared
# experts on the aux stream next to the router; Cohere2-MoE's attention/MoE
# dual stream), require a QuACK with per-stream split-k workspaces.
_SPLIT_K_MAX_M = 128
_CONFIG_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(__file__)))),
    "layers",
    "quantization",
    "utils",
    "configs",
)

# (m_max, tile_m, tile_n, split_k), ascending m_max; the last entry also
# serves every M above its m_max.
W4A16Configs = tuple[tuple[int, int, int, int], ...]


def config_file_name(n: int, k: int, device_name: str) -> str:
    return (
        f"N={n},K={k},device_name={device_name},dtype=int4_w4a16,"
        f"group_size={_GROUP_SIZE},backend=quack.json"
    )


@functools.cache
def get_quack_w4a16_configs(n: int, k: int) -> W4A16Configs | None:
    """Tuned tile configs for an (N, K) weight on this device, or None.

    The JSON maps an M upper bound to {"tile_m", "tile_n", "split_k"}.
    """
    path = os.path.join(
        _CONFIG_DIR, config_file_name(n, k, get_device_name_as_file_name())
    )
    if not os.path.exists(path):
        return None
    with open(path) as f:
        raw = json.load(f)
    configs = tuple(
        sorted((int(m), c["tile_m"], c["tile_n"], c["split_k"]) for m, c in raw.items())
    )
    for m_max, _, _, split_k in configs:
        if split_k > 1 and m_max > _SPLIT_K_MAX_M:
            raise ValueError(
                f"{path}: split_k={split_k} at M<={m_max}; split-k is only "
                f"allowed up to M={_SPLIT_K_MAX_M}"
            )
    return configs


def _split_k_rows(m: int) -> int:
    """Round M up to vLLM's default CUDA graph sizes (1, 2, 4, then multiples
    of 8; `cudagraph_capture_sizes` in vllm/config/vllm.py), so captured sizes
    run unpadded and eager ones reuse their workspace."""
    if m <= 2:
        return m
    if m <= 4:
        return 4
    return -(-m // 8) * 8


def _select(configs: W4A16Configs, m: int) -> tuple[int, int, int]:
    for m_max, tile_m, tile_n, split_k in configs:
        if m <= m_max:
            return tile_m, tile_n, split_k
    return configs[-1][1:]


@functools.cache
def _quack_w4a16_available() -> bool:
    try:
        from quack.gemm_w4 import gemm_w4a16  # noqa: F401
        from quack.operand_transform.formats import W4_FORMATS
    except ImportError:
        return False
    return "int4awq" in W4_FORMATS


def _quack_w4a16_mm(
    x: torch.Tensor, w_blob: torch.Tensor, w_sf: torch.Tensor, n: int
) -> torch.Tensor:
    from quack.gemm_w4 import gemm_w4a16

    m, k = x.shape
    if m == 0:
        return torch.empty((0, n), dtype=torch.bfloat16, device=x.device)
    configs = get_quack_w4a16_configs(n, k)
    assert configs is not None, f"no QuACK W4A16 config for N={n}, K={k}"
    tile_m, tile_n, split_k = _select(configs, m)
    m_run = _split_k_rows(m) if split_k > 1 else m
    if m_run != m:
        x = torch.nn.functional.pad(x, (0, 0, 0, m_run - m))
    out = torch.empty((m_run, n), dtype=torch.bfloat16, device=x.device)
    gemm_w4a16(
        x.contiguous(),
        w_blob,
        w_sf,
        out=out,
        wformat="int4awq",
        tile_m=tile_m,
        tile_n=tile_n,
        split_k=split_k,
    )
    return out[:m]


def _quack_w4a16_mm_fake(
    x: torch.Tensor, w_blob: torch.Tensor, w_sf: torch.Tensor, n: int
) -> torch.Tensor:
    return torch.empty((x.shape[0], n), dtype=torch.bfloat16, device=x.device)


direct_register_custom_op(
    op_name="quack_w4a16_mm",
    op_func=_quack_w4a16_mm,
    fake_impl=_quack_w4a16_mm_fake,
)


def repack_for_quack(
    w_q: torch.Tensor, w_s: torch.Tensor, w_zp: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """(K, N) uint4 values, (G, N) scales, (G, N) zero points (all unpacked,
    input dim first) -> QuACK `int4awq` (weight blob, scale/zero blob)."""
    from quack.gemm_w4 import prepare_w4_weight

    q_nk = w_q.t().to(torch.uint8)
    packed = (q_nk[:, 0::2] | (q_nk[:, 1::2] << 4)).contiguous()
    scales = w_s.t().contiguous().to(torch.bfloat16)
    zeros = w_zp.t().contiguous().to(torch.uint8)
    return prepare_w4_weight(packed, (scales, zeros), wformat="int4awq")


_COMPILED: set[tuple[int, int, int, int, int]] = set()


def _compile_configs(n: int, k: int, w_blob: torch.Tensor, w_sf: torch.Tensor):
    """JIT-compile every config of this shape once, at load time: prefill
    sizes are not CUDA-graph captured, so a first-use compile would stall a
    request. A config is reused for any M, so there is no recompile later."""
    configs = get_quack_w4a16_configs(n, k)
    assert configs is not None
    prev = 0
    for m_max, tile_m, tile_n, split_k in configs:
        key = (n, k, tile_m, tile_n, split_k)
        if key not in _COMPILED:
            x = torch.zeros(prev + 1, k, dtype=torch.bfloat16, device=w_blob.device)
            _quack_w4a16_mm(x, w_blob, w_sf, n)
            _COMPILED.add(key)
        prev = m_max


class QuackW4A16LinearKernel(MPLinearKernel):
    backend = "quack"

    @classmethod
    def get_min_capability(cls) -> int:
        return 90

    @classmethod
    def can_implement(cls, c: MPLinearLayerConfig) -> tuple[bool, str | None]:
        if not current_platform.is_cuda():
            return False, "QuACK W4A16 is CUDA only"
        if envs.VLLM_BATCH_INVARIANT:
            # The tables switch split-k on and off by M, so a row's output
            # depends on the batch size.
            return False, "QuACK W4A16 is not batch invariant"
        if not current_platform.is_device_capability(90):
            return False, "QuACK W4A16 is tuned for compute capability 90 only"
        if not _quack_w4a16_available():
            return False, "quack-kernels with gemm_w4a16 (int4awq) not installed"
        if c.weight_type != scalar_types.uint4 or not c.zero_points:
            return False, "QuACK W4A16 supports uint4 weights with zero points"
        if c.group_size != _GROUP_SIZE:
            return False, f"QuACK W4A16 supports group size {_GROUP_SIZE} only"
        if c.act_type != torch.bfloat16:
            return False, "QuACK W4A16 needs bfloat16 activations"
        if c.out_type not in (None, torch.bfloat16):
            return False, "QuACK W4A16 produces bfloat16 output only"
        k, n = c.partition_weight_shape
        if n % 128 != 0 or k % 128 != 0:
            return False, "QuACK W4A16 needs N and K divisible by 128"
        if get_quack_w4a16_configs(n, k) is None:
            return False, f"no QuACK W4A16 config for N={n}, K={k} on this GPU"
        return True, None

    # Input layout, as for Machete:
    #  `w_q`  {input_dim = 0, output_dim = 1, packed_dim = 0}
    #  `w_s`  {input_dim = 0, output_dim = 1}
    #  `w_zp` {input_dim = 0, output_dim = 1, packed_dim = 1}
    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        c = self.config
        k, n = c.partition_weight_shape
        # The zero points are folded into `w_sf` and retired below, which clears
        # `w_zp_name`. A weight reload reruns this on the same kernel with the
        # kept checkpoint parameters, so keep the name to find them again.
        if self.w_zp_name is not None:
            self._w_zp_checkpoint_name = self.w_zp_name
        self.w_zp_name = self._w_zp_checkpoint_name
        w_q, w_s, w_zp = self._get_weight_params(layer)
        assert isinstance(w_q, BasevLLMParameter)
        assert isinstance(w_s, BasevLLMParameter)
        assert isinstance(w_zp, BasevLLMParameter)
        permute_param_layout_(w_q, input_dim=0, output_dim=1, packed_dim=0)
        permute_param_layout_(w_s, input_dim=0, output_dim=1)
        permute_param_layout_(w_zp, input_dim=0, output_dim=1, packed_dim=1)
        q = unpack_quantized_values_into_int32(w_q.data, c.weight_type, packed_dim=0)
        z = unpack_quantized_values_into_int32(w_zp.data, c.weight_type, packed_dim=1)
        w_blob, w_sf = repack_for_quack(q, w_s.data, z)
        del q, z

        self._transform_param(layer, self.w_q_name, lambda _: w_blob)
        self._transform_param(layer, self.w_s_name, lambda _: w_sf)
        self._retire_unused_zp(layer)
        _compile_configs(n, k, w_blob, w_sf)

    def apply_weights(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        n = self.config.partition_weight_shape[1]
        w_blob, w_sf, _ = self._get_weight_params(layer)
        x_2d = x.reshape(-1, x.shape[-1])
        output = torch.ops.vllm.quack_w4a16_mm(x_2d, w_blob, w_sf, n)
        if bias is not None:
            output.add_(bias)
        return output.reshape(x.shape[:-1] + (n,))
