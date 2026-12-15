# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections.abc import Callable, Iterable
from enum import Enum
from typing import TYPE_CHECKING, Any, Literal, cast, overload

import torch

from vllm.distributed.eplb.eplb_state import EplbState
from vllm.logger import init_logger
from vllm.model_executor.custom_op import PluggableLayer
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
)
from vllm.model_executor.layers.fused_moe.expert_map_manager import (
    ExpertMapManager,
)
from vllm.model_executor.layers.fused_moe.fused_moe_method_base import (
    FusedMoEMethodBase,
)
from vllm.model_executor.layers.fused_moe.moe_output import UnfinalizedMoEOutput
from vllm.model_executor.layers.fused_moe.routed_experts_capturer import (
    RoutedExpertsSink,
)
from vllm.model_executor.layers.fused_moe.unquantized_fused_moe_method import (
    UnquantizedFusedMoEMethod,
)
from vllm.model_executor.layers.quantization.base_config import (
    QuantizationConfig,
    resolve_quant_method,
)
from vllm.model_executor.utils import copy_weight_, kernel_parameters
from vllm.utils.math_utils import cdiv

if TYPE_CHECKING:
    from vllm.model_executor.layers.fused_moe.runner.shared_experts import SharedExperts


logger = init_logger(__name__)


def _uses_global_input_scale(
    quant_method: FusedMoEMethodBase, weight_name: str
) -> bool:
    return (
        getattr(quant_method, "use_global_sf", False) and "input_scale" in weight_name
    )


def _index_expert_mapping(
    mapping: list[tuple[str, str, int, str]],
) -> dict[str, list[tuple[str, str, int, str]]]:
    """Index by logical checkpoint ID, preserving entry order and EPLB replicas.

    An empty index keeps the full scan for unsupported mapping names.
    """
    mapping_by_expert: dict[str, list[tuple[str, str, int, str]]] = {}
    for entry in mapping:
        prefix, _, suffix = entry[1].partition(".")
        expert_key, sep, _ = suffix.partition(".")
        if (
            prefix != "experts"
            or not expert_key
            or (expert_key.isdecimal() and not sep)
        ):
            return {}
        if expert_key.isdecimal():
            mapping_by_expert.setdefault(expert_key, []).append(entry)
    return mapping_by_expert


class FusedMoeWeightScaleSupported(Enum):
    TENSOR = "tensor"
    CHANNEL = "channel"
    GROUP = "group"
    BLOCK = "block"


@PluggableLayer.register("routed_experts")
class _BF16ExpertSlabReloader:
    """Bounded double-buffered BF16 pinned-host slab reloader for MoE weight updates.

    Reuses two flat pinned-host pools across arbitrary `(rows, cols)` expert shapes
    (zero repeated `cudaHostAlloc`), overlapping CPU staging with async H2D DMA.
    """

    def __init__(self, slab_size: int = 256) -> None:
        self.slab_size = slab_size
        self._bufs: list[torch.Tensor | None] = [None, None]
        self._events: list[torch.cuda.Event | None] = [None, None]
        self._cur = 0
        self._key: tuple[int, str, int, int] | None = None
        self._param: torch.nn.Parameter | None = None
        self._dst_offset = 0
        self._dst_size = 0
        self._shard_dim = 0
        self._shape: tuple[int, int] = (0, 0)
        self._expert_ids: list[int] = []

    def _ensure_buf(self, shape: tuple[int, int]) -> torch.Tensor:
        need = self.slab_size * shape[0] * shape[1]
        buf = self._bufs[self._cur]
        if buf is None or buf.numel() < need:
            buf = torch.empty(
                need, dtype=torch.bfloat16, pin_memory=torch.cuda.is_available()
            )
            self._bufs[self._cur] = buf
        elif (ev := self._events[self._cur]) is not None:
            ev.synchronize()
            self._events[self._cur] = None
        return buf[:need].view(self.slab_size, shape[0], shape[1])

    def stage(
        self,
        param: torch.nn.Parameter,
        shard_id: str,
        shard_dim: int,
        expert_id: int,
        loaded_weight: torch.Tensor,
        tp_rank: int,
        is_act_and_mul: bool,
    ) -> bool:
        if shard_id not in ("w1", "w2", "w3") or loaded_weight.ndim != 2:
            return False
        dst_offset = 0
        dst_size = param.data.shape[1 + shard_dim]
        if shard_id in ("w1", "w3") and is_act_and_mul:
            half = dst_size // 2
            dst_offset = 0 if shard_id == "w1" else half
            dst_size = half
        start = tp_rank * dst_size
        if start + dst_size > loaded_weight.shape[shard_dim]:
            return False
        sliced = loaded_weight.narrow(shard_dim, start, dst_size)
        if sliced.dtype != torch.bfloat16:
            sliced = sliced.to(torch.bfloat16)
        key = (id(param), shard_id, dst_offset, dst_size)
        if self._key is not None and self._key != key:
            self.flush()
        self._key = key
        self._param = param
        self._dst_offset = dst_offset
        self._dst_size = dst_size
        self._shard_dim = shard_dim
        self._shape = (sliced.shape[0], sliced.shape[1])
        buf = self._ensure_buf(self._shape)
        slot = len(self._expert_ids)
        buf[slot].copy_(sliced)
        self._expert_ids.append(expert_id)
        if len(self._expert_ids) >= self.slab_size:
            self.flush()
        return True

    def flush(self) -> None:
        if not self._expert_ids or self._param is None:
            self._key = None
            self._param = None
            self._expert_ids.clear()
            return
        n = len(self._expert_ids)
        buf = self._bufs[self._cur]
        assert buf is not None
        r, c = self._shape
        view = buf[: n * r * c].view(n, r, c)
        device = self._param.device
        dst = self._param.data.narrow(
            1 + self._shard_dim, self._dst_offset, self._dst_size
        )
        e0 = self._expert_ids[0]
        if self._expert_ids == list(range(e0, e0 + n)):
            dst[e0 : e0 + n].copy_(view, non_blocking=True)
        else:
            gpu_slab = view.to(device, non_blocking=True)
            idx = torch.tensor(self._expert_ids, dtype=torch.long, device=device)
            dst.index_copy_(0, idx, gpu_slab)
        ev = torch.cuda.Event()
        ev.record()
        self._events[self._cur] = ev
        self._expert_ids.clear()
        self._key = None
        self._param = None
        self._cur ^= 1


_BF16_SLAB_RELOADER = _BF16ExpertSlabReloader()


def flush_bf16_expert_slab_reloader() -> None:
    """Flush any pending batched BF16 MoE expert reload slabs to GPU."""
    _BF16_SLAB_RELOADER.flush()


class RoutedExperts(PluggableLayer):
    """Container for routed expert weights and execution logic.

    This module owns the expert weight parameters (w13_weight, w2_weight, scales, etc.)
    and handles:
    - Loading checkpoint weights into parameters
    - Executing routed experts via quant_method.apply()
    """

    # Hash-routing table, owned by the gate.
    hash_indices_table: torch.Tensor | None = None

    def __init__(
        self,
        layer_name: str,
        params_dtype: torch.dtype,
        moe_config: FusedMoEConfig,
        quant_config: QuantizationConfig | None,
        expert_map_manager: ExpertMapManager,
        ckpt_gate_proj_name: str = "gate_proj",
        ckpt_down_proj_name: str = "down_proj",
        ckpt_up_proj_name: str | None = "up_proj",
        is_fused_checkpoint_transposed: bool = False,
        #
        # Extra params that are needed by quant_methods, pass along for now
        # Prefer getting these from other sources, e.g. moe_config or
        # router object
        #
        renormalize: bool = True,
        use_grouped_topk: bool = False,
        num_expert_group: int | None = None,
        topk_group: int | None = None,
        custom_routing_function: Callable | None = None,
        scoring_func: str = "softmax",
        routed_scaling_factor: float = 1.0,
        swiglu_limit: float | None = None,
        swiglu_alpha: float | None = None,
        swiglu_beta: float | None = None,
        e_score_correction_bias: torch.Tensor | None = None,
        apply_router_weight_on_input: bool = False,
        hash_indices_table: torch.Tensor | None = None,
    ):
        super().__init__()
        self.layer_name = layer_name
        self.moe_config = moe_config
        self.quant_config = quant_config
        self.ckpt_gate_proj_name = ckpt_gate_proj_name
        self.ckpt_down_proj_name = ckpt_down_proj_name
        self.ckpt_up_proj_name = ckpt_up_proj_name
        if moe_config.is_act_and_mul == (ckpt_up_proj_name is None):
            raise ValueError(
                f"{layer_name}: ckpt_up_proj_name={ckpt_up_proj_name!r} is "
                f"inconsistent with activation {moe_config.activation.value!r}. "
                "Gated MoE needs an up projection name; non-gated MoE must "
                "pass None."
            )
        self.is_fused_checkpoint_transposed = is_fused_checkpoint_transposed
        self.expert_map_manager = expert_map_manager
        self.hidden_size = moe_config.hidden_dim
        self.global_num_experts = moe_config.num_experts
        self.local_num_experts = moe_config.num_local_experts
        self.params_dtype = params_dtype

        # Register buffers for state_dict compatibility
        self.update_expert_map_info()

        self.rocm_aiter_fmoe_enabled = moe_config.rocm_aiter_fmoe_enabled

        # It would be good to eventually codify these in FusedMoEConfig
        # or some other config.
        self.top_k = self.moe_config.experts_per_token
        self.activation = self.moe_config.activation
        self.renormalize = renormalize
        self.use_grouped_topk = use_grouped_topk
        self.num_expert_group = num_expert_group
        self.topk_group = topk_group
        self.custom_routing_function = custom_routing_function
        self.scoring_func = scoring_func
        self.routed_scaling_factor = routed_scaling_factor
        self.swiglu_limit = swiglu_limit
        self.swiglu_alpha = swiglu_alpha
        self.swiglu_beta = swiglu_beta
        self.e_score_correction_bias = e_score_correction_bias
        # Set by bind_routed_experts_capturer for monolithic kernels.
        self.routing_sink: RoutedExpertsSink | None = None
        self.apply_router_weight_on_input = apply_router_weight_on_input
        # The gate owns this Parameter: keep it out of this module's parameters.
        object.__setattr__(self, "hash_indices_table", hash_indices_table)
        # End random parameters
        self._loaded_expert_biases: set[str] = set()

        self.quant_method = self._get_quant_method(
            self.layer_name,
            self.quant_config,
            self.moe_config,
        )

        # Only set when FSE go through online quantization, with pre-quantized routed.
        self.shared_expert_online_loader = None
        online_config = getattr(self.quant_config, "online_quantization_config", None)
        if (
            online_config is not None
            and self.expert_map_manager.num_fused_shared_experts > 0
        ):
            from vllm.model_executor.layers.quantization.online.shared_expert import (
                OnlineSharedExpertLoader,
            )

            self.shared_expert_online_loader = OnlineSharedExpertLoader(
                self.quant_config,
                online_config,
                self.quant_method,
                self.moe_config.shared_expert_prefix,
                self.moe_config.num_logical_experts,
                self.expert_map_manager.num_fused_shared_experts,
            )

        # Round up hidden size and update moe_config.
        # TODO: move roundup to _get_quant_method?
        self.hidden_size, self.intermediate_size_per_partition = (
            self.quant_method.maybe_roundup_sizes(
                self.hidden_size,
                self.moe_config.intermediate_size_per_partition,
                self.moe_config.in_dtype,
                self.moe_config.moe_parallel_config,
            )
        )
        self.moe_config.hidden_dim = self.hidden_size
        self.moe_config.intermediate_size_per_partition = (
            self.intermediate_size_per_partition
        )

        if (
            self.moe_config.moe_parallel_config.enable_eplb
            and not self.quant_method.supports_eplb
        ):
            # TODO: Add support for additional quantization methods.
            # The implementation for other quantization methods does not
            # contain essential differences, but the current quant API
            # design causes duplicated work when extending to new
            # quantization methods, so I'm leaving it for now.
            # If you plan to add support for more quantization methods,
            # please refer to the implementation in `Fp8MoEMethod`.
            raise NotImplementedError(
                f"EPLB is not supported {self.quant_method.__class__.__name__}."
            )

        moe_quant_params: dict[str, Any] = {
            "num_experts": moe_config.num_local_experts,
            "hidden_size": self.hidden_size,
            "unpadded_hidden_size": self.moe_config.hidden_dim_unpadded,
            "intermediate_size_per_partition": (
                self.moe_config.intermediate_size_per_partition
            ),
            "params_dtype": params_dtype,
            "weight_loader": self.weight_loader,
            "global_num_experts": moe_config.num_experts,
        }

        self.quant_method.create_weights(layer=self, **moe_quant_params)

        loader = self.shared_expert_online_loader
        if loader is not None and loader.stages_shared_experts:
            loader.create_staging(self, params_dtype, weight_loader=self.weight_loader)

        self._flag_padding_for_reload()

    def _flag_padding_for_reload(self) -> None:
        """Flag the params a direct reload zero-fills whole at begin; decided
        from the sizes at construction, before post-load processing."""
        c = self.moe_config
        inter = c.intermediate_size_per_partition
        if not (
            c.hidden_dim > (c.hidden_dim_unpadded or c.hidden_dim)
            or inter > (c.intermediate_size_per_partition_unpadded or inter)
            # The loader refills this padding too, but a load plan skips loader fills.
            or c.tp_shard_with_padding
        ):
            return
        # Per-expert scalars ((E,), (E, <=2)) aren't padded.
        for p in self._parameters.values():
            if p is not None and p.ndim > 1 and p.numel() > 2 * p.shape[0]:
                p.fill_on_reload = True

    # TODO(bnell): Temporary hack. Get rid of this.
    def _replace_quant_method(self, quant_method: FusedMoEMethodBase):
        self.quant_method = quant_method

    # TODO(bnell): Hack for elastic_ep. Get rid of this
    def _set_moe_config(self, new_moe_config: FusedMoEConfig):
        self.moe_config = new_moe_config
        self.global_num_experts = new_moe_config.num_experts
        # local experts?

    def _get_quant_method(
        self,
        prefix: str,
        quant_config: QuantizationConfig | None,
        moe_config: FusedMoEConfig,
    ) -> FusedMoEMethodBase:
        """Helper method to ensure quant_method is never None and
        of the proper type.
        """
        quant_method = None
        if quant_config is not None:
            quant_method = resolve_quant_method(quant_config, self, prefix)
        if quant_method is None:
            quant_method = UnquantizedFusedMoEMethod(moe_config)
        assert isinstance(quant_method, FusedMoEMethodBase)
        return quant_method

    def _ensure_moe_quant_config_init(self):
        if self.quant_method.moe_quant_config is None:
            # Note: the moe_quant_config can't be constructed until after
            # weight loading post processing.
            self.quant_method.moe_quant_config = (
                self.quant_method.get_fused_moe_quant_config(self)
            )

    @property
    def use_ep(self) -> bool:
        return self.moe_config.moe_parallel_config.use_ep

    @property
    def expert_map(self) -> torch.Tensor | None:
        # AITER fused-MoE kernels consume the 0/1 expert_mask; every other
        # backend consumes the canonical -1/local-slot map. Ask the active
        # experts kernel which it wants (only AITER sets consumes_expert_mask)
        # rather than keying on the global VLLM_ROCM_USE_AITER switch, which
        # does not reflect the per-layer kernel actually selected.
        moe_kernel = getattr(self.quant_method, "moe_kernel", None)
        if moe_kernel is not None and moe_kernel.fused_experts.consumes_expert_mask:
            return self.expert_mask
        return self._expert_map

    def update_expert_map_info(self):
        # Update local attributes from ExpertMapManager
        self.local_num_experts = self.expert_map_manager.local_num_experts
        self.expert_placement_strategy = self.expert_map_manager.placement_strategy
        self.register_buffer(
            "_expert_map", self.expert_map_manager.expert_map, persistent=False
        )
        self.register_buffer(
            "expert_mask", self.expert_map_manager.expert_mask, persistent=False
        )

        # Get routing tables from ExpertMapManager
        routing_tables = self.expert_map_manager.routing_tables
        if routing_tables is not None:
            # Register routing tables as buffers for this layer
            global_to_physical, physical_to_global, local_global = routing_tables
            self.register_buffer(
                "expert_global_to_physical", global_to_physical, persistent=False
            )
            self.register_buffer(
                "expert_physical_to_global", physical_to_global, persistent=False
            )
            self.register_buffer(
                "expert_local_to_global", local_global, persistent=False
            )

    def _expert_routing_tables(
        self,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
        # Return cached routing tables if already registered as buffers
        if hasattr(self, "expert_global_to_physical"):
            return cast(
                tuple[torch.Tensor, torch.Tensor, torch.Tensor],
                (
                    self.expert_global_to_physical,
                    self.expert_physical_to_global,
                    self.expert_local_to_global,
                ),
            )
        return None

    def update_expert_map(self):
        # Update ExpertMapManager with new EP configuration
        # The moe_parallel_config (including ep_size and ep_rank)
        # should already be updated.
        # Note: ExpertMapManager.update() recalculates expert maps and
        # reinitializes routing tables internally.
        self.expert_map_manager.update(
            self.moe_config.moe_parallel_config,
            global_num_experts=self.global_num_experts,
        )

        # Update local attributes from ExpertMapManager
        self.update_expert_map_info()

    def _map_global_expert_id_to_local_expert_id(self, expert_id: int) -> int:
        """Map global expert ID to local expert ID."""
        return self.expert_map_manager.map_global_to_local(expert_id)

    #
    # Weight Loading Methods
    #

    @staticmethod
    def _to_scalar(loaded_weight: torch.Tensor) -> torch.Tensor:
        # Per-tensor scales arrive 0-D or as shape-(1,) (llm-compressor NVFP4);
        # reduce to a 0-D scalar. numel > 1 raises instead of broadcasting.
        return loaded_weight.reshape(())

    def _load_per_tensor_weight_scale(
        self,
        shard_id: str,
        param: torch.nn.Parameter,
        loaded_weight: torch.Tensor,
        expert_id: int,
    ):
        param_data = param.data
        # for per tensor weight quantization
        if shard_id in ("w1", "w3"):
            # We have to keep the weight scales of w1 and w3 because
            # we need to re-quantize w1/w3 weights after weight loading.
            idx = 0 if shard_id == "w1" else 1
            param_data[expert_id][idx] = self._to_scalar(loaded_weight)
        # If we are in the row parallel case (down_proj)
        elif shard_id == "w2":
            param_data[expert_id] = self._to_scalar(loaded_weight)

    def _load_combined_w13_weight_scale(
        self,
        shard_dim: int,
        loaded_weight: torch.Tensor,
        param: torch.Tensor,
        tp_rank: int,
    ):
        """Load w13 weight scales assuming that w1 weight scales and w3 weight
        scales are stored in the same loaded_weight tensor.
        """
        shard_size = param.shape[shard_dim]
        loaded_weight = loaded_weight.narrow(
            shard_dim, shard_size * tp_rank, shard_size
        )
        copy_weight_(param, loaded_weight)

    def _load_model_weight_or_group_weight_scale(
        self,
        shard_dim: int,
        expert_data: torch.Tensor,
        shard_id: str,
        loaded_weight: torch.Tensor,
        tp_rank: int,
        is_scale: bool = False,
    ):
        """Load grouped weight scales for group quantization or model weights

        Args:
            shard_dim: dimension to shard
            expert_data: parameter for a particular expert
            shard_id: either w1, w2, or w3
            loaded_weight: checkpoint weight to load into the param
            tp_rank: tensor parallel rank
            is_scale: whether padding should use unit scales instead of zero weights.

        """
        padded_tp = self.moe_config.tp_shard_with_padding
        if padded_tp:
            destination = expert_data
            if shard_id in ("w1", "w3") and self.moe_config.is_act_and_mul:
                half = destination.shape[shard_dim] // 2
                destination = destination.narrow(
                    shard_dim, 0 if shard_id == "w1" else half, half
                )
            shard_size = destination.shape[shard_dim]
            expected_size = (
                self.moe_config.intermediate_size
                * shard_size
                // self.moe_config.intermediate_size_per_partition
            )
            if loaded_weight.shape[shard_dim] != expected_size:
                raise ValueError(
                    "Block-aligned TP loading expects an unsharded checkpoint "
                    f"projection of size {expected_size}, got "
                    f"{loaded_weight.shape[shard_dim]}."
                )
            start = min(tp_rank * shard_size, expected_size)
            size = min(shard_size, expected_size - start)
            loaded_weight = loaded_weight.narrow(shard_dim, start, size)
            destination.fill_(1 if is_scale else 0)

        if shard_id == "w2":
            self._load_w2(
                shard_dim=shard_dim,
                loaded_weight=loaded_weight,
                expert_data=expert_data,
                tp_rank=tp_rank,
                load_full=padded_tp,
            )
        elif shard_id in ("w1", "w3"):
            self._load_w13(
                shard_id=shard_id,
                shard_dim=shard_dim,
                loaded_weight=loaded_weight,
                expert_data=expert_data,
                tp_rank=tp_rank,
                load_full=padded_tp,
            )

    def _load_per_channel_weight_scale(
        self,
        expert_data: torch.Tensor,
        shard_dim: int,
        shard_id: str,
        loaded_weight: torch.Tensor,
        tp_rank: int,
    ):
        # for per channel weight quantization
        if shard_id == "w2":
            hidden_dim = self._get_hidden_dim(shard_dim, expert_data.ndim)
            expert_data = self._narrow_expert_data_for_padding(
                expert_data,
                loaded_weight,
                hidden_dim=hidden_dim,
                shard_dim=shard_dim,
            )
            copy_weight_(expert_data, loaded_weight)
        elif shard_id in ("w1", "w3"):
            self._load_w13(
                shard_id=shard_id,
                shard_dim=shard_dim,
                loaded_weight=loaded_weight,
                expert_data=expert_data,
                tp_rank=tp_rank,
            )

    @staticmethod
    def _get_hidden_dim(shard_dim: int, ndim: int) -> int:
        """Compute the hidden dimension index from the shard (intermediate)
        dimension and tensor rank.

        For 2D weight tensors the two data dims are (0, 1). For 3D tensors
        with an expert dimension at dim 0, they are (1, 2). `shard_dim`
        occupies one of these; the hidden dimension is the other.
        For 1D tensors (e.g. per-channel scales) returns 0.
        """
        if ndim < 2:
            return 0
        dim_a = ndim - 2
        dim_b = ndim - 1
        if shard_dim == dim_a:
            return dim_b
        if shard_dim == dim_b:
            return dim_a
        raise ValueError(
            f"shard_dim={shard_dim} is not a valid data dimension "
            f"for a {ndim}D tensor (expected {dim_a} or {dim_b})"
        )

    @staticmethod
    def _orient_fused_weight(
        fused_weight: torch.Tensor,
        is_fused_checkpoint_transposed: bool,
    ) -> torch.Tensor:
        """Normalise a fused expert tensor to the vLLM weight layout."""
        if is_fused_checkpoint_transposed:
            return fused_weight.transpose(-1, -2)
        return fused_weight

    @staticmethod
    def _narrow_expert_data_for_padding(
        expert_data: torch.Tensor,
        loaded_weight: torch.Tensor,
        hidden_dim: int,
        shard_dim: int | None = None,
    ) -> torch.Tensor:
        """Narrow expert_data to match loaded_weight for padded dimensions.

        When backends (e.g., DeepEP) round up hidden_size, weight parameters
        are larger than checkpoint weights. Narrow the padded hidden dimension
        before copying. Similarly, when padding occurs on the shard
        (intermediate) dimension (e.g. for MXFP4 GEMM), narrow that dimension
        as well.

        Args:
            expert_data: The (possibly padded) parameter tensor to narrow.
            loaded_weight: The checkpoint weight tensor with original size.
            hidden_dim: The dimension index corresponding to hidden_size.
                Must be non-negative.
            shard_dim: The dimension index corresponding to the shard
                (intermediate) dimension. Defaults to `None`.

        """
        dims = (hidden_dim,) if shard_dim is None else (hidden_dim, shard_dim)
        if loaded_weight.ndim > 0:
            for dim in dims:
                if (
                    0 <= dim < expert_data.ndim
                    and dim < loaded_weight.ndim
                    and expert_data.shape[dim] > loaded_weight.shape[dim]
                ):
                    expert_data = expert_data.narrow(dim, 0, loaded_weight.shape[dim])
        return expert_data

    def _load_w13(
        self,
        expert_data: torch.Tensor,
        shard_dim: int,
        shard_id: str,
        loaded_weight: torch.Tensor,
        tp_rank: int,
        load_full: bool = False,
    ):
        # Index the loaded weight for tp sharding.
        # gate_up_proj: "MergedColumnParallel", so tp sharding on output_dim
        if self.moe_config.is_act_and_mul:
            shard_size = expert_data.shape[shard_dim] // 2
        else:
            shard_size = expert_data.shape[shard_dim]
        # Only narrow if the loaded_weight is not a scalar (0-dim tensor)
        # and we're not loading the full weight
        if not load_full and loaded_weight.ndim > 0:
            # When the parameter has been padded (e.g. MXFP4 rounding up
            # intermediate_size_per_partition), shard_size is the padded
            # size.  Compute the offset into the checkpoint weight using
            # the *unpadded* per-rank size so that every TP rank lands at
            # the correct slice.
            tp_size = self.moe_config.moe_parallel_config.tp_size
            loaded_per_rank = loaded_weight.shape[shard_dim] // tp_size
            start_offset = loaded_per_rank * tp_rank
            available = loaded_weight.shape[shard_dim] - start_offset
            if available <= 0:
                # If there is no available weight to load for this TP rank
                # (can happen on last TP rank with padding), we can skip
                # loading and return early
                return
            narrow_size = min(loaded_per_rank, available)
            loaded_weight = loaded_weight.narrow(shard_dim, start_offset, narrow_size)
        # Narrow parameter and load.
        # w1, gate_proj: Load into first logical weight of w13.
        if shard_id == "w1":
            expert_data = expert_data.narrow(shard_dim, 0, shard_size)
        # w3, up_proj: Load into second logical weight of w13.
        else:
            assert shard_id == "w3"
            expert_data = expert_data.narrow(shard_dim, shard_size, shard_size)
        hidden_dim = self._get_hidden_dim(shard_dim, expert_data.ndim)
        expert_data = self._narrow_expert_data_for_padding(
            expert_data,
            loaded_weight,
            hidden_dim=hidden_dim,
            shard_dim=shard_dim,
        )
        copy_weight_(expert_data, loaded_weight)

    def _load_w2(
        self,
        expert_data: torch.Tensor,
        shard_dim: int,
        loaded_weight: torch.Tensor,
        tp_rank: int,
        load_full: bool = False,
    ):
        # Index the loaded weight for tp sharding.
        # down_proj: "RowParallel" so tp sharding on input_dim
        # Padded TP weights have already been sliced by the grouped loader.
        if not load_full and loaded_weight.ndim > 0:
            # Same padding fix as _load_w13: use unpadded per-rank size.
            tp_size = self.moe_config.moe_parallel_config.tp_size
            loaded_per_rank = loaded_weight.shape[shard_dim] // tp_size
            start_offset = loaded_per_rank * tp_rank
            available = loaded_weight.shape[shard_dim] - start_offset
            if available <= 0:
                # If there is no available weight to load for this TP rank
                # (can happen on last TP rank with padding), we can skip
                # loading and return early
                return
            narrow_size = min(loaded_per_rank, available)
            loaded_weight = loaded_weight.narrow(shard_dim, start_offset, narrow_size)
        # w2, down_proj: Load into only logical weight of w2.
        hidden_dim = self._get_hidden_dim(shard_dim, expert_data.ndim)
        expert_data = self._narrow_expert_data_for_padding(
            expert_data,
            loaded_weight,
            hidden_dim=hidden_dim,
            shard_dim=shard_dim,
        )
        if (
            loaded_weight.device.type == "cpu"
            and expert_data.device.type == "cuda"
            and not expert_data.is_contiguous()
            and expert_data.ndim == 2
        ):
            # A strided CPU-to-CUDA copy can allocate a full-shard CUDA
            # temporary. Make the TP slice contiguous on CPU and copy rows
            # in chunks to limit the temporary used for the padded view.
            loaded_weight = loaded_weight.contiguous()
            num_chunks = max(cdiv(loaded_weight.nbytes, 1 << 20), 1)
            for dst, src in zip(
                expert_data.chunk(num_chunks, dim=0),
                loaded_weight.chunk(num_chunks, dim=0),
            ):
                copy_weight_(dst, src)
            return
        copy_weight_(expert_data, loaded_weight)

    def _load_single_value(
        self, param: torch.nn.Parameter, loaded_weight: torch.Tensor, expert_id: int
    ):
        param_data = param.data

        # Used for both scalar input_scale and the size-2 `weight_shape`
        # param (compressed-tensors). Assign directly so both shapes load;
        # _to_scalar's reshape(()) would reject the size-2 weight_shape.
        param_data[expert_id] = loaded_weight

    @overload
    def weight_loader(
        self,
        param: torch.nn.Parameter,
        loaded_weight: torch.Tensor,
        weight_name: str,
        shard_id: str,
        expert_id: int,
        return_success: Literal[False],
    ) -> None: ...

    @overload
    def weight_loader(
        self,
        param: torch.nn.Parameter,
        loaded_weight: torch.Tensor,
        weight_name: str,
        shard_id: str,
        expert_id: int,
        return_success: Literal[True],
    ) -> bool: ...

    def weight_loader(
        self,
        param: torch.nn.Parameter,
        loaded_weight: torch.Tensor,
        weight_name: str,
        shard_id: str,
        expert_id: int,
        return_success: bool = False,
    ) -> bool | None:
        quant_config_name = self.quant_config and self.quant_config.get_name()
        if quant_config_name == "gpt_oss_mxfp4":
            # (FIXME) for gpt-oss all experts are combined
            if "bias" in weight_name:
                dim1 = loaded_weight.shape[1]
                copy_weight_(param.data[:, :dim1], loaded_weight)
            else:
                dim1 = loaded_weight.shape[1]
                dim2 = loaded_weight.shape[2]
                copy_weight_(param.data[:, :dim1, :dim2], loaded_weight)
            return True if return_success else None

        from vllm.model_executor.layers.quantization.online.moe_base import (
            OnlineMoEMethodBase,
        )

        base_quant_method = self.quant_method

        # In case online MOE re-quantization is used, loading is handled
        # by the original quant method.
        if (
            isinstance(base_quant_method, OnlineMoEMethodBase)
            and base_quant_method.requantization_source is not None
        ):
            assert isinstance(
                base_quant_method.requantization_source, FusedMoEMethodBase
            )
            base_quant_method = base_quant_method.requantization_source

        quant_method_name = base_quant_method.__class__.__name__
        global_expert_id = expert_id
        num_global_experts = (
            self.moe_config.num_experts
            + self.expert_map_manager.num_fused_shared_experts
        )
        # `num_experts` counts logical and redundant experts; fused shared
        # slots are appended after them.
        # Expert substitution checkpoints name retained experts by their
        # logical ID, which is not bounded by the number of allocated slots.
        expert_substitution = getattr(self, "expert_substitution", None)
        if expert_substitution is not None:
            num_global_experts = (
                expert_substitution.num_logical_experts
                + self.expert_map_manager.num_fused_shared_experts
            )
        assert global_expert_id < num_global_experts, (
            f"Expert id {global_expert_id} is out of range for "
            f"{self.layer_name}; expected < {num_global_experts}"
        )
        expert_id = self._map_global_expert_id_to_local_expert_id(global_expert_id)

        use_global_sf = _uses_global_input_scale(base_quant_method, weight_name)

        if expert_id == -1 and not use_global_sf:
            # Failed to load this param since it's not local to this rank
            return False if return_success else None
        # Hereafter, `expert_id` is local physical id

        if self.shared_expert_online_loader is not None:
            param, expert_id, loaded = self.shared_expert_online_loader.load(
                self,
                param,
                loaded_weight,
                weight_name,
                shard_id,
                global_expert_id,
                expert_id,
            )
            if loaded is not None:
                return loaded if return_success else None

        # is_transposed: if the dim to shard the weight
        # should be flipped. Required by GPTQ/AWQ (K-first format).
        # should be whatever dimension intermediate_size_per_partition is
        is_transposed = getattr(param, "is_transposed", False)

        # compressed-tensors checkpoints with packed weights are stored flipped
        # TODO (mgoin): check self.quant_method.quant_config.quant_format
        # against known CompressionFormat enum values that have this quality
        if (
            quant_method_name
            in (
                "CompressedTensorsWNA16MoEMethod",
                "CompressedTensorsW4A16FlydslMoEMethod",
            )
            and is_transposed
        ):
            # Transpose on the parameter's device: a CPU transpose of the
            # mmap view reads the file column-wise, which is very slow on
            # NFS. The contiguous .to() reads it sequentially.
            loaded_weight = loaded_weight.to(param.device).t().contiguous()

        if shard_id not in ("w1", "w2", "w3"):
            raise ValueError(f"shard_id must be ['w1','w2','w3'] but got {shard_id}.")

        # Fetch the dim to shard the parameter/loaded weight
        # based on the shard id. This will be whatever
        # dimension intermediate_size_per_partition is used.
        SHARD_ID_TO_SHARDED_DIM = {"w1": 0, "w2": 1, "w3": 0}
        shard_dim = SHARD_ID_TO_SHARDED_DIM[shard_id]
        if is_transposed:
            shard_dim = int(not shard_dim)

        full_load = len(loaded_weight.shape) == 3
        if full_load:
            shard_dim += 1

        expert_data = param.data if full_load else param.data[expert_id]

        if "bias" in weight_name:
            self._loaded_expert_biases.add(weight_name.rsplit(".", 1)[-1])
            if shard_id == "w2":
                expert_data = self._narrow_expert_data_for_padding(
                    expert_data,
                    loaded_weight,
                    hidden_dim=0,
                )
                # w2 is row-parallel: its bias is added before the TP
                # all-reduce, so only one rank may hold it.
                if self.moe_config.tp_rank != 0:
                    loaded_weight = torch.zeros_like(loaded_weight)
                copy_weight_(expert_data, loaded_weight)
            else:
                self._load_w13(
                    shard_id=shard_id,
                    shard_dim=0,
                    loaded_weight=loaded_weight,
                    expert_data=expert_data,
                    tp_rank=self.moe_config.tp_rank,
                )
            return True if return_success else None

        # Case input scale: input_scale loading is only supported for fp8
        if "input_scale" in weight_name:
            # this is needed for compressed-tensors only
            loaded_weight = loaded_weight.to(param.data.device)

            # ModelOpt and Quark NVFP4 store w13 input scales as two logical
            # shards. The generic assignment below would broadcast w1/w3 into
            # the whole expert row, so the second shard would overwrite the
            # first, and the layerwise loader would count each scalar twice.
            if (
                (
                    "ModelOpt" in quant_method_name
                    or quant_method_name == "QuarkNvfp4MoEMethod"
                )
                and param.data.ndim == 2
                and shard_id in ("w1", "w3")
            ):
                scale_expert_id = global_expert_id if use_global_sf else expert_id
                scale_shard_id = 0 if shard_id == "w1" else 1
                param.data[scale_expert_id][scale_shard_id] = self._to_scalar(
                    loaded_weight
                )
                return True if return_success else None

            if (
                "compressed" in quant_method_name.lower()
                and param.data[expert_id] != 1
                and (param.data[expert_id] - loaded_weight).abs() > 1e-5
            ):
                raise ValueError(
                    "input_scales of w1 and w3 of a layer "
                    f"must be equal. But got {param.data[expert_id]} "
                    f"vs. {loaded_weight}"
                )

            self._load_single_value(
                param=param,
                loaded_weight=loaded_weight,
                expert_id=global_expert_id if use_global_sf else expert_id,
            )
            return True if return_success else None

        # TODO @dsikka: ModelOpt should follow the proper MoE loading pattern
        if "ModelOpt" in quant_method_name:
            # Determine per-tensor weight scale patterns based on variant
            # Use the dedicated method instead of brittle string matching
            uses_weight_scale_2 = base_quant_method.uses_weight_scale_2_pattern()
            quant_method = getattr(param, "quant_method", None)

            # Call _load_per_tensor_weight_scale() to load per-tensor (scalar)
            # weights scales.
            # Input scales are always per-tensor.
            # Weight scales: FP4 uses "weight_scale_2" and FP8 uses
            # "weight_scale" for per-tensor scales.
            # NOTE: ModelOpt MXFP8 MoE uses block scales in weight_scale
            # tensors (quant_method=BLOCK), so those must not be treated
            # as per-tensor scalars here.
            is_block_weight_scale = (
                "weight_scale" in weight_name
                and quant_method == FusedMoeWeightScaleSupported.BLOCK.value
            )
            is_per_tensor = (
                "weight_scale_2" in weight_name
                if uses_weight_scale_2
                else "weight_scale" in weight_name
            ) or "input_scale" in weight_name
            is_per_tensor = is_per_tensor and not is_block_weight_scale
            if is_per_tensor:
                self._load_per_tensor_weight_scale(
                    shard_id=shard_id,
                    param=param,
                    loaded_weight=loaded_weight,
                    expert_id=expert_id,
                )
                return True if return_success else None

            # If the weight is w13_weight_scale and w13_weight_scales are
            # combined into single loaded_weight, call
            # _load_combined_w13_weight_scale() to load it.
            # This is checked by comparing the hidden_out dims of the
            # loaded_weight and the param.
            if "w13_weight_scale" in weight_name:
                loaded_weight_hidden_out = loaded_weight.shape[-2]
                param_hidden_out = param.data.shape[-2] * self.moe_config.tp_size
                if loaded_weight_hidden_out == param_hidden_out:
                    self._load_combined_w13_weight_scale(
                        shard_dim=shard_dim,
                        loaded_weight=loaded_weight,
                        param=expert_data,
                        tp_rank=self.moe_config.tp_rank,
                    )
                    return True if return_success else None

            # For other weights, call _load_model_weight_or_group_weight_scale()
            # to load it.
            if "weight" in weight_name:
                self._load_model_weight_or_group_weight_scale(
                    shard_id=shard_id,
                    shard_dim=shard_dim,
                    loaded_weight=loaded_weight,
                    expert_data=expert_data,
                    tp_rank=self.moe_config.tp_rank,
                )
            return True if return_success else None

        # Case weight scales, zero_points and offset, weight/input global scales
        if "scale" in weight_name or "zero" in weight_name or "offset" in weight_name:
            # load the weight scales and zp based on the quantization scheme
            # supported weight scales/zp can be found in
            # FusedMoeWeightScaleSupported
            # TODO @dsikka: once hardened, refactor to use vLLM Parameters
            # specific to each case
            quant_method = getattr(param, "quant_method", None)
            if quant_method == FusedMoeWeightScaleSupported.CHANNEL.value:
                self._load_per_channel_weight_scale(
                    shard_id=shard_id,
                    shard_dim=shard_dim,
                    loaded_weight=loaded_weight,
                    expert_data=expert_data,
                    tp_rank=self.moe_config.tp_rank,
                )
            elif quant_method in [
                FusedMoeWeightScaleSupported.GROUP.value,
                FusedMoeWeightScaleSupported.BLOCK.value,
            ]:
                scale_refine = getattr(base_quant_method, "weight_scale_refine", None)
                if (
                    quant_method == FusedMoeWeightScaleSupported.BLOCK.value
                    and scale_refine is not None
                ):
                    # FP8 block scales are stored per (block_n, block_k) tile
                    # of the unsharded weight, while the TP-sharded parameters
                    # use a refined block grid (see Fp8MoEMethod). Upsample the
                    # scales to the refined grid (lossless: the refined block
                    # divides the checkpoint block) so per-rank slicing stays
                    # exact. Dim -2 is the weight's N dim, dim -1 is K.
                    loaded_weight = loaded_weight.repeat_interleave(
                        scale_refine[0], dim=-2
                    ).repeat_interleave(scale_refine[1], dim=-1)
                self._load_model_weight_or_group_weight_scale(
                    shard_id=shard_id,
                    shard_dim=shard_dim,
                    loaded_weight=loaded_weight,
                    expert_data=expert_data,
                    tp_rank=self.moe_config.tp_rank,
                    is_scale=True,
                )
            elif quant_method == FusedMoeWeightScaleSupported.TENSOR.value:
                self._load_per_tensor_weight_scale(
                    shard_id=shard_id,
                    param=param,
                    loaded_weight=loaded_weight,
                    expert_id=expert_id,
                )
            else:
                WEIGHT_SCALE_SUPPORTED = [e.value for e in FusedMoeWeightScaleSupported]
                raise ValueError(
                    f"quant method must be one of {WEIGHT_SCALE_SUPPORTED}"
                )
            return True if return_success else None

        # Case weight_shape
        if "weight_shape" in weight_name:
            # only required by compressed-tensors
            self._load_single_value(
                param=param, loaded_weight=loaded_weight, expert_id=expert_id
            )
            return True if return_success else None

        # Case model weights
        if "weight" in weight_name:
            from vllm.model_executor.model_loader.reload.lifecycle import (
                weight_update_active,
            )

            if (
                weight_update_active()
                and self.quant_config is None
                and param.dtype == torch.bfloat16
                and param.is_cuda
                and loaded_weight.device.type == "cpu"
                and not self.moe_config.tp_shard_with_padding
                and not is_transposed
                and _BF16_SLAB_RELOADER.stage(
                    param=param,
                    shard_id=shard_id,
                    shard_dim=shard_dim,
                    expert_id=expert_id,
                    loaded_weight=loaded_weight,
                    tp_rank=self.moe_config.tp_rank,
                    is_act_and_mul=self.moe_config.is_act_and_mul,
                )
            ):
                return True if return_success else None
            self._load_model_weight_or_group_weight_scale(
                shard_id=shard_id,
                shard_dim=shard_dim,
                loaded_weight=loaded_weight,
                expert_data=expert_data,
                tp_rank=self.moe_config.tp_rank,
            )
            return True if return_success else None

        return False if return_success else None

    def load_weights(
        self, weights: Iterable[tuple[str, torch.Tensor]]
    ) -> Iterable[str]:
        expert_mapping = self.get_expert_mapping(include_fused=True)
        mapping_by_expert = _index_expert_mapping(expert_mapping)
        quant_method = getattr(self, "quant_method", None)
        source_method = getattr(quant_method, "requantization_source", None)

        for expert_name, loaded_weight in weights:
            # checkpoint names do not depend on LoRA wrapping; accept PEFT's too
            qual_name = f"{self.layer_name}.{expert_name.replace('.base_layer.', '.')}"
            has_single_experts_component = qual_name.count("experts.") == 1
            expert_key = qual_name.partition("experts.")[2].partition(".")[0]
            named_expert = (
                mapping_by_expert.get(expert_key)
                if has_single_experts_component
                else None
            )
            # Checkpoint tensors may stack every expert under the module
            # name without a per-expert index (``experts.gate_up_proj...``);
            # they carry all experts in one tensor whatever their rank.
            is_module_fused = has_single_experts_component and not (
                expert_key.isdecimal()
            )
            # Encoded per-expert [N, K / block_size, bytes_per_block] weights
            # have the same rank as fused [E, N, K] weights. An explicit expert
            # name identifies the per-expert layout without treating N as E.
            is_fused = named_expert is None and (
                loaded_weight.dim() == 3 or is_module_fused
            )
            # Fused tensors and ambiguous names keep the full mapping.
            candidates = expert_mapping
            if not is_fused and has_single_experts_component:
                candidates = named_expert or expert_mapping

            matched = False
            for param_name, weight_name, expert_id, shard_id in candidates:
                if weight_name not in qual_name:
                    if matched and is_fused:
                        # Fused tensors use the first contiguous run of matches.
                        break
                    continue
                matched = True
                is_per_expert_fused_w13 = (
                    not is_fused
                    and shard_id in {"w1", "w3"}
                    and any(
                        f".{fused_name}." in qual_name
                        for fused_name in ("gate_up_proj", "w13")
                    )
                )
                weight_name = qual_name.replace(weight_name, param_name)
                if (
                    named_expert is not None
                    and source_method is not None
                    and self._map_global_expert_id_to_local_expert_id(expert_id) == -1
                    and not _uses_global_input_scale(source_method, weight_name)
                ):
                    continue
                # Stacked MoNE checkpoints use gate_up_proj.weight_packed.
                # Mapping gate_up_proj to w13_weight leaves an extra "weight.":
                # w13_weight.weight_packed must become w13_weight_packed.
                # Fused biases still require the model's weight mapper.
                if not weight_name.endswith(".bias"):
                    weight_name = weight_name.replace(".w13_weight.", ".w13_").replace(
                        ".w2_weight.", ".w2_"
                    )
                param_name = weight_name.removeprefix(f"{self.layer_name}.")
                if self.shared_expert_online_loader is not None:
                    param_name = self.shared_expert_online_loader.redirect_param_name(
                        param_name, shard_id, expert_id
                    )
                param = getattr(self, param_name, None)
                if param is None:
                    if param_name.endswith(("w13_bias", "w2_bias")):
                        continue
                    raise AttributeError(
                        f"Layer {self.layer_name} has no parameter {param_name!r} "
                        f"for checkpoint weight {qual_name!r}"
                    )
                if is_fused:
                    quant_method = getattr(param, "quant_method", None)
                    # Block scales share the weight's two-dimensional layout.
                    # Other quantization metadata can use independent layouts.
                    uses_weight_layout = (
                        "scale" not in weight_name
                        or quant_method == FusedMoeWeightScaleSupported.BLOCK.value
                    )
                    # w1 and w3 share one fused tensor; use a local copy so the
                    # transpose below doesn't mutate loaded_weight across
                    # iterations (else w3 is transposed twice and wrongly chunked)
                    fused_weight = self._orient_fused_weight(
                        loaded_weight,
                        self.is_fused_checkpoint_transposed and uses_weight_layout,
                    )
                    if shard_id in {"w1", "w3"} and self.moe_config.is_act_and_mul:
                        # Repurpose expert_id for deconcatenating w1 and w3
                        experts_shard = fused_weight.chunk(2, dim=1)[expert_id]
                    else:
                        experts_shard = fused_weight
                    start = 0
                elif is_per_expert_fused_w13:
                    shard_index = 0 if shard_id == "w1" else 1
                    experts_shard = loaded_weight.chunk(2, dim=0)[
                        shard_index
                    ].unsqueeze(0)
                    start = expert_id
                else:
                    # loaded_weight is a single expert weight, so we add a dummy expert
                    # dimension to unify the loading logic with the fused case
                    experts_shard = loaded_weight.unsqueeze(0)
                    start = expert_id

                # Unified loading logic for fused and non-fused experts
                loaded_experts = experts_shard.unbind()
                if is_fused:
                    # Redundant physical experts replicate their logical one.
                    physical_to_logical = (
                        EplbState.build_initial_global_physical_to_logical_map(
                            len(loaded_experts),
                            self.moe_config.num_experts
                            - self.moe_config.num_logical_experts,
                        )
                    )
                    loaded_experts = [loaded_experts[i] for i in physical_to_logical]
                for expert_id, loaded_expert in enumerate(loaded_experts, start=start):
                    success = param.weight_loader(
                        param=param,
                        loaded_weight=loaded_expert,
                        weight_name=weight_name,
                        shard_id=shard_id,
                        expert_id=expert_id,
                        return_success=True,
                    )
                    if success:
                        logger.debug(
                            "Loaded expert %d of shard %s into %s for layer %s",
                            expert_id,
                            shard_id,
                            param_name,
                            self.layer_name,
                        )
                        yield param_name

    def get_expert_mapping(
        self,
        ckpt_gate_proj_name: str | None = None,
        ckpt_down_proj_name: str | None = None,
        ckpt_up_proj_name: str | None = None,
        include_fused: bool = False,
    ) -> list[tuple[str, str, int, str]]:
        moe_config = self.moe_config
        num_fused_shared_experts = self.expert_map_manager.num_fused_shared_experts
        num_redundant_experts = moe_config.num_experts - moe_config.num_logical_experts
        return self.build_expert_params_mapping(
            ckpt_gate_proj_name or self.ckpt_gate_proj_name,
            ckpt_down_proj_name or self.ckpt_down_proj_name,
            ckpt_up_proj_name or self.ckpt_up_proj_name,
            num_experts=moe_config.num_logical_experts + num_fused_shared_experts,
            num_redundant_experts=num_redundant_experts,
            routed_experts_prefix="",
            include_fused=include_fused,
            is_gated=moe_config.is_act_and_mul,
        )

    @staticmethod
    def make_expert_params_mapping(
        model: torch.nn.Module,
        ckpt_gate_proj_name: str,
        ckpt_down_proj_name: str,
        ckpt_up_proj_name: str | None,
        num_experts: int,
        num_redundant_experts: int = 0,
        routed_experts_prefix: str = "routed_experts",
    ) -> list[tuple[str, str, int, str]]:
        """Build the expert mapping, detecting the LoRA `base_layer.` prefix by
        scanning `model`'s parameters.

        Legacy entry point for models that still hand-roll `load_weights`; the
        `RoutedExperts` weight loader uses `get_expert_mapping` instead, which
        matches plain checkpoint names whatever the LoRA wrapping.
        See `build_expert_params_mapping` for the returned tuple format.
        """
        has_base_layer = any(".base_layer." in n for n, _ in model.named_parameters())
        prefix = "base_layer." if has_base_layer else ""
        # These loaders index ``params_dict[full_name]``, so both sides get it.
        mapping = RoutedExperts.build_expert_params_mapping(
            ckpt_gate_proj_name,
            ckpt_down_proj_name,
            ckpt_up_proj_name,
            num_experts,
            num_redundant_experts,
            routed_experts_prefix,
            lora_base_layer_prefix=prefix,
            lora_base_layer_prefix_on_param_name=prefix,
        )

        # All MoE layers of a model share the same FSE and quantization setup.
        routed_experts = next(
            (m for m in model.modules() if isinstance(m, RoutedExperts)), None
        )
        if routed_experts is None or routed_experts.shared_expert_online_loader is None:
            return mapping
        return routed_experts.shared_expert_online_loader.redirect_mapping(mapping)

    @staticmethod
    def build_expert_params_mapping(
        ckpt_gate_proj_name: str,
        ckpt_down_proj_name: str,
        ckpt_up_proj_name: str | None,
        num_experts: int,
        num_redundant_experts: int = 0,
        routed_experts_prefix: str = "routed_experts",
        lora_base_layer_prefix: str = "",
        lora_base_layer_prefix_on_param_name: str = "",
        include_fused: bool = False,
        is_gated: bool = True,
    ) -> list[tuple[str, str, int, str]]:
        """Create expert parameter mapping for weight loading with redundant experts.

        This mapping handles the physical-to-logical expert ID conversion needed
        when loading weights with EPLB redundant experts.

        Args:
            ckpt_gate_proj_name: Name of gate projection in checkpoint
            ckpt_down_proj_name: Name of down projection in checkpoint
            ckpt_up_proj_name: Name of up projection in checkpoint
            num_experts: Number of logical (non-redundant) experts
            num_redundant_experts: Number of redundant experts
            lora_base_layer_prefix: LoRA `base_layer.` prefix for the
                `weight_name` (checkpoint) side
            lora_base_layer_prefix_on_param_name: same, for the `param_name`
                side (`make_expert_params_mapping` indexes live names)
            include_fused: Prepend the fused pre-fused-checkpoint entries
            is_gated: Whether w13 holds gate and up (gated activation) or a
                single up projection. Selects the fused checkpoint layout.
            routed_experts_prefix: Prefix of the routed experts submodule

        Returns:
            List of tuples (param_name, weight_name, expert_id, shard_id)
            where:
            - param_name: Parameter name in the layer
            - weight_name: Weight name in checkpoint
            - expert_id: Physical expert ID
            - shard_id: Shard identifier (w1, w2, w3)

        """
        num_physical_experts = num_experts + num_redundant_experts

        # In the returned mapping:
        # - `expert_id` is the physical expert id
        # - `weight_name` contains the weight name of the logical expert
        # So that we should map the expert id to logical in `weight_name`
        physical_to_logical_map = (
            EplbState.build_initial_global_physical_to_logical_map(
                num_experts, num_redundant_experts
            )
        )

        if routed_experts_prefix != "":
            routed_experts_prefix = f"{routed_experts_prefix}."

        w13 = (
            f"experts.{lora_base_layer_prefix_on_param_name}{routed_experts_prefix}w13_"
        )
        w2 = f"experts.{lora_base_layer_prefix_on_param_name}{routed_experts_prefix}w2_"

        fused_mapping = []
        if include_fused:
            gate_up = None
            w13_shards: tuple[str, ...] = ("w1", "w3")
            if not is_gated:
                # Non-gated: the stacked checkpoint tensor is the up projection
                # itself, nothing to split into gate and up.
                gate_up = ckpt_gate_proj_name
                w13_shards = ("w1",)
            elif ckpt_gate_proj_name == "gate_proj" and ckpt_up_proj_name == "up_proj":
                gate_up = "gate_up_proj"
            elif ckpt_gate_proj_name == "w1" and ckpt_up_proj_name == "w3":
                gate_up = "w13"
            else:
                logger.warning(
                    "Unexpected gate/up projection names: %s, %s. "
                    "Fused gate/up mapping will be skipped.",
                    ckpt_gate_proj_name,
                    ckpt_up_proj_name,
                )
            if gate_up is not None:
                fused_mapping = [
                    # (param_name, weight_name, expert_id, shard_id)
                    # expert_id doubles as the chunk index when splitting w13.
                    *(
                        (f"{w13}weight", f"experts.{gate_up}", chunk, shard_id)
                        for chunk, shard_id in enumerate(w13_shards)
                    ),
                    (f"{w2}weight", f"experts.{ckpt_down_proj_name}", 0, "w2"),
                ]
            if gate_up is not None and is_gated:
                # Per-expert gate_up_proj tensors; the non-gated equivalent is
                # already covered by the per-expert mapping below.
                fused_mapping.extend(
                    (
                        w13,
                        (
                            f"experts.{physical_to_logical_map[expert_id]}."
                            f"{gate_up}.{lora_base_layer_prefix}"
                        ),
                        expert_id,
                        shard_id,
                    )
                    for expert_id in range(num_physical_experts)
                    for shard_id in ("w1", "w3")
                )

        per_expert_mapping = [
            # (param_name, weight_name, expert_id, shard_id)
            (
                w13 if weight_name in [ckpt_gate_proj_name, ckpt_up_proj_name] else w2,
                f"experts.{physical_to_logical_map[expert_id]}.{weight_name}.{lora_base_layer_prefix}",
                expert_id,
                shard_id,
            )
            for expert_id in range(num_physical_experts)
            for shard_id, weight_name in [
                ("w1", ckpt_gate_proj_name),
                ("w2", ckpt_down_proj_name),
                ("w3", ckpt_up_proj_name),
            ]
            if weight_name is not None
        ]

        return fused_mapping + per_expert_mapping

    def get_expert_weights(self) -> Iterable[torch.Tensor]:
        def _maybe_make_contiguous(
            name: str, p: torch.nn.Parameter
        ) -> torch.nn.Parameter:
            """In some cases, the last 2 dimensions (the non-expert dimensions)
            of the weight scale tensor are transposed. This function
            transforms the tensor (view update) so the tensor is contiguous().
            Example: A non-contiguous scale tensor,
              `x` of shape (E, 32, 16) and stride (512, 1, 32) is transformed to
              `x_` of shape (E, 16, 32) and stride (512, 32, 1).
              Note that we specifically use torch.transpose() so `x_` refers
              to the same underlying memory. The tensors `x` and `x_`, pointing
              to the same underlying memory make this transformation safe in the
              context of EPLB. i.e. It is the same memory and just the view
              is different.
            Note: This function handles the "weight_scale" tensors specifically.
            This could however be generalized to handle similar tensors.
            """
            if p.ndim != 3:
                return p
            if p.is_contiguous():
                # Already contiguous. do nothing.
                return p
            # p is non-contiguous. We only handle the case where the last 2
            # dimensions of the scales tensor is transposed. We can handle
            # other cases when they become relevant.
            is_transposed_12 = p.stride(1) == 1 and p.stride(2) != 1
            if "weight_scale" not in name or not is_transposed_12:
                # do nothing.
                return p

            # Do not update the layer parameter as the layer's MoE operations would
            # expect the parameter's tensor to the same shape / stride. Instead,
            # make a new torch.nn.Parameter that is used just in the context of
            # EPLB.
            return torch.nn.Parameter(
                torch.transpose(p.data, 1, 2), requires_grad=False
            )

        # Kernel views of the params: live ones only, under their runtime names
        # (an aliased checkpoint name such as `w13_weight_packed` is reported as
        # `w13_weight`, which the name filters below expect).
        weights = [
            (f"{prefix}.{name}" if prefix else name, p)
            for prefix, module in self.named_modules()
            for name, p in kernel_parameters(module).items()
        ]

        # EPLB must use shards when original weight storage has been released.
        # Use explicit metadata: some tensor subclasses lack untyped_storage().
        localized_freed = getattr(self, "localized_freed_full_weight_names", ())
        if localized_freed:
            weights = [(name, p) for name, p in weights if name not in localized_freed]

        weights = [(name, _maybe_make_contiguous(name, p)) for name, p in weights]

        # `w13_input_scale` and `w2_input_scale` are global per-tensor
        # activation scales shared across all experts (e.g. NVFP4).
        # They are broadcast views (stride 0) from .expand() and are
        # not actual expert weights, so exclude them from EPLB.
        NON_EXPERT_WEIGHTS = {
            "e_score_correction_bias",
            "w13_input_scale",
            "w2_input_scale",
            "hash_indices_table",
        }

        # Parameters of non-expert submodules that live inside runner (RoutedExperts).
        # These must be excluded from EPLB weight rearrangement.
        NON_EXPERT_PREFIXES = ()

        assert all(
            weight.is_contiguous()
            for name, weight in weights
            if not name.startswith(NON_EXPERT_PREFIXES)
            and name not in NON_EXPERT_WEIGHTS
        )

        return [
            weight.view(self.local_num_experts, -1)
            for name, weight in weights
            if name not in NON_EXPERT_WEIGHTS
            and weight.shape != torch.Size([])
            and not name.startswith(NON_EXPERT_PREFIXES)
        ]

    #
    # Execution
    #

    def forward_modular(
        self,
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        shared_experts: "SharedExperts | None" = None,
        shared_experts_input: torch.Tensor | None = None,
    ) -> torch.Tensor | UnfinalizedMoEOutput:
        """Execute routed experts using the quantization method's apply function.

        This is called by the runner after router selection (for modular kernels)
        quant_method.apply() which accesses the weights on this RoutedExperts
        instance.

        Args:
            x: Input tensor after any transforms
            topk_weights: Routing weights from router (for modular kernels)
            topk_ids: Selected expert IDs from router (for modular kernels)
            shared_experts: The shared experts (if any)
            shared_experts_input: Input for shared experts (if any)

        Returns:
            Finalized routed states or a deferred-finalize output.

        """
        assert not self.quant_method.is_monolithic

        # Modular kernels use pre-computed routing
        return self.quant_method.apply(
            layer=self,
            x=x,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            shared_experts=shared_experts,
            shared_experts_input=shared_experts_input,
        )

    def forward_monolithic(
        self,
        x: torch.Tensor,
        router_logits: torch.Tensor | None = None,
        input_ids: torch.Tensor | None = None,
        x_scale: torch.Tensor | None = None,
    ) -> torch.Tensor | UnfinalizedMoEOutput:
        """Execute routed experts using the quantization method's apply function.

        This is called by the runner after router selection (for modular kernels)
        or with router logits (for monolithic kernels). It delegates to
        quant_method.apply() which accesses the weights on this RoutedExperts
        instance.

        Args:
            x: Input tensor after any transforms
            router_logits: Router logits (for monolithic kernels)
            input_ids: input ids for DeepSeek V4
            x_scale: Scales of `x` when the caller already quantized it (needs
                `quant_method.accepts_quantized_input`)

        Returns:
            Finalized routed states or a deferred-finalize output.

        """
        assert self.quant_method.is_monolithic
        extra = {} if x_scale is None else {"x_scale": x_scale}

        # Monolithic kernels handle routing internally
        return self.quant_method.apply_monolithic(
            layer=self,
            x=x,
            router_logits=router_logits,
            input_ids=input_ids,
            **extra,
        )

    @property
    def supports_precomputed_routing(self) -> bool:
        """Whether a monolithic kernel can take vLLM's routing instead."""
        moe_kernel = getattr(self.quant_method, "moe_kernel", None)
        return moe_kernel is not None and moe_kernel.supports_precomputed_routing()

    def forward_monolithic_routed(
        self,
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
    ) -> torch.Tensor | UnfinalizedMoEOutput:
        """Run a monolithic kernel on vLLM's routing, where padding rows are -1
        and activate no expert, which the kernel's own routing cannot do."""
        moe_kernel = self.quant_method.moe_kernel
        assert moe_kernel is not None and moe_kernel.supports_precomputed_routing()
        return moe_kernel.apply_monolithic_routed(
            x,
            self.w13_weight,
            self.w2_weight,
            topk_weights,
            topk_ids,
            activation=self.activation,
            global_num_experts=self.global_num_experts,
            routing_sink=self.routing_sink,
        )

    def forward(
        self,
        *args,
        **kwargs,
    ) -> torch.Tensor:
        raise AssertionError("Call forward_modular or forward_monolithic instead.")


# Mark the RoutedExperts weight_loader as supporting MoE-specific parameters
RoutedExperts.weight_loader.supports_moe_loading = True  # type: ignore[attr-defined]
