# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import weakref
from collections.abc import Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from math import lcm

import torch
import torch.nn.functional as F
from torch.nn.parameter import Parameter

import vllm.envs as envs
from vllm import _custom_ops as ops
from vllm.config import (
    CUDAGraphMode,
    ParallelGroup,
    VllmConfig,
    get_current_vllm_config_or_none,
)
from vllm.distributed import (
    GroupCoordinator,
    divide,
    get_dp_group,
    get_dp_subgroup,
    get_pcp_tp_group,
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
    get_token_group,
    get_tp_group,
    peek_tp_group_for_parallel_group,
    tensor_model_parallel_all_reduce,
)
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.model_executor.custom_op import PluggableLayer
from vllm.model_executor.determinism.batch_invariant import (
    linear_batch_invariant,
)
from vllm.model_executor.layers.quantization.base_config import (
    QuantizationConfig,
    QuantizeMethodBase,
    method_has_implemented_embedding,
    resolve_quant_method,
)
from vllm.model_executor.layers.quantization.utils.fp8_utils import is_fp8
from vllm.model_executor.layers.utils import (
    dispatch_cpu_unquantized_gemm,
    dispatch_unquantized_gemm,
    maybe_use_skinny_gemm,
)
from vllm.model_executor.layers.vocab_parallel_exchange import reduce_embedding
from vllm.model_executor.parameter import BasevLLMParameter
from vllm.model_executor.utils import copy_weight_, set_weight_attrs
from vllm.platforms import current_platform
from vllm.utils.torch_utils import direct_register_custom_op

DEFAULT_VOCAB_PADDING_SIZE = 64

_EMBED_NAMES = frozenset(
    {"embed_tokens", "wte", "word_embeddings", "embedding", "tok_embeddings"}
)
_LMHEAD_NAMES = frozenset({"lm_head", "output", "embed_out", "head"})
_EMBED_LAYER_COUNTER = 0
_EMBED_LAYERS: dict[str, weakref.ReferenceType["VocabParallelEmbedding"]] = {}
_step_embedding_capacity: ContextVar[int | None] = ContextVar(
    "step_embedding_capacity", default=None
)


@contextmanager
def embedding_step_capacity_context(capacity: int | None):
    """Publish the agreed lookup length for embedding outside model forward."""
    token = _step_embedding_capacity.set(capacity)
    try:
        yield
    finally:
        _step_embedding_capacity.reset(token)


def _resolve_vocab_parallel_group(
    *,
    is_lm_head: bool,
    org_vocab_size: int,
    prefix: str,
    config: VllmConfig,
) -> ParallelGroup | None:
    from vllm.compilation.backends import model_tag

    parts = prefix.split(".") if prefix else []
    # Draft constructors can see the target config and use the same prefixes.
    # They keep their native shards. Drafters sharing the target install the
    # target modules (and their groups) after loading.
    if "mtp" in parts or model_tag in (
        "draft_model",
        "eagle_head",
        "dflash_head",
        "dspark_head",
    ):
        return None
    if config.model_config is not None:
        hf_vocab = getattr(config.model_config.hf_text_config, "vocab_size", None)
        valid_vocabs = {config.model_config.get_vocab_size()}
        if hf_vocab is not None:
            valid_vocabs.add(hf_vocab)
        if org_vocab_size not in valid_vocabs:
            return None
    leaf = parts[-1] if parts else ""
    if is_lm_head:
        return ParallelGroup.LM_HEAD if (not leaf or leaf in _LMHEAD_NAMES) else None
    return ParallelGroup.EMBED_TOKENS if (not leaf or leaf in _EMBED_NAMES) else None


class UnquantizedEmbeddingMethod(QuantizeMethodBase):
    """Unquantized method for embeddings."""

    supports_pre_processed_weights = True

    def create_weights(
        self,
        layer: torch.nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ):
        """Create weights for embedding layer."""
        weight = Parameter(
            torch.empty(
                sum(output_partition_sizes),
                input_size_per_partition,
                dtype=params_dtype,
            ),
            requires_grad=False,
        )
        set_weight_attrs(weight, {"input_dim": 1, "output_dim": 0})
        layer.register_parameter("weight", weight)
        set_weight_attrs(weight, extra_weight_attrs)

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        if current_platform.is_cpu():
            # The module post-load hook prepares GEMM after tied weights load.
            layer.cpu_linear = None
        elif current_platform.is_cuda() and isinstance(layer, ParallelLMHead):
            maybe_use_skinny_gemm(layer)

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if envs.VLLM_BATCH_INVARIANT and (
            current_platform.is_cuda_alike() or current_platform.is_xpu()
        ):
            return linear_batch_invariant(x, layer.weight, bias)
        if current_platform.is_cpu() and getattr(layer, "cpu_linear", None) is None:
            dispatch_cpu_unquantized_gemm(layer, remove_weight=False)
        return dispatch_unquantized_gemm()(layer, x, layer.weight, bias)

    def embedding(self, layer: torch.nn.Module, input_: torch.Tensor) -> torch.Tensor:
        return F.embedding(input_, layer.weight)

    def tie_weights(
        self, layer: torch.nn.Module, embed_tokens: "VocabParallelEmbedding"
    ):
        layer.weight = embed_tokens.weight
        return layer


def pad_vocab_size(vocab_size: int, pad_to: int = DEFAULT_VOCAB_PADDING_SIZE) -> int:
    """Pad the vocab size to the given value."""
    return ((vocab_size + pad_to - 1) // pad_to) * pad_to


def vocab_range_from_per_partition_vocab_size(
    per_partition_vocab_size: int, rank: int, offset: int = 0
) -> Sequence[int]:
    index_f = rank * per_partition_vocab_size
    index_l = index_f + per_partition_vocab_size
    return index_f + offset, index_l + offset


def vocab_range_from_global_vocab_size(
    global_vocab_size: int, rank: int, world_size: int, offset: int = 0
) -> Sequence[int]:
    per_partition_vocab_size = divide(global_vocab_size, world_size)
    return vocab_range_from_per_partition_vocab_size(
        per_partition_vocab_size, rank, offset=offset
    )


@dataclass(slots=True)
class VocabParallelEmbeddingShardIndices:
    """Indices for a shard of a vocab parallel embedding."""

    padded_org_vocab_start_index: int
    padded_org_vocab_end_index: int
    padded_added_vocab_start_index: int
    padded_added_vocab_end_index: int

    org_vocab_start_index: int
    org_vocab_end_index: int
    added_vocab_start_index: int
    added_vocab_end_index: int

    @property
    def num_org_elements(self) -> int:
        return self.org_vocab_end_index - self.org_vocab_start_index

    @property
    def num_added_elements(self) -> int:
        return self.added_vocab_end_index - self.added_vocab_start_index

    @property
    def num_org_elements_padded(self) -> int:
        return self.padded_org_vocab_end_index - self.padded_org_vocab_start_index

    @property
    def num_added_elements_padded(self) -> int:
        return self.padded_added_vocab_end_index - self.padded_added_vocab_start_index

    @property
    def num_org_vocab_padding(self) -> int:
        return self.num_org_elements_padded - self.num_org_elements

    @property
    def num_added_vocab_padding(self) -> int:
        return self.num_added_elements_padded - self.num_added_elements

    @property
    def num_elements_padded(self) -> int:
        return self.num_org_elements_padded + self.num_added_elements_padded

    def __post_init__(self):
        # sanity checks
        assert self.padded_org_vocab_start_index <= self.padded_org_vocab_end_index
        assert self.padded_added_vocab_start_index <= self.padded_added_vocab_end_index

        assert self.org_vocab_start_index <= self.org_vocab_end_index
        assert self.added_vocab_start_index <= self.added_vocab_end_index

        assert self.org_vocab_start_index <= self.padded_org_vocab_start_index
        assert self.added_vocab_start_index <= self.padded_added_vocab_start_index
        assert self.org_vocab_end_index <= self.padded_org_vocab_end_index
        assert self.added_vocab_end_index <= self.padded_added_vocab_end_index

        assert self.num_org_elements <= self.num_org_elements_padded
        assert self.num_added_elements <= self.num_added_elements_padded


@torch.compile(dynamic=True, backend=current_platform.simple_compile_backend)
def get_masked_input_and_mask(
    input_: torch.Tensor,
    org_vocab_start_index: int,
    org_vocab_end_index: int,
    num_org_vocab_padding: int,
    added_vocab_start_index: int,
    added_vocab_end_index: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    # torch.compile will fuse all of the pointwise ops below
    # into a single kernel, making it very fast
    org_vocab_mask = (input_ >= org_vocab_start_index) & (input_ < org_vocab_end_index)
    added_vocab_mask = (input_ >= added_vocab_start_index) & (
        input_ < added_vocab_end_index
    )
    added_offset = (
        added_vocab_start_index
        - (org_vocab_end_index - org_vocab_start_index)
        - num_org_vocab_padding
    )
    valid_offset = (org_vocab_start_index * org_vocab_mask) + (
        added_offset * added_vocab_mask
    )
    vocab_mask = org_vocab_mask | added_vocab_mask
    input_ = vocab_mask * (input_ - valid_offset)
    return input_, ~vocab_mask


# --8<-- [start:vocab_parallel_embedding]
@PluggableLayer.register("vocab_parallel_embedding")
class VocabParallelEmbedding(PluggableLayer):
    """Embedding parallelized in the vocabulary dimension.

    Adapted from torch.nn.Embedding, note that we pad the vocabulary size to
    make sure it is divisible by the number of model parallel GPUs.

    In order to support various loading methods, we ensure that LoRA-added
    embeddings are always at the end of TP-sharded tensors. In other words,
    we shard base embeddings and LoRA embeddings separately (both padded),
    and place them in the same tensor.
    In this example, we will have the original vocab size = 1010,
    added vocab size = 16 and padding to 64. Therefore, the total
    vocab size with padding will be 1088 (because we first pad 1010 to
    1024, add 16, and then pad to 1088).
    Therefore, the tensor format looks like the following:
    TP1, rank 0 (no sharding):
                            |< --------BASE-------- >|< -BASE PADDING-- >|< -----LORA------ >|< -LORA PADDING-- >|
    corresponding token_id: |  0  |  1  | ... | 1009 |  -1  | ... |  -1  | 1010 | ... | 1025 |  -1  | ... |  -1  |
                     index: |  0  |  1  | ... | 1009 | 1010 | ... | 1023 | 1024 | ... | 1039 | 1040 | ... | 1087 |

    TP2, rank 0:
                            |< --------------------BASE--------------------- >|< -----LORA------ >|< -LORA PADDING- >|
    corresponding token_id: |  0  |  1  |  2  | ... | 497  | 498 | ...  | 511 | 1010 | ... | 1025 |  -1  | ... |  -1 |
                     index: |  0  |  1  |  2  | ... | 497  | 498 | ...  | 511 | 512  | ... | 527  |  528 | ... | 543 |
    TP2, rank 1:
                            |< -----------BASE----------- >|< -BASE PADDING- >|< -----------LORA PADDING----------- >|
    corresponding token_id: | 512 | 513 | 514 | ... | 1009 | -1  | ...  | -1  |  -1  | ... |  -1  | -1  | ... |   -1 |
                     index: |  0  |  1  |  2  | ... | 497  | 498 | ...  | 511 | 512  | ... | 527  | 528 | ... |  543 |

    Args:
        num_embeddings: vocabulary size.
        embedding_dim: size of hidden state.
        params_dtype: type of the parameters.
        org_num_embeddings: original vocabulary size (without LoRA).
        padding_size: padding size for the vocabulary.
        quant_config: quant config for the layer
        prefix: full name of the layer in the state dict
        disable_tp: If true, tensor parallelism will be disabled for this layer.
        reduce_results: Whether to all-reduce contributions from vocabulary shards.
        quant_method: Preselected quantization method for model-specific layers.
        parallel_group: Process group used to shard and reduce the embedding.

    """  # noqa: E501

    # --8<-- [end:vocab_parallel_embedding]

    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        params_dtype: torch.dtype | None = None,
        org_num_embeddings: int | None = None,
        padding_size: int = DEFAULT_VOCAB_PADDING_SIZE,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
        *,
        disable_tp: bool = False,
        reduce_results: bool = True,
        quant_method: QuantizeMethodBase | None = None,
        parallel_group: GroupCoordinator | None = None,
    ):
        super().__init__()

        self.use_vocab_group = False
        self.token_group: GroupCoordinator | None = None
        self.dp_group: GroupCoordinator | None = None
        self.pcp_tp_group: GroupCoordinator | None = None
        self.embed_dp_size: int = 1
        self.embed_max_tokens: int = 1
        self.lmhead_max_rows: int = 1
        self._embed_op_key: str | None = None

        vllm_config = get_current_vllm_config_or_none()
        pc = getattr(vllm_config, "parallel_config", None)
        group_sizes = getattr(pc, "tensor_parallel_group_sizes", None)
        resolved_org_vocab = org_num_embeddings or num_embeddings
        if (
            parallel_group is None
            and not disable_tp
            and vllm_config is not None
            and pc is not None
            and group_sizes
        ):
            vocab_group = _resolve_vocab_parallel_group(
                is_lm_head=isinstance(self, ParallelLMHead),
                org_vocab_size=resolved_org_vocab,
                prefix=prefix,
                config=vllm_config,
            )
            if (
                vocab_group is not None
                and vocab_group in group_sizes
                and peek_tp_group_for_parallel_group(vocab_group) is not None
            ):
                self.use_vocab_group = True
                parallel_group = get_tp_group(vocab_group)
                padding_size = lcm(padding_size, parallel_group.world_size)
                spec = vllm_config.speculative_config
                if (
                    quant_config is not None
                    or vllm_config.quant_config is not None
                    or (
                        spec is not None and spec.draft_lm_head_quantization is not None
                    )
                ):
                    # Keep packed output columns and draft GEMM tiles whole on
                    # every shard, including tied embeddings.
                    from vllm.model_executor.layers.quantization.online.lm_head import (
                        lm_head_padding_size,
                    )

                    padding_size = lcm(
                        padding_size, lm_head_padding_size(parallel_group.world_size)
                    )
                pcp_tp = pc.tensor_parallel_size * pc.prefill_context_parallel_size
                # A shared draft head can score more rows than the verifier
                # schedules. Only calls without a step capacity use this bound.
                decode_q = 1 + vllm_config.num_speculative_tokens
                self.lmhead_max_rows = max(
                    1, vllm_config.scheduler_config.max_num_seqs * decode_q
                )
                if vocab_group is ParallelGroup.EMBED_TOKENS:
                    if not reduce_results:
                        raise ValueError(
                            "tp.embed_tokens above tp_size requires "
                            "reduce_results=True."
                        )
                    self.token_group = get_token_group(vocab_group)
                    self.embed_dp_size = (
                        parallel_group.world_size // pcp_tp
                        if parallel_group.world_size > pcp_tp
                        else 1
                    )
                    cg_max = (
                        vllm_config.compilation_config.max_cudagraph_capture_size or 0
                    )
                    cg_sizes = vllm_config.compilation_config.cudagraph_capture_sizes
                    self.embed_max_tokens = max(
                        1,
                        vllm_config.scheduler_config.max_num_batched_tokens,
                        cg_max,
                        max(cg_sizes) if cg_sizes else 0,
                    )
                    global _EMBED_LAYER_COUNTER
                    self._embed_op_key = f"vocab_embed:{_EMBED_LAYER_COUNTER}"
                    _EMBED_LAYER_COUNTER += 1
                    _EMBED_LAYERS[self._embed_op_key] = weakref.ref(self)
                    lm_pg = peek_tp_group_for_parallel_group(ParallelGroup.LM_HEAD)
                    if (
                        lm_pg is not None
                        and lm_pg.world_size == parallel_group.world_size
                    ):
                        model = vllm_config.model_config
                        if model is not None and getattr(
                            model.hf_text_config, "tie_word_embeddings", False
                        ):
                            # Tied models can use this embedding directly for logits.
                            get_tp_group(ParallelGroup.LM_HEAD)
                        self.dp_group = get_dp_subgroup(ParallelGroup.LM_HEAD)
                        self.pcp_tp_group = get_pcp_tp_group()
                else:
                    self.dp_group = get_dp_subgroup(vocab_group)
                    self.pcp_tp_group = get_pcp_tp_group()

        # Keep the input dimensions.
        self.disable_tp = disable_tp
        self.parallel_group = parallel_group
        self.reduce_results = reduce_results
        if disable_tp:
            tp_rank, self.tp_size = 0, 1
        elif parallel_group is not None:
            tp_rank = parallel_group.rank_in_group
            self.tp_size = parallel_group.world_size
        else:
            tp_rank = get_tensor_model_parallel_rank()
            self.tp_size = get_tensor_model_parallel_world_size()
        self.tp_rank = tp_rank
        self.num_embeddings = num_embeddings
        self.padding_size = padding_size
        self.org_vocab_size = org_num_embeddings or num_embeddings
        self.num_added_embeddings = num_embeddings - self.org_vocab_size
        self.org_vocab_size_padded = pad_vocab_size(
            self.org_vocab_size, self.padding_size
        )
        self.num_embeddings_padded = pad_vocab_size(
            self.org_vocab_size_padded + self.num_added_embeddings, self.padding_size
        )
        assert self.org_vocab_size_padded <= self.num_embeddings_padded

        self.shard_indices = self._get_indices(
            self.num_embeddings_padded,
            self.org_vocab_size_padded,
            self.num_embeddings,
            self.org_vocab_size,
            tp_rank,
            self.tp_size,
        )
        self.embedding_dim = embedding_dim
        # Divide the weight matrix along the vocabulary dimension.
        self.num_embeddings_per_partition = divide(
            self.num_embeddings_padded, self.tp_size
        )

        # Quantization methods share the same weight factory as linear layers,
        # so setup standard linear metadata.
        self.input_size = self.input_size_per_partition = embedding_dim
        self.output_size = self.num_embeddings_padded
        self.output_size_per_partition = self.num_embeddings_per_partition
        self.output_partition_sizes = [self.output_size_per_partition]
        self.prefix = prefix

        # Avoid overriding a preselected model-specific method with generic
        # config-based dispatch.
        if quant_method is None and quant_config is not None:
            quant_method = resolve_quant_method(quant_config, self, prefix=prefix)
        if quant_method is None:
            quant_method = UnquantizedEmbeddingMethod()

        # If we are making an embedding layer, then our quantization linear
        # method must implement the embedding operation. If we are another
        # layer type like ParallelLMHead, this is not important.
        is_embedding_layer = not isinstance(self, ParallelLMHead)
        quant_method_implements_embedding = method_has_implemented_embedding(
            type(quant_method)
        )
        if is_embedding_layer and not quant_method_implements_embedding:
            raise NotImplementedError(
                f"The class {type(quant_method).__name__} must implement "
                "the 'embedding' method, see UnquantizedEmbeddingMethod."
            )

        self.quant_method: QuantizeMethodBase = quant_method
        if (
            current_platform.is_cpu()
            and isinstance(quant_method, UnquantizedEmbeddingMethod)
            and not hasattr(self, "process_weights_after_loading")
        ):
            self.process_weights_after_loading = self._finalize_cpu_embedding

        if params_dtype is None:
            params_dtype = torch.get_default_dtype()
        self.params_dtype = params_dtype
        assert (
            self.shard_indices.num_elements_padded == self.num_embeddings_per_partition
        )
        self.num_org_embeddings_per_partition = (
            self.shard_indices.org_vocab_end_index
            - self.shard_indices.org_vocab_start_index
        )
        self.num_added_embeddings_per_partition = (
            self.shard_indices.added_vocab_end_index
            - self.shard_indices.added_vocab_start_index
        )

        # The fused kernel masks, shifts and gathers in one pass; it assumes a
        # plain row-major shard, so it only applies to unquantized weights.
        self.use_fused_embedding = (
            self.tp_size > 1
            and current_platform.is_cuda()
            and isinstance(quant_method, UnquantizedEmbeddingMethod)
        )

        self.quant_method.create_weights(
            self,
            self.input_size_per_partition,
            self.output_partition_sizes,
            self.input_size,
            self.output_size,
            params_dtype=params_dtype,
            weight_loader=self.weight_loader,
        )
        self.update_param_tp_status()

    def _finalize_cpu_embedding(self) -> None:
        if current_platform.is_cpu() and isinstance(
            self.quant_method, UnquantizedEmbeddingMethod
        ):
            # Lookup needs no GEMM pack. Finalize the head after all weights load:
            # a tied head may have no checkpoint entry of its own during reload.
            self.cpu_linear = None
            if isinstance(self, ParallelLMHead):
                dispatch_cpu_unquantized_gemm(self, remove_weight=False)

    def update_param_tp_status(self):
        for param in self.parameters():
            if isinstance(param, BasevLLMParameter):
                param.tp_rank = self.tp_rank
                param.tp_size = self.tp_size

    @classmethod
    def _get_indices(
        cls,
        vocab_size_padded: int,
        org_vocab_size_padded: int,
        vocab_size: int,
        org_vocab_size: int,
        tp_rank: int,
        tp_size: int,
    ) -> VocabParallelEmbeddingShardIndices:
        """Get start and end indices for vocab parallel embedding, following the
        layout outlined in the class docstring, based on the given tp_rank and
        tp_size."""
        num_added_embeddings_padded = vocab_size_padded - org_vocab_size_padded
        padded_org_vocab_start_index, padded_org_vocab_end_index = (
            vocab_range_from_global_vocab_size(org_vocab_size_padded, tp_rank, tp_size)
        )
        padded_added_vocab_start_index, padded_added_vocab_end_index = (
            vocab_range_from_global_vocab_size(
                num_added_embeddings_padded, tp_rank, tp_size, offset=org_vocab_size
            )
        )
        # remove padding
        org_vocab_start_index = min(padded_org_vocab_start_index, org_vocab_size)
        org_vocab_end_index = min(padded_org_vocab_end_index, org_vocab_size)
        added_vocab_start_index = min(padded_added_vocab_start_index, vocab_size)
        added_vocab_end_index = min(padded_added_vocab_end_index, vocab_size)
        return VocabParallelEmbeddingShardIndices(
            padded_org_vocab_start_index,
            padded_org_vocab_end_index,
            padded_added_vocab_start_index,
            padded_added_vocab_end_index,
            org_vocab_start_index,
            org_vocab_end_index,
            added_vocab_start_index,
            added_vocab_end_index,
        )

    def get_sharded_to_full_mapping(self) -> list[int] | None:
        """Get a mapping that can be used to reindex the gathered
        logits for sampling.

        During sampling, we gather logits from all ranks. The relationship
        of index->token_id will follow the same format as outlined in the class
        docstring. However, after the gather, we want to reindex the final
        logits tensor to map index->token_id one-to-one (the index is always
        equal the token_id it corresponds to). The indices returned by this
        method allow us to do that.
        """
        if self.tp_size < 2:
            return None

        base_embeddings: list[int] = []
        added_embeddings: list[int] = []
        padding: list[int] = []
        for tp_rank in range(self.tp_size):
            shard_indices = self._get_indices(
                self.num_embeddings_padded,
                self.org_vocab_size_padded,
                self.num_embeddings,
                self.org_vocab_size,
                tp_rank,
                self.tp_size,
            )
            range_start = self.num_embeddings_per_partition * tp_rank
            range_end = self.num_embeddings_per_partition * (tp_rank + 1)
            base_embeddings.extend(
                range(range_start, range_start + shard_indices.num_org_elements)
            )
            padding.extend(
                range(
                    range_start + shard_indices.num_org_elements,
                    range_start + shard_indices.num_org_elements_padded,
                )
            )
            added_embeddings.extend(
                range(
                    range_start + shard_indices.num_org_elements_padded,
                    range_start
                    + shard_indices.num_org_elements_padded
                    + shard_indices.num_added_elements,
                )
            )
            padding.extend(
                range(
                    range_start
                    + shard_indices.num_org_elements_padded
                    + shard_indices.num_added_elements,
                    range_start
                    + shard_indices.num_org_elements_padded
                    + shard_indices.num_added_elements_padded,
                )
            )
            assert (
                range_start
                + shard_indices.num_org_elements_padded
                + shard_indices.num_added_elements_padded
                == range_end
            )
        ret = base_embeddings + added_embeddings + padding
        assert len(ret) == self.num_embeddings_padded
        return ret

    def weight_loader(self, param: Parameter, loaded_weight: torch.Tensor):
        output_dim = getattr(param, "output_dim", None)
        packed_dim = getattr(param, "packed_dim", None)

        # Parameters without an output dimension are copied onto all GPUs.
        if output_dim is None:
            if (
                loaded_weight.ndim == 0
                and param.data.ndim == 1
                and param.data.numel() == 1
            ):
                loaded_weight = loaded_weight.reshape(1)
            assert param.data.shape == loaded_weight.shape
            copy_weight_(param.data, loaded_weight)
            return

        # Shard indexes for loading the weight
        start_idx = self.shard_indices.org_vocab_start_index
        shard_size = self.shard_indices.org_vocab_end_index - start_idx

        # If param packed on the same dim we are sharding on, then
        # need to adjust offsets of loaded weight by pack_factor.
        if packed_dim is not None and packed_dim == output_dim:
            packed_factor = (
                param.packed_factor
                if isinstance(param, BasevLLMParameter)
                else param.pack_factor
            )
            assert (
                loaded_weight.shape[output_dim] == self.org_vocab_size // packed_factor
            )
            start_idx = start_idx // packed_factor
            shard_size = shard_size // packed_factor
        else:
            assert loaded_weight.shape[output_dim] == self.org_vocab_size

        # Copy the data. Select chunk corresponding to current shard.
        loaded_weight = loaded_weight.narrow(output_dim, start_idx, shard_size)
        # AWQ and GPTQ can store the vocabulary along the last dimension.
        copy_weight_(param.data.narrow(output_dim, 0, shard_size), loaded_weight)
        padding = param.shape[output_dim] - shard_size
        if padding:
            param.data.narrow(output_dim, shard_size, padding).zero_()

    def forward(self, input_):
        """Look up IDs, optionally reducing contributions from vocabulary shards."""
        if self.token_group is not None:
            assert self._embed_op_key is not None
            flat_input = input_ if input_.ndim == 1 else input_.reshape(-1)
            output = torch.ops.vllm.embed_across_ranks(flat_input, self._embed_op_key)
            if input_.ndim != 1:
                output = output.view(*input_.shape, self.embedding_dim)
            return output
        if self.tp_size == 1:
            return self.quant_method.embedding(self, input_.long())

        output_parallel, output_dtype = self.embed_shard(input_)
        if self.reduce_results:
            output_parallel = (
                self.parallel_group.all_reduce(output_parallel)
                if self.parallel_group is not None
                else tensor_model_parallel_all_reduce(output_parallel)
            )
        return output_parallel.view(output_dtype)

    def embed_shard(self, input_: torch.Tensor) -> tuple[torch.Tensor, torch.dtype]:
        """This rank's vocabulary shard's contributions to the embeddings of
        `input_`, which sum across the shards, and their dtype."""
        if self.use_fused_embedding:
            output_parallel = ops.vocab_parallel_embedding(
                input_ if input_.ndim == 1 else input_.reshape(-1),
                self.weight,
                self.shard_indices.org_vocab_start_index,
                self.shard_indices.org_vocab_end_index,
                self.shard_indices.num_org_vocab_padding,
                self.shard_indices.added_vocab_start_index,
                self.shard_indices.added_vocab_end_index,
            )
            if input_.ndim != 1:
                output_parallel = output_parallel.view(
                    *input_.shape, self.embedding_dim
                )
        else:
            masked_input, input_mask = get_masked_input_and_mask(
                input_,
                self.shard_indices.org_vocab_start_index,
                self.shard_indices.org_vocab_end_index,
                self.shard_indices.num_org_vocab_padding,
                self.shard_indices.added_vocab_start_index,
                self.shard_indices.added_vocab_end_index,
            )
            output_parallel = self.quant_method.embedding(self, masked_input.long())

        output_dtype = output_parallel.dtype
        if is_fp8(output_dtype):
            # Each vocab token has one owner, so FP8 bytes can use int8 SUM.
            output_parallel = output_parallel.view(torch.int8)
        if not self.use_fused_embedding:
            output_parallel.masked_fill_(input_mask.unsqueeze(-1), 0)
        return output_parallel, output_dtype

    def extra_repr(self) -> str:
        s = f"num_embeddings={self.num_embeddings}"
        s += f", num_embeddings_per_partition={self.num_embeddings_per_partition}"
        s += f", embedding_dim={self.embedding_dim}"
        s += f", org_vocab_size={self.org_vocab_size}"
        s += f", num_embeddings_padded={self.num_embeddings_padded}"
        s += f", tp_size={self.tp_size}"
        return s


def _embed_across_ranks(flat_input: torch.Tensor, layer_key: str) -> torch.Tensor:
    """Embed `flat_input` with vocabulary sharded over `PCP` and `FG_DP` peers."""
    layer_ref = _EMBED_LAYERS.get(layer_key)
    layer = layer_ref() if layer_ref is not None else None
    if layer is None:
        raise RuntimeError(f"Embedding layer {layer_key} is no longer live.")
    assert layer.token_group is not None
    assert layer.parallel_group is not None

    num_tokens = flat_input.shape[0]
    capacity = _step_embedding_capacity.get()
    graph = False
    if is_forward_context_available():
        fc = get_forward_context()
        graph = fc.cudagraph_runtime_mode != CUDAGraphMode.NONE
        if layer.embed_dp_size > 1 and not graph and fc.dp_metadata is not None:
            dp_rank = get_dp_group().rank_in_group
            _, capacity = fc.dp_metadata.token_counts(dp_rank, layer.embed_dp_size)
        elif fc.batch_descriptor is not None:
            # Multimodal lookups can be shorter than the common graph or PCP
            # bucket. Use the agreed bucket even on a rank with no text IDs.
            capacity = fc.batch_descriptor.num_tokens
    if capacity is None:
        # A standalone lookup has no per-step DP agreement.
        capacity = layer.embed_max_tokens if layer.embed_dp_size > 1 else num_tokens
    exchange_tokens = max(1, capacity)
    if num_tokens > exchange_tokens:
        raise ValueError(
            f"Embedding token count ({num_tokens}) exceeds exchange capacity "
            f"({exchange_tokens})."
        )

    padded = (
        F.pad(flat_input, (0, exchange_tokens - num_tokens))
        if num_tokens < exchange_tokens
        else flat_input
    )
    gathered_ids = layer.token_group.all_gather(padded, dim=0)
    output_parallel, output_dtype = layer.embed_shard(gathered_ids)
    local = reduce_embedding(
        output_parallel,
        num_tokens,
        layer.token_group,
        layer.parallel_group,
        get_tp_group(),
        graph=graph,
    )
    return local.view(output_dtype)


def _embed_across_ranks_fake(flat_input: torch.Tensor, layer_key: str) -> torch.Tensor:
    layer_ref = _EMBED_LAYERS.get(layer_key)
    layer = layer_ref() if layer_ref is not None else None
    if layer is None:
        raise RuntimeError(f"Embedding layer {layer_key} is no longer live.")
    return torch.empty(
        (flat_input.shape[0], layer.embedding_dim),
        dtype=layer.params_dtype,
        device=flat_input.device,
    )


direct_register_custom_op(
    op_name="embed_across_ranks",
    op_func=_embed_across_ranks,
    fake_impl=_embed_across_ranks_fake,
)


# --8<-- [start:parallel_lm_head]
@PluggableLayer.register("parallel_lm_head")
class ParallelLMHead(VocabParallelEmbedding):
    """Parallelized LM head.

    Output logits weight matrices used in the Sampler. The weight and bias
    tensors are padded to make sure they are divisible by the number of
    model parallel GPUs.

    Args:
        num_embeddings: vocabulary size.
        embedding_dim: size of hidden state.
        bias: whether to use bias.
        params_dtype: type of the parameters.
        org_num_embeddings: original vocabulary size (without LoRA).
        padding_size: padding size for the vocabulary.
        disable_tp: If true, tensor parallelism will be disabled for this layer.

    """

    # --8<-- [end:parallel_lm_head]

    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        bias: bool = False,
        params_dtype: torch.dtype | None = None,
        org_num_embeddings: int | None = None,
        padding_size: int = DEFAULT_VOCAB_PADDING_SIZE,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
        *,
        disable_tp: bool = False,
        quant_method: QuantizeMethodBase | None = None,
    ):
        self.has_bias = bias
        super().__init__(
            num_embeddings,
            embedding_dim,
            params_dtype,
            org_num_embeddings,
            padding_size,
            quant_config,
            prefix,
            disable_tp=disable_tp,
            quant_method=quant_method,
        )
        self.quant_config = quant_config
        if bias:
            self._register_bias()
        else:
            self.register_parameter("bias", None)

    def _register_bias(self):
        data = torch.empty(self.num_embeddings_per_partition, dtype=self.params_dtype)
        self.bias = Parameter(data, requires_grad=False)
        weight_attrs = dict(output_dim=0, weight_loader=self.weight_loader)
        set_weight_attrs(weight=self.bias, weight_attrs=weight_attrs)

    def tie_weights(self, embed_tokens: VocabParallelEmbedding):
        """Tie the weights with word embeddings."""
        dedicated = getattr(self, "use_vocab_group", False) or getattr(
            embed_tokens, "use_vocab_group", False
        )
        if (
            self.tp_rank != embed_tokens.tp_rank
            or self.tp_size != embed_tokens.tp_size
            or (dedicated and self.shard_indices != embed_tokens.shard_indices)
        ):
            raise ValueError(
                "Cannot tie weights across mismatched vocabulary shards: "
                f"lm_head=({self.tp_rank}/{self.tp_size}), "
                f"embed_tokens=({embed_tokens.tp_rank}/{embed_tokens.tp_size})."
            )
        return self.quant_method.tie_weights(self, embed_tokens)

    def forward(self, input_):
        del input_
        raise RuntimeError("LMHead's weights should be used in the sampler.")
