# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""When a DeepSeek-V4.1 decoder layer gets the gfx942 large-step MoE block
(`largestep.moe.LargeStepHook`): the layer has a mono decode layer (so
`--monokernel` is on and the gfx942 weight copies `mono942` exist), the GPU
is gfx942 with 304 CUs (MI300X and MI325X, the parts it is measured on: the
stage kernels launch one CTA a CU), the model runs in bf16, TP is 4 or 8, and
VLLM_BATCH_INVARIANT is off, and
the layer has the shapes the kernels are built for (`largestep.shapes`: 384
experts, top 6, hidden 5120). The block then
takes the decode steps the mono decode layer is too small for
(`largestep.moe.MIN_ROWS` to `MAX_ROWS` rows)."""

from vllm.distributed import get_tensor_model_parallel_world_size
from vllm.logger import init_logger

logger = init_logger(__name__)

# Layers that took the block in this process, for the startup line.
_built = 0


def build(layer):
    import torch

    from vllm.platforms import current_platform
    from vllm.platforms.rocm import get_cdna_version

    if get_cdna_version() != 3:
        return None
    import vllm.envs as envs

    # The block quantizes activations to MXFP8 for steps of 43 to 384 rows
    # only, so a request's numerics would depend on the batch it lands in.
    if envs.VLLM_BATCH_INVARIANT:
        return None
    from vllm.models.deepseek_v41.amd.largestep.moe_ug import BLOCKS

    cus = current_platform.num_compute_units(torch.accelerator.current_device_index())
    if cus != BLOCKS:
        logger.info_once(
            "DSv4.1 gfx942 large-step MoE off: %d CUs, built for %d", cus, BLOCKS
        )
        return None
    # The quantization kernels read the activations as bf16 bits.
    if layer.attn_norm.weight.dtype != torch.bfloat16:
        return None
    tp = get_tensor_model_parallel_world_size()
    ffn = getattr(layer, "ffn", None)
    if tp not in (4, 8) or ffn is None or ffn.shared_experts is None:
        return None
    from vllm.models.deepseek_v41.amd.largestep import moe as lsmoe
    from vllm.models.deepseek_v41.amd.largestep import shapes

    # The kernels are built for these shapes only. Another model with 384
    # experts but another top-k or hidden width must not take the path.
    if (
        getattr(ffn, "n_routed_experts", 0) != shapes.EXPERTS
        or getattr(ffn, "n_activated_experts", 0) != shapes.TOPK
        or getattr(ffn, "hidden_size", 0) != shapes.HIDDEN
    ):
        return None
    experts = getattr(ffn.experts, "routed_experts", None)
    if getattr(experts, "mono942", None) is None:
        return None
    hook = lsmoe.LargeStepHook(layer, ffn, tp, layer.attn_norm.weight.device)
    # Count the layers that take the block, so the startup line answers "which
    # layers run it" and not only "the deployment qualifies". A layer can be
    # declined here for its shapes, for its attention metadata or for its
    # weights, and without the count a serving run cannot be read for whether
    # the block covered the whole model.
    global _built
    _built += 1
    logger.info_once(
        "DSv4.1 gfx942 large-step MoE on (decode steps of %d to %d rows)",
        lsmoe.MIN_ROWS,
        lsmoe.MAX_ROWS,
    )
    return hook


def report_coverage(model) -> None:
    """One line with how many of the model's decoder layers took the block.

    Called once after the weights are loaded. The startup line above says the
    deployment qualifies, which is a different question: a layer can be
    declined for its shapes, its attention metadata or its weights, and a
    serving run then has some layers on the block and some on vLLM's MoE. A log
    that gives only the first answer cannot be read for the second, and that
    cost a measurement round on 3 Dec.
    """
    if _built:
        # The total counts the MTP layers too: this checkpoint has 40 backbone
        # layers plus 3 MTP, and the block is built on the backbone only, so a
        # count of 40 is full coverage and not a partial one. Say which total
        # it is against so the line cannot be misread either way.
        # The caller passes a decoder layer, which has no `.config`, so read the
        # HF config from the running vLLM config instead. Reading
        # `getattr(model.config, ...)` did not guard against that: the
        # attribute read happens before getattr is reached, and the
        # AttributeError killed engine startup once the block actually built.
        cfg = getattr(model, "config", None)
        if cfg is None:
            from vllm.config import get_current_vllm_config_or_none

            vc = get_current_vllm_config_or_none()
            cfg = vc.model_config.hf_config if vc is not None else None
        # num_hidden_layers already counts the MTP layers: model.py builds every
        # layer with make_layers(config.num_hidden_layers) and marks a layer as a
        # draft when its index reaches that number, so there is no separate total
        # to subtract from.
        # Subtracting num_nextn_predict_layers produced "covers 40 of 37": a
        # numerator above its own denominator. The label also called the whole
        # model "backbone" when the block had been built on every layer,
        # drafts included.
        total = getattr(cfg, "num_hidden_layers", 0)
        # Print on the last layer, when the count is final. logger.info_once keys
        # on the call site, so it did not stop this function printing once per
        # layer: 40 lines in a startup log instead of one.
        if total and _built == total:
            logger.info(
                "DSv4.1 gfx942 large-step MoE covers all %d decoder layers "
                "(the block took every layer, drafts included)",
                _built,
            )
        elif total and _built > total:
            logger.warning(
                "DSv4.1 gfx942 large-step MoE built on %d layers, more than the "
                "%d in the config: the counter is counting something else",
                _built,
                total,
            )
