# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch

SITES = (76, 80, 88, 92)


def eligible_rows(q, rows):
    return q in (6, 8) and 0 < rows <= 16 * q and rows % q == 0


def selected(rt, check_topology):
    """Prefix-only auxiliary consumers. Layer 84 writes a block and stays stock."""
    if (
        rt.q not in (6, 8)
        or rt.tp != 8
        or rt.dcp != 8
        or len(rt.layers) != 93
        or any(layer.layer_idx != i for i, layer in enumerate(rt.layers))
        or rt.backbone.start_layer != 0
        or rt.backbone.end_layer != 93
        or rt.backbone.num_attn_res_blocks != 8
        or not rt.backbone.use_attn_res
        or rt.backbone._aux_attn_res_stream
        or not hasattr(torch.ops._C, "kimi_k3_attn_res_snapshot")
        or not hasattr(torch.ops._C, "kimi_k3_attn_res")
        or not check_topology(rt, (6,))
        or torch.cuda.get_device_properties(rt.device).multi_processor_count != 152
    ):
        return ()
    return tuple(
        i
        for i in SITES
        if i in rt.aux_layers
        and rt.layers[i].use_attn_res
        and not rt.layers[i].is_block_write_layer
        and rt.layers[i].prev_valid_blocks == (i + 11) // 12
    )


def tap(layer, delta, blocks, prefix, quant):
    """A fallback must happen before the in-place prefix update, never after it."""
    if delta is None or blocks is None or prefix is None:
        return None
    if len(prefix.shape) != 2 or not layer.use_attn_res:
        return None
    site = layer.layer_idx
    n = layer.prev_valid_blocks
    if site not in SITES or n != (site + 11) // 12 or layer.is_block_write_layer:
        return None
    m = prefix.shape[0]
    rms = layer.self_attention_res_norm
    qk = layer.self_attention_res_proj.weight.squeeze(0)
    norm = layer.input_layernorm
    if (
        not (eligible_rows(6, m) or eligible_rows(8, m))
        or prefix.shape != (m, 7168)
        or delta.shape != prefix.shape
        or blocks.shape != (m, 8, 7168)
        or any(w.shape != (7168,) for w in (rms.weight, qk, norm.weight))
        or any(
            t.dtype != torch.bfloat16
            or not t.is_contiguous()
            or not t.is_cuda
            or t.device != prefix.device
            or t.data_ptr() % 16
            for t in (prefix, delta, blocks, rms.weight, qk, norm.weight)
        )
    ):
        return None
    readers = (delta, blocks, rms.weight, qk, norm.weight)
    # The output allocations are fresh. A view into prefix would invalidate
    # the kernel's restrict contract even with different starting addresses.
    p = prefix.data_ptr()
    end = p + 2 * prefix.numel()
    if any(t.data_ptr() < end and t.data_ptr() + 2 * t.numel() > p for t in readers):
        return None
    eps, out_eps = rms.variance_epsilon, norm.variance_epsilon
    if quant:
        from vllm.models.kimi_k3.nvidia.ops import k31_attnres_q as kq

        if not kq.supported(prefix, delta, blocks, n, -1) or not kq.ready(
            n, True, -1, False, eps, out_eps, prefix.device
        ):
            return None
        from vllm.model_executor.layers.fusion.quant_activation import (
            QuantizedActivation,
            get_input_quant_key,
        )

        from vllm.model_executor.layers.quantization.utils.quant_utils import (
            kMxfp8Dynamic,
        )

        key = get_input_quant_key(layer.self_attn.in_proj_qkvgfab)
        if key != kMxfp8Dynamic:
            return None
    # Nonaliasing storage allocated within the same capture as the baseline add.
    saved = torch.empty_like(prefix)
    out = torch.empty_like(prefix, dtype=torch.uint8 if quant else torch.bfloat16)
    sf = torch.empty(128 * 224 if quant else 0, dtype=torch.uint8, device=prefix.device)
    torch.ops._C.kimi_k3_attn_res_snapshot(
        prefix,
        delta,
        blocks,
        rms.weight,
        qk,
        norm.weight,
        out,
        sf,
        saved,
        site,
        n,
        quant,
        eps,
        out_eps,
    )
    if not quant:
        return saved, out, None
    qa = QuantizedActivation(
        data=out.view(torch.float8_e4m3fn),
        scale=sf,
        orig_dtype=prefix.dtype,
        orig_shape=prefix.shape,
        quant_key=key,
    )
    return saved, prefix, qa
