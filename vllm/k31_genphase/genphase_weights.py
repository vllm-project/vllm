"""Conversion from K31 hybrid vLLM NVFP4 folded weights to GenPhase."""
import functools

import torch

from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import async_tensor_h2d


def weights(src, gate, kw=512):
    e, n, kbytes = src.shape
    if src.dtype == torch.int8:
        src = src.view(torch.uint8)
    if src.dtype != torch.uint8 or not src.is_contiguous():
        raise ValueError("contiguous packed NVFP4 bytes required")
    if gate:
        # gate8/up8/gate8/up8 -> gate16/up16
        src = src.view(e, n // 32, 2, 2, 8, kbytes).transpose(2, 3).reshape(e, n, kbytes)
    if kw == 0:
        return src
    if kw not in (256, 512) or n % 256 or (kbytes * 2) % kw:
        raise ValueError("invalid 2D weight tile")
    return (src.view(e, n // 256, 256, -1, kw // 2).transpose(2, 3)
            .contiguous().view(e, n, kbytes))


def scales(codes, gate):
    """vLLM mode-2 exact E4 pairs, with UTCCP row order already applied."""
    e, n, k64 = codes.shape
    if codes.dtype != torch.uint8 or codes.stride(1) != 1 or n % 128:
        raise ValueError("expected MN-major compressed E4 scale words")
    blocks = codes.transpose(1, 2).reshape(e, k64, n // 128, 2, 2, 32)
    if gate:
        # vLLM stores 64*q + 32*half, GenPhase expects 64*half + 32*q.
        blocks = blocks.transpose(3, 4)
    return blocks.transpose(1, 2).contiguous().view(e, -1)


@torch.no_grad()
def convert(layer, *, kw):
    """Run once after loading and before graph capture with static placement."""
    local = layer.num_local_experts
    if local not in (14, 19, 28) or (layer.hidden_size, layer.intermediate_size) != (3584, 3072):
        raise ValueError("expected K31 EP64, EP48 or EP32 physical slots")
    if layer.x_static_scale != 1 or not torch.all(layer.w2_input_scale == 1):
        raise ValueError("GenPhase requires unit input scales")
    out = {}
    for key, gate, dst, n, k in [('w13', True, 'fc1', 6144, 3584),
                                 ('w2', False, 'fc2', 3584, 3072)]:
        w, sf = layer._k31_fold_weights(key, True)
        alpha = getattr(layer, key + '_weight_scale_2')
        if key == 'w13':
            # One row each for w1 and w3. The kernel takes one scale per expert.
            if alpha.ndim != 2 or alpha.shape[0] != 2 or not torch.equal(alpha[0], alpha[1]):
                raise ValueError("expected equal w1 and w3 scales")
            alpha = alpha[0]
        if w.shape != (local, n, k//2) or sf.shape != (local, n, k//64):
            raise ValueError("invalid expert dimensions")
        if alpha.dtype != torch.float32 or alpha.shape != (local,):
            raise ValueError("expected one FP32 alpha per expert")
        out[dst + '_weight'] = weights(w, gate, kw)
        out[dst + '_weight_sf'] = scales(sf, gate)
        out[dst + '_alpha'] = alpha.detach()
    out['fc1_norm_const'] = torch.ones_like(out['fc1_alpha'])
    return out


@triton.jit(do_not_specialize=["num_chunks"])
def _refill_kernel(
    dst, src, slots, order, num_chunks, WORDS: tl.constexpr, BLOCK: tl.constexpr
):
    """dst[slot, i] = src[slot, order[i]] in chunks of WORDS int64."""
    base = tl.load(slots + tl.program_id(0)).to(tl.int64) * num_chunks * WORDS
    i = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = i < num_chunks
    j = tl.load(order + i, mask=mask, other=0)
    word = tl.arange(0, WORDS)[None, :]
    v = tl.load(src + base + j[:, None] * WORDS + word, mask=mask[:, None])
    tl.store(dst + base + i[:, None] * WORDS + word, v, mask=mask[:, None])


@functools.cache
def _chunk_order(n, k, gate, kw, scale, device):
    """Source chunk of every chunk of one expert in `weights` (one row of a tile) or
    `scales` (32 rows of one column)."""
    if scale:
        ids = torch.arange(k // 64 * n // 32, device=device, dtype=torch.int32)
        ids = ids.view(k // 64, n // 128, 2, 2)
        if gate:
            ids = ids.transpose(2, 3)
        return ids.transpose(0, 1).flatten().contiguous()
    ids = torch.arange(n * k // kw, device=device, dtype=torch.int32)
    ids = ids.view(n // 32, 2, 2, 8, k // kw)
    if gate:
        ids = ids.transpose(1, 2)
    return ids.reshape(n // 256, 256, k // kw).transpose(1, 2).flatten().contiguous()


@torch.no_grad()
def refill(layer, out, kw, slots):
    """Bring the rows `slots` of `out = convert(layer)` in line with the layer's moved
    weights, in place. The alphas are views of the layer's own."""
    if not slots:
        return
    index = async_tensor_h2d(slots, out['fc1_alpha'].device, torch.int32)
    for key, gate, dst, n, k in [('w13', True, 'fc1', 6144, 3584),
                                 ('w2', False, 'fc2', 3584, 3072)]:
        pairs = zip(layer._k31_fold_weights(key, True), ('_weight', '_weight_sf'))
        for src, name in pairs:
            scale = name == '_weight_sf'
            order = _chunk_order(n, k, gate, kw, scale, src.device)
            words = 4 if scale else kw // 16
            block = 64 if scale else 256
            _refill_kernel[(len(slots), triton.cdiv(order.numel(), block))](
                out[dst + name].view(torch.int64),
                (src.transpose(1, 2) if scale else src).view(torch.int64),
                index, order, order.numel(), WORDS=words, BLOCK=block)
