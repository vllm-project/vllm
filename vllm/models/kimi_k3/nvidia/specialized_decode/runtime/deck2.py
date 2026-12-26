# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DEC-K2 (opt-in, R2d decode pools only: needs K31_MKDEP_TP4 + K31_MKDEP_R2D=1): R2d's node exchanges fused into the
KDA layer's two AttnRes calls.

  K31_DECK2_R2DX=1     both halves below; "pub" / "mbx" one half (A/B); "pubc" / "1c": the PUB half with the
                       counter wait instead of the Lamport mailbox (MEASURED slower: 1130-042247, notes s1b).
  pre  (PUB): the pre-attention AttnRes (ops/k31_attnres_x.attn_res_pub) writes its MXFP8 codes + scales straight into
       every node member's shard-GEMM operand (row member * S + i; peer stores, one release.sys arrival per row on
       every member's counter); R2dKda waits on its counter (node_x WaitArrivals, 1 CTA) and runs the shard GEMM on
       the operand. Replaces PublishRows (BF16, 14336 B/row over NVLink) + GatherQuantRows (poll + quantize) with
       7392 B/row and one kernel less. Codes bitwise today's (the same quantizer arithmetic; -0.0 -> +0.0 first).
  post (MBX): R2dKda stops after ScatterRowsToOwner; the post-attention AttnRes (attn_res_mbx) polls the reduce
       mailbox itself (GatherSum's FP32 member-order sum, one BF16 rounding) and re-arms it. Bitwise.
Every served variant (num_blocks, delta / block write, rows) is checked once at build against the stock chain on
real layer weights (collective: every member runs the same sequence); any mismatch on any member turns it off.

Operand reuse: member m peer-stores layer i's codes into member q's slot only after m has the reduce-scatter partials
of the previous R2d layer from q, which q sends after its shard GEMM of that layer completed; so a slot is never
rewritten under a GEMM still reading it (the parity slots of node_tp are kept anyway).
"""

import os

import torch
import torch.distributed as dist

from vllm.logger import init_logger

logger = init_logger(__name__)

MODE = os.environ.get("K31_DECK2_R2DX", "0")
PUB = MODE in ("1", "pub", "1c", "pubc")
PUBC = MODE in ("1c", "pubc")  # counter variant (direct operand stores + release.sys arrivals + WaitArrivals)
MBX = MODE in ("1", "mbx", "1c")
ON = PUB or MBX
H = 7168
SFC = H // 32

_X: list = []


def xchg():
    return _X[0] if _X else None


class Xchg:
    """The PUB operands (codes [slots, P*cap, H], per-row-count scale regions, counters) and the build check."""

    def __init__(self, node, sizes, device):
        import torch.distributed._symmetric_memory as symm_mem

        from ..cutedsl.common import node_x
        from ..symm import peer_rendezvous

        p = node.p
        assert p == 4, p
        self.node, self.p, self.member, self.device = node, p, node.member, device
        self.slots = node.x.slots
        self.sizes = sorted(set(sizes))
        self.cap = max(self.sizes)
        self.pub_on, self.mbx_on = PUB, MBX
        self.codes = symm_mem.empty((self.slots, p * self.cap, H), dtype=torch.uint8, device=device)
        hc = peer_rendezvous(self.codes, node.group)
        self.off, o = {}, 0
        for s in self.sizes:
            self.off[s] = o
            o += ((p * s + 127) // 128) * 128 * SFC
        self.sf_bytes = o
        self.sf = symm_mem.empty((self.slots, o), dtype=torch.uint8, device=device)
        hs = peer_rendezvous(self.sf, node.group)
        self.cnt = symm_mem.empty((self.slots * 4,), dtype=torch.int32, device=device)
        hk = peer_rendezvous(self.cnt, node.group)
        self.codes.zero_()
        self.sf.zero_()  # the scale regions' padding rows stay zero (the stock quantizer's)
        self.cnt.zero_()
        self.expected = torch.zeros(self.slots * 4, dtype=torch.int32, device=device)
        cs, ss = self.codes[0].numel(), self.sf[0].numel()
        self.pub = {}
        for q in range(self.slots):
            for s in self.sizes:
                t = [int(b) + q * cs for b in hc.buffer_ptrs]
                t += [int(b) + q * ss + self.off[s] for b in hs.buffer_ptrs]
                t += [int(b) + q * 16 for b in hk.buffer_ptrs]
                self.pub[(q, s)] = torch.tensor(t, dtype=torch.int64, device=device)
        self.c_wait = node_x.compile_wait(torch.device(device).index)
        self.lbox = None
        if PUB and not PUBC:  # Lamport codes mailbox (PUBL): [slots, P*cap, 7392] bytes, sentinel 0xFFFFFFFF
            from ..cutedsl.common import node_xl

            self.lbox = symm_mem.empty((self.slots, p * self.cap, node_xl.ROW), dtype=torch.uint8, device=device)
            hl = peer_rendezvous(self.lbox, node.group)
            self.lbox.fill_(0xFF)
            ls = self.lbox[0].numel()
            self.lpub = {q: torch.tensor([int(b) + q * ls for b in hl.buffer_ptrs], dtype=torch.int64, device=device)
                         for q in range(self.slots)}
            self.c_gc = node_xl.compile_gather_codes(torch.device(device).index, self.cap)
        torch.accelerator.synchronize(device)
        dist.barrier(group=node.group)
        logger.info("K31_DECK2_R2DX=%s: member %d of %d, rows %s, operand %.1f MB + scales %.1f MB per slot x %d",
                    MODE, self.member, p, self.sizes, cs / 1e6, ss / 1e6, self.slots)

    # ------------------------------------------------------------------------------------------------ PUB
    def operand(self, slot, s):
        """(codes float8 [P*s, H], flat swizzled scales of P*s rows) of this member's slot."""
        m = self.p * s
        sf = self.sf[slot][self.off[s]: self.off[s] + ((m + 127) // 128) * 128 * SFC]
        return self.codes[slot][:m].view(torch.float8_e4m3fn), sf

    def fetch(self, slot, s):
        """The shard-GEMM operand (codes, scales) of this member's slot once every member's rows have landed."""
        if self.lbox is None:
            self.wait(slot, s)
        else:
            import cuda.bindings.driver as _cuda
            from cutlass import Int32

            from vllm.models.common.ops.moe_tail_fusion.primitives import to_cute_dynamic

            from ..cutedsl.common.node_x import _view

            codes, sf = self.operand(slot, s)
            stream = _cuda.CUstream(torch.cuda.current_stream(self.device).cuda_stream)
            self.c_gc(_view(self.lbox[slot]), _view(codes.view(torch.uint8)),
                      to_cute_dynamic(sf, 16, divisibility=1), Int32(s), stream)
        return self.operand(slot, s)

    def wait(self, slot, s):
        import cuda.bindings.driver as _cuda
        from cutlass import Int32, Int64

        stream = _cuda.CUstream(torch.cuda.current_stream(self.device).cuda_stream)
        self.c_wait(Int64(self.cnt.data_ptr() + 16 * slot), Int64(self.expected.data_ptr() + 16 * slot),
                    Int32(self.p * s), stream)

    def pre(self, layer, slot, hidden, residual, prefix_sum, s):
        """The pre-attention AttnRes of an R2d KDA layer (stock `_pre_attn_norm` arguments), published to the node."""
        self.pre_raw(prefix_sum, hidden, residual, layer, slot, s, layer.prev_valid_blocks,
                     layer.block_write_idx if layer.is_block_write_layer else -1)

    def pre_raw(self, prefix, delta, blocks, layer, slot, s, nb, bwi):
        from ...ops import k31_attnres_x as kx

        args = (prefix, delta, blocks, layer.self_attention_res_norm.weight,
                layer.self_attention_res_proj.weight.squeeze(0), layer.input_layernorm.weight)
        tail = (nb, bwi, layer.self_attention_res_norm.variance_epsilon, layer.input_layernorm.variance_epsilon)
        if self.lbox is None:
            kx.attn_res_pub(*args, self.pub[(slot, s)], *tail, self.member * s)
        else:
            kx.attn_res_publ(*args, self.lpub[slot], *tail, self.member * self.cap)

    # ------------------------------------------------------------------------------------------------ MBX
    def scatter(self, slot, part, s):
        """R2dKda's o_proj partials [P*s, H] -> the owners' reduce mailboxes (no GatherSum)."""
        import cuda.bindings.driver as _cuda
        from cutlass import Int32

        from ..cutedsl.common.node_x import _view

        rs = self.node.rs
        _, peers = rs.views[slot]
        stream = _cuda.CUstream(torch.cuda.current_stream(self.device).cuda_stream)
        rs.c_sc(_view(part), peers, Int32(s), Int32(self.member), stream)

    def post(self, layer, slot, attn_out, residual, prefix_sum):
        """The stock `_post_attn_norm` with the attention output still in the reduce mailbox: (hidden, prefix_sum)."""
        from ...ops.k31_attnres_x import attn_res_mbx

        rs = self.node.rs
        block_write = bool(layer.is_block_write_layer)
        if block_write:
            prefix_sum = attn_out  # filled with the sum by the kernel (the stock prefix_sum = hidden_states)
        out = torch.empty_like(attn_out)
        attn_res_mbx(prefix_sum, residual, layer.mlp_res_norm.weight, layer.mlp_res_proj.weight.squeeze(0),
                     layer.post_attention_layernorm.weight, out, rs.box[slot], rs.cap,
                     layer.prev_valid_blocks + layer.is_block_write_layer, layer.mlp_res_norm.variance_epsilon,
                     layer.post_attention_layernorm.variance_epsilon, block_write)
        return out, prefix_sum

    # ------------------------------------------------------------------------------------------- build check
    @torch.no_grad()
    def check(self, layers, sites, first_idx, nblk):
        """Collective: every (variant, rows) the R2d KDA layers serve, fused vs the stock chain on random rows and the
        first such layer's weights; bitwise or the half is turned off on every member."""
        from vllm import _custom_ops as ops

        node, p, dev = self.node, self.p, self.device
        gen = torch.Generator(device=dev)
        pre_keys, post_keys = {}, {}
        for layer in layers:
            site = sites[layer.layer_idx]
            pre_keys.setdefault((layer.prev_valid_blocks, layer.layer_idx != first_idx, bool(layer.is_block_write_layer)),
                                (layer, node.slot[site]))
            post_keys.setdefault((layer.prev_valid_blocks + int(layer.is_block_write_layer),
                                  bool(layer.is_block_write_layer)),
                                 (layer, node.slot[site]))
        rows = sorted({self.sizes[0], self.sizes[len(self.sizes) // 2], self.sizes[-1]})
        bad_pre, bad_post, n = [], [], 0
        nb_slots = nblk
        for s in rows:
            for key, (layer, slot) in sorted(pre_keys.items()) if self.pub_on else ():
                nb, has_delta, bw = key
                gen.manual_seed(7000 + 97 * s + 13 * nb + 5 * has_delta + 3 * bw + 1000 * self.member)
                prefix = (torch.randn(s, H, device=dev, generator=gen) * 2).to(torch.bfloat16)
                delta = torch.randn(s, H, device=dev, generator=gen).to(torch.bfloat16) if has_delta else None
                blocks = (torch.randn(s, nb_slots, H, device=dev, generator=gen) * 3).to(torch.bfloat16)
                if s > 2:  # exact zeros (incl. -0.0) in a row: the no_neg_zero path
                    prefix[1].zero_()
                    blocks[1].zero_()
                    if delta is not None:
                        delta[1] = -0.0
                bwi = layer.block_write_idx if bw else -1
                pa, ba = prefix.clone(), blocks.clone()
                ref = ops.kimi_k3_attn_res(pa, delta, ba, layer.self_attention_res_norm.weight,
                                           layer.self_attention_res_proj.weight.squeeze(0),
                                           layer.input_layernorm.weight, nb, bwi,
                                           layer.self_attention_res_norm.variance_epsilon,
                                           layer.input_layernorm.variance_epsilon)
                c_ref = torch.empty(p * s, H, dtype=torch.uint8, device=dev)
                s_ref = node._scales(s).clone().zero_()
                node.x.all_gather_quant(slot, ref, c_ref, s_ref)
                pb, bb = prefix.clone(), blocks.clone()
                self.pre_raw(pb, delta, bb, layer, slot, s, nb, bwi)
                codes, sf = self.fetch(slot, s)
                ok = torch.equal(codes.view(torch.uint8), c_ref)
                ok = ok and torch.equal(sf, s_ref.view(torch.uint8).reshape(-1)[: sf.numel()])
                ok = ok and torch.equal(pa.view(torch.int16), pb.view(torch.int16))
                ok = ok and torch.equal(ba.view(torch.int16), bb.view(torch.int16))
                torch.accelerator.synchronize(dev)
                dist.barrier(group=node.group)
                n += 1
                if not ok:
                    bad_pre.append((s, key))
            for key, (layer, slot) in sorted(post_keys.items()) if self.mbx_on else ():
                nb, bw = key
                gen.manual_seed(9000 + 97 * s + 13 * nb + 3 * bw + 1000 * self.member)
                part = torch.randn(p * s, H, device=dev, generator=gen).to(torch.bfloat16)
                if s > 2:
                    part[1].zero_()
                    part[s + 1] = -0.0
                prefix = (torch.randn(s, H, device=dev, generator=gen) * 2).to(torch.bfloat16)
                blocks = (torch.randn(s, nb_slots, H, device=dev, generator=gen) * 3).to(torch.bfloat16)
                attn = torch.empty(s, H, dtype=torch.bfloat16, device=dev)
                node.rs.reduce_scatter(slot, part, s, attn)
                pa, ba = prefix.clone(), blocks.clone()
                pref = attn if bw else pa
                ref = ops.kimi_k3_attn_res(pref, None if bw else attn, ba, layer.mlp_res_norm.weight,
                                           layer.mlp_res_proj.weight.squeeze(0),
                                           layer.post_attention_layernorm.weight, nb, -1,
                                           layer.mlp_res_norm.variance_epsilon,
                                           layer.post_attention_layernorm.variance_epsilon)
                torch.accelerator.synchronize(dev)
                dist.barrier(group=node.group)
                self.scatter(slot, part, s)
                pb, bb = prefix.clone(), blocks.clone()
                attn2 = torch.empty(s, H, dtype=torch.bfloat16, device=dev)
                out = torch.empty(s, H, dtype=torch.bfloat16, device=dev)
                from ...ops.k31_attnres_x import attn_res_mbx

                attn_res_mbx(attn2 if bw else pb, bb, layer.mlp_res_norm.weight,
                             layer.mlp_res_proj.weight.squeeze(0), layer.post_attention_layernorm.weight, out,
                             node.rs.box[slot], node.rs.cap, nb, layer.mlp_res_norm.variance_epsilon,
                             layer.post_attention_layernorm.variance_epsilon, bw)
                ok = torch.equal(out.view(torch.int16), ref.view(torch.int16))
                ok = ok and torch.equal(ba.view(torch.int16), bb.view(torch.int16))
                if bw:
                    ok = ok and torch.equal(attn2.view(torch.int16), attn.view(torch.int16))
                else:
                    ok = ok and torch.equal(pa.view(torch.int16), pb.view(torch.int16))
                torch.accelerator.synchronize(dev)
                dist.barrier(group=node.group)
                n += 1
                if not ok:
                    bad_post.append((s, key))
        flags = torch.tensor([len(bad_pre), len(bad_post)], device=dev)
        dist.all_reduce(flags, group=node.group)
        if int(flags[0]):
            self.pub_on = False
        if int(flags[1]):
            self.mbx_on = False
        logger.info("K31_DECK2_R2DX build check: %d cases (rows %s): pre %s, post %s", n, rows,
                    "bitwise" if self.pub_on else f"OFF (mismatch {bad_pre})" if PUB else "off",
                    "bitwise" if self.mbx_on else f"OFF (mismatch {bad_post})" if MBX else "off")
        return self.pub_on or self.mbx_on


def build(runtime):
    """Collective (every member of every node, same order), after the DEP providers: the exchange + build check."""
    if not ON:
        return None
    from . import node_tp, r2d

    node = node_tp.node_tp()
    if node is None or not r2d.exact() or node.rs is None:
        logger.warning("K31_DECK2_R2DX=%s needs K31_MKDEP_TP4 + K31_MKDEP_R2D=1: off", MODE)
        return None
    from .dep import DepKda

    layers, sites, sizes, q = [], {}, set(), None
    for layer in runtime.layers:
        a = runtime.attention.get(layer.layer_idx)
        if isinstance(a, DepKda) and a.r2d is not None:
            layers.append(layer)
            sites[layer.layer_idx] = a.r2d.site
            q = a.r2d.q
            sizes |= {n * q for n in a.r2d.ns}
    if not layers or not sizes:
        return None
    x = Xchg(node, sorted(sizes), runtime.device)
    if not x.check(layers, sites, runtime.layers[0].layer_idx, runtime.backbone.num_attn_res_blocks):
        return None
    _X.append(x)
    return x
