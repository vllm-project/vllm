"""EP adapter. One weight layout per worker."""
import functools

import torch
from .genphase_weights import convert, refill


class Routed:
    def __init__(self, layer, ws, api):
        if (ws.ep_size, ws.num_local_experts) not in ((64, 14), (48, 19), (32, 28)) or (
            ws.hidden, ws.intermediate, ws.top_k) != (3584, 3072, 16):
            raise ValueError("expected 896 routed experts on 32, 48 or 64 ranks and top-16")
        self.api, self.ws = api, ws
        self.kw = api.weight_2d_kw(3584, 3072, wsf_e4=True)
        if self.kw not in (256, 512):
            raise ValueError("recipe requires tiled weights")
        self.weights = convert(layer, kw=self.kw)
        self.cache = {}
        # The kernels map logical ids themselves, so weights and ids switch together.
        layer.eplb_state.on_commit = functools.partial(
            refill, layer, self.weights, self.kw
        )

    def run(self, packed, sf, ids, scores, *, rms_weight=None, rms_eps=None):
        # Caller supplies owner-local activations and already-resolved physical IDs.
        # Output is scratch owned by the shared workspace until the next call.
        b = packed.shape[0]
        if b not in range(8, 17):
            raise ValueError("unexpected owner width")
        bucket = self.api.select_bucket(self.ws, b)
        if bucket.max_tokens != b or not self.api._is_genphase_kernel(bucket.kernel):
            raise RuntimeError("missing exact GenPhase bucket")
        if self.api.weight_2d_kw(3584,3072,wsf_e4=True) != self.kw:
            raise RuntimeError("weight layout changed after packing")
        pairs = [(packed,bucket.activation),(sf,bucket.activation_sf),
                 (ids,bucket.topk_idx),(scores,bucket.topk_weights)]
        for src,dst in pairs:
            if (src.shape,src.device,src.dtype) != (dst.shape,dst.device,dst.dtype):
                raise ValueError("invalid routed input")
        for src,dst in pairs:
            dst.copy_(src)
        return self.api.run_bucket(self.ws,bucket,**self.weights,
                                   weight_cache=self.cache,num_tokens=b,
                                   rms_weight=rms_weight,rms_eps=rms_eps)
