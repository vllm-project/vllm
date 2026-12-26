# SPDX-License-Identifier: Apache-2.0
"""Reloadable layer-zero KDA projection cache for standalone TP8 k5."""

import ctypes
import itertools
import os
from pathlib import Path

import torch

V, H, P = 163840, 7168, 6288
SIZE = (V + 1) * P * 2
MIN_FREE = 8 << 30
WIDTHS = (12,)  # B2 with five draft tokens per request.


def require(value, message):
    if not value:
        raise RuntimeError("stem_cache: " + message)


def has_b2_graph(cfg):
    from vllm.config.compilation import (
        CUDAGraphMode,
        decode_cudagraph_capture_max_tokens,
        decode_cudagraph_capture_shapes,
    )

    cc = cfg.compilation_config
    mode = cc.cudagraph_mode
    return (
        not cfg.speculative_config.enable_adaptive_verification
        and mode.separate_routine()
        and mode.decode_mode() == CUDAGraphMode.FULL
        and (2, 6)
        in decode_cudagraph_capture_shapes(
            cc.decode_cudagraph_capture_request_sizes or (),
            cfg.get_decode_cudagraph_query_lens(6),
            decode_cudagraph_capture_max_tokens(cc),
        )
    )


def admission_room(rt, cfg):
    # Conservative admission only. Worker profiling still sizes the actual KV pool.
    free, total = torch.cuda.mem_get_info(rt.device)
    cap = int(total * cfg.cache_config.resolved_gpu_memory_utilization)
    return free - (total - cap) >= SIZE + MIN_FREE


def compatible(rt, cfg):
    spec = cfg.speculative_config
    return (
        rt.single_replica
        and rt.tp == rt.dcp == 8
        and rt.q == 6
        and rt.hybrid is None
        and not rt.dep
        and 12 in rt.direct_mlps
        and rt.backbone._compressed_scale_device is not None
        and spec is not None
        and spec.method == "dspark"
        and spec.num_speculative_tokens == 5
        and cfg.cache_config.use_kda_recoverssm
        and cfg.cache_config.kv_cache_memory_bytes is None
        and cfg.cache_config.num_gpu_blocks_override is None
        and has_b2_graph(cfg)
        and cfg.weight_transfer_config is None
        and cfg.lora_config is None
        and not cfg.model_config.enable_sleep_mode
        and not cfg.model_config.enable_prompt_embeds
        and not cfg.parallel_config.enable_expert_parallel
        and cfg.parallel_config.prefill_context_parallel_size == 1
        and os.environ.get("K31_EMBED_HOST", "0") in ("", "0")
        and os.environ.get("K31_KDA32_INPROJ_V", "0") == "0"
    )


def fields(rt):
    d = rt.layers[0]
    return (
        rt.embedding.full,
        d.self_attn.in_proj_qkvgfab.weight,
        d.self_attention_res_norm.weight,
        d.self_attention_res_proj.weight,
        d.input_layernorm.weight,
    )


def geometry(rt, widths):
    from ..cutedsl.gemm.decode import _warp_operands
    from ..cutedsl.gemm.warp_splitk import WarpSplitKTactic

    a, ar = rt.attention[0], rt.before[0]
    full, w, norm, query, gamma = fields(rt)
    if not (
        widths == WIDTHS
        and a.kind == "kda"
        and a.standalone_gb300
        and a.core.standalone_gb300
        and rt.layers[0] is a.layer
        and a.layer.layer_idx == 0
        and ar.key == (0, False, 0, False)
        and ar.stats is None
        and (0 not in rt.aux_layers or ar.aux is not None)
        and full is not None
        and full.shape == (V, H)
        and rt.embedding.vocab == V
        and torch.int32 in rt.embedding.kernels_full
        and norm.numel() == query.numel() == gamma.numel() == H
        and w.shape == (P, H)
        and w.data_ptr() % 32 == 0
        and rt.prefix.shape[1:] == (H,)
        and rt.blocks.shape[1:] == (8, H)
        and min(rt.prefix.shape[0], rt.blocks.shape[0]) >= max(widths)
        and all(
            t.device == rt.device
            and t.dtype == torch.bfloat16
            and t.is_contiguous()
            and t.data_ptr() % 16 == 0
            for t in (*fields(rt), rt.prefix, rt.blocks, *rt.hidden)
        )
        and not torch.cuda.is_current_stream_capturing()
        and torch.cuda.get_device_capability(rt.device) == (10, 3)
        and torch.cuda.get_device_properties(rt.device).multi_processor_count == 152
    ):
        return False
    for n in widths:
        y = a.storage[n][0]
        op = a.verify_warp
        if not (
            op is not None
            and op.weight.data_ptr() == w.data_ptr()
            and y.shape == (n, P)
            and y.dtype == w.dtype
            and y.device == rt.device
            and _warp_operands(rt.hidden[0][:n], y)
            and n in rt.direct_mlps
            and n not in a.verify_kda
        ):
            return False
        if n in a.verify_projection or a.projection.engine(n) != "warp":
            return False
        if op.tactics[n] != WarpSplitKTactic(16, 16, 256, 5, 2, compact12=True):
            return False
    return True


def signature(rt, widths):
    ar = rt.before[0]
    sources = (
        *fields(rt),
        rt.prefix,
        rt.blocks,
        *rt.hidden,
        *(rt.attention[0].storage[n][0] for n in widths),
    )
    return (
        tuple((t.data_ptr(), t.shape, t.stride(), t.device, t.dtype) for t in sources),
        tuple(id(rt.attention[0].verify_warp.codes[n]) for n in widths),
        id(ar.code),
        id(ar.aux),
        rt.aux_layers,
        id(rt.embedding.kernels_full[torch.int32]),
    )


def launch(rc):
    require(rc == 0, f"CUDA launch status {rc}")


def bind(lib):
    p, i = ctypes.c_void_p, ctypes.c_int
    lib.lookup_prefix.argtypes = [p, i, p, i] + [p] * 6 + [i]
    lib.fill_ids.argtypes = [p, p, p, i, i]
    lib.build_table.argtypes = [p] * 12 + [i, i]
    lib.verify_lookup.argtypes = [p, i] + [p] * 9 + [i]


def ptr(*ts):
    return [None if t is None else t.data_ptr() for t in ts]


class Cache:
    moon = None

    def __init__(self, rt, lib, widths):
        self.lib, self.widths = lib, widths
        self.capturing = False
        self.ready = True
        self.owner = None
        self.source = signature(rt, widths)
        self.table = rt.embedding.full.new_empty((V + 1, P))
        self.addresses = ptr(self.table)

    def alternate_descriptors(self, manager, full):
        return [
            d
            for d in manager._capture_descs.get(full, ())
            if d.uniform_token_count == 6
            and d.num_tokens in self.widths
            and d.num_ubatches == 1
        ]

    def capture_alternates(self, manager, full, capture):
        """Normal target graphs already exist. Reuse their output buffers and pool."""
        from weakref import ref

        descs = self.alternate_descriptors(manager, full)
        if not descs or not self.ready:
            return
        use_moon = (
            self.moon is not None
            and len(descs) == 1
            and descs[0].num_reqs == 2
            and descs[0].num_tokens == 12
            and descs[0].num_active_loras == 0
        )
        if manager._capture_mem_samples is not None:
            # The profiling KV cache is temporary. Never retain its graphs.
            manager._extra_stem_graph_count = len(descs) + int(use_moon)
            return
        require(not self.capturing and not self.bound(), "duplicate stem graph bind")
        saved, plan = manager.graphs, manager._capture_descs
        stock = {d: saved[d] for d in descs}
        try:
            self.capturing = True
            manager.graphs, manager._capture_descs = {}, {full: descs}
            capture()
            cached = manager.graphs
            require(cached.keys() == stock.keys(), "incomplete stem capture")
            if use_moon:
                # Preserve the original cached target for padded or mixed requests.
                desc = descs[0]
                manager.graphs = {}
                with self.moon.bound():
                    capture()
                require(
                    manager.graphs.keys() == stock.keys(), "incomplete packed capture"
                )
                packed = manager.graphs[desc]
        finally:
            self.capturing = False
            manager.graphs, manager._capture_descs = saved, plan
        manager._stem_pair = stock, cached
        self.owner = ref(manager)
        saved.update(cached)
        if use_moon:
            manager._moon_graph = desc, cached[desc], packed

    def bound(self):
        manager = self.owner() if self.owner is not None else None
        return manager is not None and getattr(manager, "_stem_pair", None) is not None

    def invalidate(self):
        """Serialized worker weight mutation only. Drain before the first write."""
        require(not self.capturing, "weight change during capture")
        torch.cuda.synchronize(self.table.device)
        # Packed copies are boot-only. Drain and retire their graph before
        # releasing addresses, including on an in-place reload or a failed refresh.
        if self.moon is not None:
            if self.bound():
                self.owner()._moon_graph = None
            self.moon = None
        if not self.ready:
            return
        if self.bound():
            manager = self.owner()
            manager.graphs.update(manager._stem_pair[0])
        self.ready = False

    def refresh(self, rt):
        """The stock derived weights have just been refreshed, including embedding."""
        self.invalidate()
        dist = torch.distributed
        torch.cuda.synchronize(rt.device)
        ballot = torch.empty((), device=rt.device, dtype=torch.int32)

        def unanimous(ok):
            ballot.fill_(int(ok))
            dist.all_reduce(ballot, op=dist.ReduceOp.MIN, group=rt.group)
            return bool(ballot.item())

        # Both captured plans depend on the original source addresses.
        try:
            intact = signature(rt, self.widths) == self.source
        except (AttributeError, KeyError, IndexError, TypeError, ValueError):
            intact = False
        require(
            unanimous(intact),
            "in-place reload replaced captured operands",
        )
        try:
            valid = (
                self.valid()
                and self.addresses == ptr(self.table)
                and geometry(rt, self.widths)
                and torch.cuda.mem_get_info(rt.device)[0] >= MIN_FREE
            )
        except (AttributeError, KeyError, IndexError, TypeError, ValueError):
            valid = False
        if not unanimous(valid):
            return
        with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream(device=rt.device)):
            valid = build(rt, self)
        torch.cuda.synchronize(rt.device)
        if not unanimous(valid):
            return
        if self.bound():
            manager = self.owner()
            manager.graphs.update(manager._stem_pair[1])
        self.ready = True

    def valid(self):
        return self.table.nbytes == SIZE and self.table.data_ptr() % 16 == 0

    def select(self, rt, step, ids, embeds):
        if (
            not self.capturing
            or not self.ready
            or not rt.kv_prepared
            or step.wide
            or step.q != 6
            or embeds is not None
            or ids is None
            or len(ids.shape) != 1
            or ids.shape[0] not in self.widths
            or ids.dtype != torch.int32
            or ids.device != rt.device
            or not ids.is_contiguous()
            or ids.data_ptr() % 4
            or not torch.cuda.is_current_stream_capturing()
        ):
            return False
        require(
            signature(rt, self.widths) == self.source
            and self.addresses == ptr(self.table),
            "stale cache capture",
        )
        return True

    def gather(self, stream, ids, full, prefix, blocks, aux, y):
        n = ids.shape[0]
        require(n == 12, "unexpected stem width")
        launch(
            self.lib.lookup_prefix(
                stream,
                n,
                ids.data_ptr(),
                4,
                *ptr(full, self.table, prefix, blocks, aux, y),
                blocks.shape[1],
            )
        )

    def run(self, rt, ids, out, prefix, blocks, aux, caches, md, slots):
        n = ids.shape[0]
        a = rt.attention[0]
        y, local = a.storage[n]
        require(
            prefix.shape == (n, H)
            and blocks.shape == (n, 8, H)
            and (aux is None) == (0 not in rt.aux_layers),
            "stem pitch",
        )
        buffers = [ids, rt.embedding.full, self.table, prefix, blocks, y, local, out]
        if aux is not None:
            require(aux.shape == (n, H) and aux.dtype == prefix.dtype, "aux shape")
            buffers.append(aux)
        require(
            all(t.device == rt.device and t.is_contiguous() for t in buffers), "layout"
        )
        require(all(t.data_ptr() % 16 == 0 for t in buffers[1:]), "alignment")
        spans = sorted((t.data_ptr(), t.data_ptr() + t.nbytes) for t in buffers)
        require(all(x[1] <= z[0] for x, z in itertools.pairwise(spans)), "alias")
        self.gather(
            torch.cuda.current_stream(rt.device).cuda_stream,
            ids,
            rt.embedding.full,
            prefix,
            blocks,
            aux,
            y,
        )
        a.run_core(y, local, caches, md, slots, 6)
        a.output.run(local, prefix, blocks, out, verify6=True)
        a.prefetch.fork("oproj_down", 0, n)


def build(rt, cache):
    """Private staging only. No cache is exposed until every rank grants it."""
    stream = torch.cuda.current_stream(rt.device)
    s = stream.cuda_stream
    lib = cache.lib
    full = rt.embedding.full
    for src in fields(rt):
        for part in src.split(2048):
            if not torch.isfinite(part).all().item():
                return False
    for part in full.split(2048):
        if (part.view(torch.int16) == -32768).any().item():
            return False
    cache.table.fill_(float("nan"))
    counter = torch.zeros(2, device=rt.device, dtype=torch.int32)
    bump = counter[1]

    def repeat(fn, stride):
        counter.zero_()
        fn()
        counter.zero_()
        stream.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            fn()
        rounds = (V + stride) // stride
        for _ in range(rounds):
            graph.replay()
        stream.synchronize()
        return counter.tolist() == [0, rounds]

    def check_width(n):
        ids = torch.empty(n, device=rt.device, dtype=torch.int32)
        hidden, x, prefix, side = [full.new_empty((n, H)) for _ in range(4)]
        aux = side if 0 in rt.aux_layers else None
        blocks = full.new_empty((n, 8, H))
        y, ref = full.new_empty((n, P)), full.new_empty((n, P))
        op = rt.attention[0].verify_warp

        def stock(stride):
            launch(lib.fill_ids(s, *ptr(ids, bump), stride, n))
            rt.embedding.kernels_full[torch.int32](ids, full, hidden, 0, V)
            rt.before[0].run(hidden, prefix, blocks, x, aux)
            op.run(x, y)

        def base():
            stock(n)
            launch(
                lib.build_table(
                    s,
                    *ptr(
                        ids,
                        full,
                        prefix,
                        hidden,
                        blocks,
                        aux,
                        x,
                        y,
                        cache.table,
                        counter,
                        bump,
                    ),
                    n,
                    n,
                )
            )

        if not repeat(base, n):
            return False

        def verify():
            stock(1)
            args = ptr(ids, full, prefix, blocks, aux, y, ref, counter, bump)
            launch(lib.verify_lookup(s, n, *args, 1))
            cache.gather(s, ids, full, prefix, blocks, aux, y)
            launch(lib.verify_lookup(s, n, *args, 0))

        return repeat(verify, 1)

    return check_width(12) and cache.source == signature(rt, cache.widths)


def prepare(rt, cfg):
    """Boot only. Require unanimous configuration and admission at each stage."""
    from vllm.model_executor.model_loader.reload.direct import direct_reload_enabled

    from vllm.v1.worker.gpu import drs, k31_ab

    from ..cutedsl.common import cuda_lib

    dist = torch.distributed
    widths = tuple(n for n in WIDTHS if n in rt.batches)
    mask = sum(1 << WIDTHS.index(n) for n in widths)
    ballot = torch.tensor([1, mask, -mask], device=rt.device, dtype=torch.int32)

    def vote(ok):
        ballot[0].fill_(int(ok))
        dist.all_reduce(ballot, op=dist.ReduceOp.MIN, group=rt.group)
        return ballot.tolist() == [1, mask, -mask]

    try:
        ok = (
            not k31_ab.ENABLED
            and compatible(rt, cfg)
            and not direct_reload_enabled()
            and not drs.keep_graph()
            and geometry(rt, widths)
            and admission_room(rt, cfg)
        )
    except (AttributeError, KeyError, IndexError, TypeError, ValueError):
        ok = False
    if not vote(ok):
        return None
    lib = cuda_lib.load(Path(__file__).with_suffix(".cu"), flags=("-O3", "-std=c++17"))
    if not vote(lib is not None):
        return None
    bind(lib)
    cache = None
    try:
        cache = Cache(rt, lib, widths)
    except torch.cuda.OutOfMemoryError:
        pass
    if not vote(
        cache is not None
        and cache.valid()
        and torch.cuda.mem_get_info(rt.device)[0] >= MIN_FREE
    ):
        return None
    # Unexpected CUDA errors during graph construction are fatal to this worker.
    # Logical oracle failures only reject this optimization.
    torch.cuda.synchronize(rt.device)
    with torch.cuda.stream(torch.cuda.Stream(device=rt.device)):
        supported = build(rt, cache)
    if not vote(supported and torch.cuda.mem_get_info(rt.device)[0] >= MIN_FREE):
        return None
    return cache
