"""Select dense-only decode graphs from host sequence lengths; keep mixed batches on general graphs."""

from .state import long_capture, dense_capture, dense_replay_metadata, capture_key, replay_key, captured_geometry, eager_bound

from vllm.config.compilation import CUDAGraphMode

VALIDATED_SIZES = frozenset((4, 8, 12, 16, 24, 32, 48, 56, 64))


def is_dense(desc):
    return not desc.q4_long_graph and desc.q4_dense_graph


def supported(manager, desc):
    config = manager.vllm_config
    eligible = (
        hasattr(manager, "model_runner")
        and config.speculative_config is None
        and config.parallel_config.data_parallel_size == 1
        and config.model_config.hf_config.model_type in ("qwen4_moe", "qwen4_exp")
        and desc.cg_mode == CUDAGraphMode.FULL
        and (desc.uniform_token_count == 1 or (desc.uniform_token_count is None and desc.max_query_len == 1))
        and desc.num_tokens == desc.num_reqs
        and desc.num_ubatches == 1
        and desc.num_active_loras == 0
    )
    if not eligible:
        return False
    cache = getattr(manager, "_q4_graph_layouts", None)
    if cache is None:
        cache = manager._q4_graph_layouts = {}
    key = (desc.uniform_token_count, desc.max_query_len)
    if key not in cache:
        sizes = {
            d.num_tokens
            for d in manager._capture_descs.get(CUDAGraphMode.FULL, ())
            if (d.uniform_token_count, d.max_query_len) == key
            and d.num_tokens == d.num_reqs
            and d.num_ubatches == 1
            and d.num_active_loras == 0
        }
        cache[key] = sizes == VALIDATED_SIZES
    return cache[key]




def capture_forward(manager, desc, forward, mode):
    key = capture_key.set((id(manager), desc) if supported(manager, desc) else None)
    long_token = long_capture.set(desc.q4_long_graph and supported(manager, desc))
    token = dense_capture.set(supported(manager, desc) and is_dense(desc))
    try:
        return forward(mode)
    finally:
        capture_key.reset(key)
        dense_capture.reset(token)
        long_capture.reset(long_token)




def prepare_for_graph(runner, desc, *args, q4_eager_bound=None, q4_phase_spans=None, q4_prompt_spans=None, **kwargs):
    manager = runner.cudagraph_manager
    dense = (
        desc.cg_mode == CUDAGraphMode.FULL
        and is_dense(desc)
        and not kwargs.get("for_capture")
        and desc in manager.graphs
        and supported(manager, desc)
    )
    from vllm.qwen4_alignment.q4_phase_gdn import scheduler_spans
    from vllm.qwen4_alignment.q4_prefill_rows import prompt_spans

    prompt_token = prompt_spans.set(q4_prompt_spans)
    span_token = scheduler_spans.set(q4_phase_spans)
    boundary = eager_bound.set(q4_eager_bound)
    ready = (
        desc.cg_mode == CUDAGraphMode.FULL
        and not kwargs.get("for_capture")
        and desc in manager.graphs
        and supported(manager, desc)
    )
    key = replay_key.set((id(manager), desc) if ready else None)
    token = dense_replay_metadata.set(dense)
    try:
        return runner.model_state.prepare_attn(*args, **kwargs)
    finally:
        replay_key.reset(key)
        dense_replay_metadata.reset(token)
        eager_bound.reset(boundary)
        scheduler_spans.reset(span_token)
        prompt_spans.reset(prompt_token)


def route(runner, desc, batch, live_tokens, dummy):
    manager = runner.cudagraph_manager
    if not supported(manager, desc) or desc not in manager.graphs:
        return desc

    def kind(d):
        return "long" if d.q4_long_graph else ("dense" if is_dense(d) else "general")

    desired = "general"
    if (
        not dummy
        and batch is not None
        and batch.decode_graph_eligible
        and len(batch.idx_mapping_np) == live_tokens
        and live_tokens > 0
    ):
        ends = runner.req_states.num_computed_tokens_np[batch.idx_mapping_np] + batch.num_scheduled_tokens
        desired = (
            "dense"
            if int(ends.max()) <= 2048
            else ("long" if int(ends.min()) > 2048 and int(ends.max()) <= 4096 else "general")
        )
    if kind(desc) == desired:
        selected = desc
    else:
        cache = getattr(manager, "_q4_decode_routes", None)
        if cache is None:
            cache = manager._q4_decode_routes = {}
        key = (desc, live_tokens, desired)
        if key not in cache:
            choices = [
                d
                for d in manager.graphs
                if supported(manager, d)
                and d.max_query_len == desc.max_query_len
                and d.uniform_token_count == desc.uniform_token_count
                and d.num_tokens >= live_tokens
            ]
            preferred = [d for d in choices if kind(d) == desired]
            general = [d for d in choices if kind(d) == "general"]
            valid = preferred or general
            if not valid:
                raise RuntimeError("No safe general decode graph for this batch")
            cache[key] = min(valid, key=lambda d: d.num_tokens)
        selected = cache[key]
    flags = getattr(manager, "_q4_reported_graph_classes", None)
    if flags is None:
        flags = manager._q4_reported_graph_classes = set()
    key = (kind(selected), selected.num_tokens)
    if not dummy and key not in flags:
        print(f"Q4_DECODE_CLASS phase={key[0]} graph={selected.num_tokens} live={live_tokens}", flush=True)
        flags.add(key)
    return selected
