# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from dataclasses import dataclass, replace

import pytest
import torch

from tests.evals.gsm8k.gsm8k_eval import evaluate_gsm8k_offline
from tests.models.nemotron_h.utils import HEAD_SERVED_SIZES, XQA_DECODE, head_state
from tests.utils import single_gpu_only
from vllm.config import CompilationConfig

from ...utils import compute_acceptance_len


@dataclass(frozen=True)
class SoloSpecCorrectnessConfig:
    model: str
    adapter: str
    num_speculative_tokens: int
    expected_accuracy: float
    expected_acceptance_len: float
    # SoloSpec refuses prefix caching on a hybrid target.
    enable_prefix_caching: bool = True
    # The target's hidden size: SoloSpec drafts a tree with a random TreeFlash
    # tree head of depth num_speculative_tokens (one request at a time).
    tree_head_width: int | None = None
    # FlashInfer ReplaySSM for the target's Mamba2 layers.
    use_replayssm: bool = False
    # SoloSpec drafts a tree with the headless tree head.
    headless_tree: bool = False


QWEN3_SOLOSPEC = SoloSpecCorrectnessConfig(
    model="Qwen/Qwen3-8B",
    adapter="nvidia/qwen3-8b-solospec-draft",
    num_speculative_tokens=15,
    expected_accuracy=0.86,  # 0.889 without speculation (GB200)
    expected_acceptance_len=6.47 * 0.9,
)

LIGHTNING_SOLOSPEC_NVFP4 = SoloSpecCorrectnessConfig(
    model="nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4",
    adapter="nvidia/nemotron-3.5-lightning-solospec-draft",
    num_speculative_tokens=11,
    expected_accuracy=0.81,  # 0.843 without speculation (GB200)
    expected_acceptance_len=7.27 * 0.9,
    enable_prefix_caching=False,
)

# Tree verification is lossless, so a random head keeps the accuracy of the
# chain; only the acceptance length falls.
LIGHTNING_SOLOSPEC_NVFP4_TREE = SoloSpecCorrectnessConfig(
    model="nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4",
    adapter="nvidia/nemotron-3.5-lightning-solospec-draft",
    num_speculative_tokens=11,
    expected_accuracy=0.81,  # 0.852 with the random head (GB200)
    expected_acceptance_len=5.32 * 0.9,
    enable_prefix_caching=False,
    tree_head_width=2688,
)

# The tree with FlashInfer ReplaySSM: its verify reads the committed SSM state
# from the slot that the draft pass fills and appends its rows to the ring.
LIGHTNING_SOLOSPEC_NVFP4_TREE_REPLAYSSM = replace(
    LIGHTNING_SOLOSPEC_NVFP4_TREE,
    expected_accuracy=0.81,  # 0.851 with the random head (GB200)
    expected_acceptance_len=5.26 * 0.9,
    use_replayssm=True,
)


LIGHTNING_SOLOSPEC_NVFP4_HEADLESS = SoloSpecCorrectnessConfig(
    model="nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4",
    adapter="nvidia/nemotron-3.5-lightning-solospec-draft",
    num_speculative_tokens=11,
    expected_accuracy=0.81,  # 0.850 with the headless tree head (GB200)
    expected_acceptance_len=7.56 * 0.9,
    enable_prefix_caching=False,
    headless_tree=True,
)


def _random_tree_head(config: SoloSpecCorrectnessConfig, path) -> str:
    """A tree-head checkpoint with the served sizes and random weights."""
    width = config.tree_head_width
    state = head_state(
        torch.Generator().manual_seed(0),
        *HEAD_SERVED_SIZES,
        num_drafts=config.num_speculative_tokens,
        embed_dim=width,
        hidden_size=width,
    )
    torch.save({"state": state}, path)
    return str(path)


def _tree_head_updates(worker) -> tuple[str, int]:
    """The speculator's class, and the tokens with a Markov transition row: only
    the head's update after a verified tree writes those rows."""
    speculator = worker.model_runner.speculator
    transition_ids = speculator.tree_head.markov[3]
    return type(speculator).__name__, int((transition_ids[:, 0] >= 0).sum())


def _cuda_kernels(replay) -> list[str]:
    """The names of the CUDA kernels that `replay()` launches."""
    from torch.autograd import DeviceType
    from torch.profiler import ProfilerActivity, profile

    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        replay()
        torch.accelerator.synchronize()
    return sorted({e.name for e in prof.events() if e.device_type == DeviceType.CUDA})


def _draft_graph_writes(worker) -> dict:
    """Replay the draft graph on the buffers of the last draft pass, then the
    verify graph of one request, and report what the draft wrote and which
    kernels the two graphs launch.

    The draft rows' KV is zeroed first, so the replay must write it again.
    Every cache view (attention and Mamba, which share blocks of memory) is
    summed per block, on its raw bits, before and after the draft replay. In
    the blocks of the draft rows every view is compared element by element,
    and each changed element's address must lie in a draft row.
    """
    from collections import Counter

    from vllm.config import get_layers_from_vllm_config
    from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase

    runner = worker.model_runner
    speculator = runner.speculator
    num_rows = speculator.num_query_per_req
    num_blocks = speculator.kv_cache_config.num_blocks
    layers = get_layers_from_vllm_config(
        speculator.vllm_config,
        AttentionLayerBase,  # type: ignore[type-abstract]
    )
    raw = {1: torch.uint8, 2: torch.int16, 4: torch.int32, 8: torch.int64}
    # Every cache view by layer, on its raw bits; dim 0 is blocks or pages.
    views = {}
    for name, layer in layers.items():
        cache = layer.kv_cache
        caches = cache if isinstance(cache, (list, tuple)) else [cache]
        for i, view in enumerate(caches):
            if view.numel() > 0:
                views[f"{name}.{i}"] = view.view(raw[view.element_size()])

    def block_sums() -> dict[str, torch.Tensor]:
        sums = {}
        for key, bits in views.items():
            per_block = bits.shape[0] // num_blocks
            dims = tuple(range(1, bits.dim()))
            # The sum casts its input to int64: chunks of 2**26 elements.
            step = max(1, 2**26 // bits[:per_block].numel())
            sums[key] = torch.cat(
                [
                    bits[start * per_block : (start + step) * per_block]
                    .sum(dim=dims, dtype=torch.int64)
                    .view(-1, per_block)
                    .sum(dim=1)
                    for start in range(0, num_blocks, step)
                ]
            )
        return sums

    # The draft rows: (page, offset) of each row in each attention layer
    # ([pages, kv heads, tokens per page, row] caches), and the address of
    # each row of each kv head.
    draft_rows = {}
    for group_id in speculator.kv_group_ids:
        slots = speculator.block_tables.slot_mappings[group_id, :num_rows].long()
        for group in speculator.attn_groups[group_id]:
            for name in group.layer_names:
                per_page = layers[name].kv_cache.shape[2]
                draft_rows[name] = (slots // per_page, slots % per_page)
    draft_blocks: set[int] = set()
    row_starts = []
    for name, (pages, offsets) in draft_rows.items():
        cache = layers[name].kv_cache.view(torch.uint8)
        assert cache.stride(3) == 1, cache.stride()
        draft_blocks.update((pages // (cache.shape[0] // num_blocks)).tolist())
        cache[pages, :, offsets] = 0
        heads = torch.arange(cache.shape[1], device=cache.device)
        page_s, head_s, token_s, _ = cache.stride()
        row_starts.append(
            cache.data_ptr()
            + pages[:, None] * page_s
            + heads[None, :] * head_s
            + (offsets * token_s)[:, None]
        )
    starts = torch.cat(row_starts).flatten().sort().values
    row_bytes = cache.shape[3]

    def in_draft_blocks(bits: torch.Tensor) -> list[torch.Tensor]:
        per_block = bits.shape[0] // num_blocks
        return [bits[b * per_block : (b + 1) * per_block] for b in sorted(draft_blocks)]

    draft_graphs = [
        [d.num_reqs, d.num_tokens] for d in speculator.cudagraph_manager.graphs
    ]
    # One request (the tree's limit): one graph of num_rows rows, no padding.
    assert draft_graphs == [[1, num_rows]], f"draft graphs {draft_graphs}"
    (draft_desc,) = speculator.cudagraph_manager.graphs
    blocks_before = {
        key: [b.clone() for b in in_draft_blocks(bits)] for key, bits in views.items()
    }
    before = block_sums()
    speculator.cudagraph_manager.run_fullgraph(draft_desc)
    torch.accelerator.synchronize()
    after = block_sums()

    changed_blocks = {
        block
        for key in before
        for block in (before[key] != after[key]).nonzero().flatten().tolist()
    }
    # Changed bytes of the draft blocks, in any view, outside the draft rows.
    stray_bytes = 0
    for key, bits in views.items():
        for old, new in zip(blocks_before[key], in_draft_blocks(bits)):
            index = (old != new).nonzero()
            strides = torch.tensor(new.stride(), device=index.device)
            address = new.data_ptr() + (index * strides).sum(1) * new.element_size()
            row = (torch.searchsorted(starts, address, right=True) - 1).clamp(min=0)
            inside = (address >= starts[row]) & (address < starts[row] + row_bytes)
            stray_bytes += int((~inside).sum()) * new.element_size()
    written = sum(
        bool(
            (layers[name].kv_cache.view(torch.uint8)[pages, :, offsets] != 0)
            .flatten(1)
            .any(1)
            .all()
        )
        for name, (pages, offsets) in draft_rows.items()
    )

    (verify_desc,) = [
        desc
        for desc in runner.cudagraph_manager.graphs
        if desc.num_reqs == 1 and desc.uniform_token_count == num_rows
    ]
    draft_model = getattr(speculator.draft_forward, "model", None)
    return {
        "draft_graphs": draft_graphs,
        "first_draft_position": int(speculator.input_buffers.positions[0]),
        "draft_blocks": sorted(draft_blocks),
        "changed_blocks": sorted(changed_blocks),
        "stray_bytes": stray_bytes,
        "attention_layers": len(draft_rows),
        "layers_with_draft_rows_written": written,
        "cache_views": len(views),
        "layer_classes": dict(
            Counter(type(getattr(m, "impl", m)).__name__ for m in layers.values())
        ),
        "draft_blocks_classes": dict(
            Counter(type(b).__name__ for b in getattr(draft_model, "blocks", []))
        ),
        "draft_kernels": _cuda_kernels(
            lambda: speculator.cudagraph_manager.run_fullgraph(draft_desc)
        ),
        # Last: the verify replay writes the caches of the finished request.
        "verify_kernels": _cuda_kernels(
            lambda: runner.cudagraph_manager.run_fullgraph(verify_desc)
        ),
    }


@single_gpu_only
@pytest.mark.parametrize(
    "config",
    [
        pytest.param(QWEN3_SOLOSPEC, id="qwen3"),
        pytest.param(LIGHTNING_SOLOSPEC_NVFP4, id="lightning-nvfp4"),
        pytest.param(LIGHTNING_SOLOSPEC_NVFP4_TREE, id="lightning-nvfp4-tree"),
        pytest.param(
            LIGHTNING_SOLOSPEC_NVFP4_TREE_REPLAYSSM,
            id="lightning-nvfp4-tree-replayssm",
        ),
        pytest.param(
            LIGHTNING_SOLOSPEC_NVFP4_HEADLESS, id="lightning-nvfp4-headless-tree"
        ),
    ],
)
def test_solospec_correctness(
    config: SoloSpecCorrectnessConfig, vllm_runner, tmp_path, monkeypatch
):
    """Guard GSM8K accuracy and batched acceptance length for SoloSpec."""
    speculative_config = {
        "method": "solospec",
        "num_speculative_tokens": config.num_speculative_tokens,
        "speculator_options": {"adapter_path": config.adapter},
    }
    tree = config.tree_head_width is not None or config.headless_tree
    # The tree path serves one request at a time on FlashInfer's Mamba backend.
    engine_args = {"mamba_backend": "flashinfer"} if tree else {}
    if config.use_replayssm:
        engine_args["use_replayssm"] = True
    if config.headless_tree:
        speculative_config["tree_head"] = "headless"
    elif tree:
        speculative_config["tree_head"] = _random_tree_head(config, tmp_path / "h.pt")
    if tree:
        # collective_rpc ships _tree_head_updates to the engine process.
        monkeypatch.setenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")
    with vllm_runner(
        config.model,
        speculative_config=speculative_config,
        max_model_len=4096,
        max_num_seqs=1 if tree else 32,
        **engine_args,
        gpu_memory_utilization=0.85,
        enable_prefix_caching=config.enable_prefix_caching,
        disable_log_stats=False,
        enable_chunked_prefill=None,
        compilation_config=CompilationConfig(),
    ) as spec_runner:
        spec_llm = spec_runner.llm
        accuracy = evaluate_gsm8k_offline(spec_llm)["accuracy"]
        acceptance_len = compute_acceptance_len(spec_llm.get_metrics())
        context = f"SoloSpec target={config.model}, adapter={config.adapter}"
        print(
            f"{context}: GSM8K accuracy={accuracy:.3f}, "
            f"acceptance_len={acceptance_len:.2f}"
        )

        assert accuracy >= config.expected_accuracy, (
            f"{context}: GSM8K accuracy {accuracy:.3f} is below "
            f"{config.expected_accuracy:.3f}; acceptance_len={acceptance_len:.3f}"
        )
        assert acceptance_len >= config.expected_acceptance_len, (
            f"{context}: acceptance_len {acceptance_len:.3f} is below "
            f"{config.expected_acceptance_len:.3f}; accuracy={accuracy:.3f}"
        )
        if tree:
            ((speculator, updated_tokens),) = spec_llm.collective_rpc(
                _tree_head_updates
            )
            assert speculator == "NemotronHSoloSpecSpeculator"
            assert updated_tokens > 0, "no verified tree reached the tree head"

            (draft,) = spec_llm.collective_rpc(_draft_graph_writes)
            report = {k: v for k, v in draft.items() if not k.endswith("_kernels")}
            print(f"{context}: draft graph replay {report}")
            # The draft graph of the one request has no padded rows (checked in
            # the worker) and writes the KV of its own rows only: no committed
            # KV, no Mamba state, nothing in the null block (block 0).
            assert draft["changed_blocks"] == draft["draft_blocks"], report
            assert 0 not in draft["draft_blocks"], report
            assert draft["stray_bytes"] == 0, report
            # The Lightning adapter drafts through every attention layer.
            assert (
                draft["layers_with_draft_rows_written"] == draft["attention_layers"]
            ), report
            # The tree layers take their stock path in the draft graph: the tree
            # kernels (CuTe DSL) and the log-sum-exp of the tree attention's
            # prefix call run in the verify graph only.
            tree_kernels = {
                name
                for name in draft["verify_kernels"]
                if name.startswith("kernel_cutlass_device_kernel")
                or "ComputeLSEFromMD" in name
            }
            # Tree conv and tree state update, and on compute capability 10.x
            # the window attention and the prefix LSE. On 12.x the stock XQA
            # decode kernel verifies the tree with the tree's mask.
            assert len(tree_kernels) == (2 if XQA_DECODE else 4), sorted(tree_kernels)
            assert tree_kernels.isdisjoint(draft["draft_kernels"]), sorted(
                tree_kernels & set(draft["draft_kernels"])
            )
