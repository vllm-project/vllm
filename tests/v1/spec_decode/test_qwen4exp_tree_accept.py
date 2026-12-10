# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import os
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from vllm.v1.worker.gpu.spec_decode.tree_sampler import _tree_accept_kernel


@pytest.mark.parametrize("width", [8, 16, 32, 64])
def test_truncated_and_full_tree_in_one_batch(width):
    if os.environ.get("TRITON_INTERPRET") == "1":
        device = "cpu"
    elif torch.cuda.is_available():
        device = "cuda"
    else:
        pytest.skip("Requires CUDA or the Triton interpreter")

    # Empty request, ordinary single logit, truncated three-row proposal,
    # and a full tree whose first child matches the root prediction.
    offsets = torch.tensor([0, 0, 1, 4, 4 + width], device=device)
    logits = torch.arange(100, 104 + width, device=device)
    draft = torch.zeros_like(logits)
    draft[5] = logits[4]
    children = torch.full((width, 1), -1, dtype=torch.int32, device=device)
    children[0, 0] = 1
    sampled = torch.full((4, width), -1, device=device)
    num_sampled = torch.zeros(4, dtype=torch.int32, device=device)
    last = torch.zeros_like(num_sampled)
    path = torch.full((4, 2), -1, dtype=torch.int32, device=device)
    _tree_accept_kernel[(4,)](
        draft,
        logits,
        offsets,
        children,
        0,
        sampled,
        sampled.stride(0),
        num_sampled,
        path,
        path.stride(0),
        last,
        V=width,
        D=1,
        C=1,
    )
    assert num_sampled.tolist() == [0, 1, 1, 2]
    assert sampled[:, 0].tolist() == [-1, 100, 101, 104]
    assert sampled[3, :2].tolist() == [104, 105]
    assert last.tolist() == [1, 1, 1, 2]
    assert path[3].tolist() == [0, 1]


@pytest.mark.parametrize("context_only, budget", [(True, None), (False, 0)])
def test_context_only_step_keeps_proposer_output(monkeypatch, context_only, budget):
    from unittest.mock import Mock

    from vllm.v1.worker.gpu.spec_decode.dflash2.speculator import (
        DFlash2Speculator,
        DFlash2TreeSpeculator,
    )

    expected = torch.empty((1, 0), dtype=torch.long)
    monkeypatch.setattr(DFlash2Speculator, "propose", Mock(return_value=expected))
    proposer = object.__new__(DFlash2TreeSpeculator)
    proposer.context_kv_only = context_only
    proposer.tree_topo_req = object()
    assert proposer.propose(object(), num_speculative_tokens=budget) is expected


def test_verify_scope_is_nested_and_thread_local():
    from vllm.v1.worker.gpu.spec_decode.tree import (
        DynamicTreeSpec,
        SpecTree,
        TreeTopology,
        batch_topology,
        verify_scope,
        verify_tree,
    )

    barrier = Barrier(2, timeout=10)

    def run_owner(width):
        tree = DynamicTreeSpec.parse(f"dynamic:{width - 1}:2:2")
        topo = TreeTopology.empty(1, width, 2, width - 1, "cpu")
        assert verify_tree() is None
        with verify_scope(tree, topo):
            barrier.wait()
            assert verify_tree() is tree and batch_topology() is topo
            with verify_scope(SpecTree.chain(2)):
                assert verify_tree() is None and batch_topology() is None
            barrier.wait()
            assert verify_tree() is tree and batch_topology() is topo
        assert verify_tree() is None and batch_topology() is None

    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(run_owner, (4, 8)))


@pytest.mark.parametrize("dynamic", [False, True])
@pytest.mark.parametrize("mrope", [False, True])
def test_verify_forward_restores_positions_and_owner_on_failure(dynamic, mrope):
    from vllm.v1.worker.gpu.spec_decode.tree import (
        DynamicTreeSpec,
        SpecTree,
        batch_topology,
        verify_scope,
        verify_tree,
    )
    from vllm.v1.worker.gpu.spec_decode.tree_sampler import TreeVerifier

    if os.environ.get("TRITON_INTERPRET") == "1":
        device = "cpu"
    elif torch.cuda.is_available():
        device = "cuda"
    else:
        pytest.skip("Requires CUDA or the Triton interpreter")

    spec = SpecTree.parse([(0,), (0, 0), (1,)])
    tree = DynamicTreeSpec.parse("dynamic:3:2:2") if dynamic else spec
    verifier = TreeVerifier(tree, 2, device)
    if dynamic:
        # The first request at forward time is slot 1, with a different depth table.
        verifier.request_topology.depth[1, 2] = 1
    flat = torch.tensor([10, 11, 12, 13, 20, 21, 22, 23], device=device)
    batch = SimpleNamespace(
        num_draft_tokens=6,
        num_draft_tokens_per_req=np.array([3, 3]),
        num_reqs=2,
        idx_mapping=torch.tensor([1, 0], device=device),
        positions=flat.clone(),
        query_start_loc=torch.tensor([0, 4, 8], device=device),
    )
    # Match RopeState.get_positions: the model sees a view with a padded axis stride.
    offsets = torch.tensor([0, 4, -3], device=device).unsqueeze(1)
    padded = torch.full((3, flat.numel() + 1), -99, device=device, dtype=flat.dtype)
    axes = padded[:, :-1]
    axes.copy_(flat + offsets)
    model_positions = axes if mrope else batch.positions
    expected = [10, 11, 11 if dynamic else 12, 11, 20, 21, 22, 21]
    outer = SpecTree.parse([(0,), (1,)])
    with verify_scope(outer):
        with (
            pytest.raises(RuntimeError, match="injected forward error"),
            verifier.forward(batch, model_positions),
        ):
            assert verify_tree() is tree and batch_topology() is verifier.batch_topology
            assert batch.positions.tolist() == expected
            if mrope:
                assert torch.equal(
                    axes, offsets + torch.tensor(expected, device=device)
                )
            raise RuntimeError("injected forward error")
        assert verifier.rows is None
        assert torch.equal(axes, flat + offsets) and torch.all(padded[:, -1] == -99)
        assert torch.equal(batch.positions, flat) and verify_tree() is outer
        batch.num_draft_tokens = 0
        with verifier.forward(batch, model_positions):
            assert torch.equal(batch.positions, flat)
            assert verify_tree() is None and batch_topology() is None
        assert verifier.rows is None and verify_tree() is outer
        batch.num_draft_tokens = 6
        with verifier.forward(batch, model_positions):
            assert batch.positions.tolist() == expected
        assert verifier.rows.tolist() == [1, 1]
        assert torch.equal(axes, flat + offsets) and torch.all(padded[:, -1] == -99)
        assert torch.equal(batch.positions, flat) and verify_tree() is outer
        batch.num_draft_tokens_per_req = np.array([3, 2])
        with (
            pytest.raises(RuntimeError, match="complete tree"),
            verifier.forward(batch, model_positions),
        ):
            pytest.fail("Incomplete tree reached the model")
        assert verifier.rows is None and torch.equal(batch.positions, flat)
    assert verify_tree() is None and batch_topology() is None


def test_multiaxis_positions_survive_successive_tree_commits():
    from vllm.models.qwen4_exp.nvidia.ops.qsa_tree import qsa_tree_compact_caches
    from vllm.v1.worker.gpu.spec_decode.tree import DynamicTreeSpec, SpecTree
    from vllm.v1.worker.gpu.spec_decode.tree_sampler import TreeVerifier

    if os.environ.get("TRITON_INTERPRET") == "1":
        device = "cpu"
    elif torch.cuda.is_available():
        device = "cuda"
    else:
        pytest.skip("Requires CUDA or the Triton interpreter")

    width = 8
    tree = DynamicTreeSpec.parse("dynamic:7:7:2")
    verifier = TreeVerifier(tree, 1, device)
    batch = SimpleNamespace(
        num_draft_tokens=width - 1,
        num_draft_tokens_per_req=np.array([width - 1]),
        num_reqs=1,
        idx_mapping=torch.tensor([0], device=device),
        query_start_loc=torch.tensor([0, width], dtype=torch.int32, device=device),
    )
    ring = torch.full((2, 16, 1, 4), -1, dtype=torch.int32, device=device)
    main, compressed = torch.zeros_like(ring), torch.zeros_like(ring)
    scratch = torch.zeros(width, 4, dtype=torch.int32, device=device)
    # Ring block zero is reserved for padding.
    table = torch.ones(1, 1, dtype=torch.int32, device=device)
    # The last three channels of the raw-key ring retain the RoPE positions.
    ring_axes = ring[1, :, 0, -3:]
    offsets = torch.tensor([1, 4, 9], device=device)
    positions = torch.arange(16, device=device)
    canonical = (positions[:, None] + offsets).int()
    padded = torch.full((3, width + 1), -1, device=device)
    axes = padded[:, :width]
    spine = [(0,) * depth for depth in range(1, 6)]
    cursor = 0
    for layout, accepted in (
        (SpecTree.parse(spine + [(0, 1), (0, 1, 0)]), [1, 6]),
        (SpecTree.parse(spine + [(1,), (1, 0)]), [6]),
        (SpecTree.chain(width - 1), [1, 2]),
    ):
        assert layout.path_to(accepted[-1]) == accepted
        verifier.request_topology.children.fill_(-1)
        verifier.request_topology.fill_static(layout)
        batch.positions = positions[cursor : cursor + width].clone()
        axes.copy_(canonical[cursor : cursor + width].T)
        with verifier.forward(batch, axes):
            # A later forward reads prior accepted rows at canonical cache slots.
            assert torch.equal(ring_axes[:cursor], canonical[:cursor])
            ring[1, cursor : cursor + width, 0, 0] = torch.arange(width, device=device)
            ring_axes[cursor : cursor + width].copy_(axes.T)
        assert torch.equal(axes, canonical[cursor : cursor + width].T)
        assert (padded[:, -1] == -1).all()
        path = torch.full((1, tree.max_depth), -1, dtype=torch.int32, device=device)
        path[0, : len(accepted)] = torch.tensor(accepted, device=device)
        qsa_tree_compact_caches(
            [main],
            [ring],
            [compressed],
            [scratch],
            [table],
            [table],
            [table],
            torch.tensor([cursor + width], dtype=torch.int32, device=device),
            path,
            width,
            tree.max_depth,
            4,
        )
        end = cursor + 1 + len(accepted)
        assert ring[1, cursor:end, 0, 0].tolist() == [0, *accepted]
        cursor = end
        assert torch.equal(ring_axes[:cursor], canonical[:cursor])
    assert (ring[0] == -1).all()


@pytest.mark.parametrize("configured", [True, False])
def test_gdn_conv_reads_its_config_and_verify_scope(monkeypatch, configured):
    from unittest.mock import Mock

    from vllm.model_executor.layers.mamba.gdn import qwen_gdn_linear_attn as gdn
    from vllm.v1.worker.gpu.spec_decode.tree import (
        DynamicTreeSpec,
        SpecTree,
        TreeTopology,
        verify_scope,
    )

    # Exercise the same model wrapper reached during serving and CUDA-graph capture.
    layer = object.__new__(gdn.QwenGatedDeltaNetAttention)
    torch.nn.Module.__init__(layer)
    layer._tree_configured = configured
    layer.activation = "silu"
    layer.kv_cache = (torch.empty(3, 1, 2), torch.empty(3))
    layer.conv1d = torch.nn.Conv1d(1, 1, 2, bias=False)
    post_conv = Mock()
    layer._forward_core_decode_spec_post_conv_fused_norm = post_conv
    x = torch.zeros(3, 1)
    linear_conv, tree_conv = Mock(return_value=x), Mock(return_value=x)
    monkeypatch.setattr(gdn, "causal_conv1d_update", linear_conv)
    monkeypatch.setattr(gdn, "causal_conv1d_update_tree", tree_conv)
    metadata = gdn.GDNAttentionMetadata(
        num_prefills=0,
        num_prefill_tokens=0,
        num_decodes=0,
        num_decode_tokens=0,
        num_spec_decodes=1,
        num_spec_decode_tokens=3,
        num_actual_tokens=3,
        spec_state_indices_tensor=torch.tensor([[0, 1, 2]]),
        spec_query_start_loc=torch.tensor([0, 3]),
        num_accepted_tokens=torch.tensor([1]),
    )
    static = SpecTree.parse([(0,), (1,)])
    dynamic = DynamicTreeSpec.parse("dynamic:2:2:2")
    topology = TreeTopology.empty(1, 3, 2, 2, "cpu")
    for tree, topo in ((static, None), (dynamic, topology), (None, None)):
        with verify_scope(tree, topo):
            layer._forward_core_decode_spec_fused_norm(x, x, x, x, x, metadata)
        if not configured:
            assert linear_conv.called
            tree_conv.assert_not_called()
            assert post_conv.call_args.kwargs["parents"] is None
        elif topo is not None:
            assert tree_conv.call_args.kwargs["tree_parent"] is topo.parent
            assert post_conv.call_args.kwargs["tree_anc"] is topo.anc
        else:
            expect = tuple(static.parent) if tree is not None else (-1, 0, 1)
            assert tree_conv.call_args.kwargs["parents"] == expect
            assert post_conv.call_args.kwargs["parents"] == (
                expect if tree is not None else None
            )
        linear_conv.reset_mock()
        tree_conv.reset_mock()
