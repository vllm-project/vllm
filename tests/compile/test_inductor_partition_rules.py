# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Regression tests for concat backing buffers across partitions."""

import threading
from collections.abc import Callable
from contextlib import ExitStack, nullcontext
from dataclasses import replace
from types import SimpleNamespace

import pytest
import sympy
import torch
import torch.nn.functional as F
from torch._inductor import config, ir
from torch._inductor.dependencies import StarDep, WeakDep
from torch._inductor.scheduler import PartitionType, Scheduler
from torch._inductor.utils import (
    CUDAGraphWrapperMetadata,
    PartitionFnType,
    _unstable_customized_partition_wrapper,
    set_customized_partition_wrappers,
)
from torch._inductor.virtualized import V
from torch.utils._ordered_set import OrderedSet

from vllm.compilation.partition_rules import (
    _propagate_cross_partition_concat_owners,
    _unwrap_non_owning_owner,
    inductor_partition_rule_context,
)


@pytest.mark.parametrize("splitting_ops", [None, [], ["test_vllm_73617::split_op"]])
@pytest.mark.parametrize("raise_error", [False, True])
def test_inductor_partition_rule_context_restores_state_on_normal_and_error_exit(
    splitting_ops: list[str] | None, raise_error: bool
) -> None:
    saved_signature = Scheduler.get_graph_partition_signature
    saved_ops = ["test_vllm_73617::existing_op"]

    with config.patch(custom_should_partition_ops=saved_ops):
        exit_check = pytest.raises(RuntimeError, match="compile failed")
        with (
            exit_check if raise_error else nullcontext(),
            inductor_partition_rule_context(splitting_ops),
        ):
            assert config.custom_should_partition_ops == (splitting_ops or saved_ops)
            assert (Scheduler.get_graph_partition_signature is saved_signature) == (
                not splitting_ops
            )
            if raise_error:
                raise RuntimeError("compile failed")

        assert config.custom_should_partition_ops == saved_ops
        assert Scheduler.get_graph_partition_signature is saved_signature


@pytest.mark.parametrize("outer_exits_first", [False, True])
def test_inductor_partition_rule_context_restores_overlapping_hooks(
    outer_exits_first: bool,
) -> None:
    saved_signature = Scheduler.get_graph_partition_signature
    saved_ops = config.custom_should_partition_ops
    ops_a = ["test_vllm_73617::split_op"]
    ops_b = ["test_vllm_73617::other_op"]

    # Contain the config override when exercising non-LIFO hook cleanup.
    with (
        config.patch(custom_should_partition_ops=saved_ops)
        if outer_exits_first
        else nullcontext(),
        ExitStack() as outer,
        ExitStack() as inner,
    ):
        outer.enter_context(inductor_partition_rule_context(ops_a))
        active_signature = Scheduler.get_graph_partition_signature
        assert active_signature is not saved_signature
        assert config.custom_should_partition_ops == ops_a

        inner.enter_context(inductor_partition_rule_context(ops_b))
        assert Scheduler.get_graph_partition_signature is active_signature
        assert config.custom_should_partition_ops == ops_b

        if outer_exits_first:
            outer.close()
        else:
            inner.close()
            assert config.custom_should_partition_ops == ops_a
        assert Scheduler.get_graph_partition_signature is active_signature

    assert Scheduler.get_graph_partition_signature is saved_signature
    assert config.custom_should_partition_ops == saved_ops


def test_inductor_partition_rule_context_allows_concurrent_threads_without_deadlock() -> (  # noqa: E501
    None
):
    saved_signature = Scheduler.get_graph_partition_signature
    saved_ops = config.custom_should_partition_ops
    ops_a = ["test_vllm_73617::split_op"]
    ops_b = ["test_vllm_73617::other_op"]
    worker_entered = threading.Event()
    parent_checked = threading.Event()
    worker_restored = threading.Event()
    worker_observations = []

    def run_worker() -> None:
        worker_saved_ops = config.custom_should_partition_ops
        with inductor_partition_rule_context(ops_b):
            worker_observations.append(
                (
                    config.custom_should_partition_ops,
                    Scheduler.get_graph_partition_signature,
                )
            )
            worker_entered.set()
            assert parent_checked.wait(timeout=5)
        assert config.custom_should_partition_ops == worker_saved_ops
        worker_restored.set()

    worker = threading.Thread(target=run_worker, daemon=True)
    with ExitStack() as cleanup, inductor_partition_rule_context(ops_a):
        active_signature = Scheduler.get_graph_partition_signature
        assert active_signature is not saved_signature

        worker.start()
        cleanup.callback(worker.join, timeout=5)
        try:
            assert worker_entered.wait(timeout=5)
            worker_ops, worker_signature = worker_observations[0]
            assert worker_ops == ops_b
            assert worker_signature is active_signature
            assert config.custom_should_partition_ops == ops_a
            assert Scheduler.get_graph_partition_signature is active_signature
        finally:
            parent_checked.set()

        worker.join(timeout=5)
        assert not worker.is_alive()
        assert worker_restored.is_set()
        assert config.custom_should_partition_ops == ops_a
        assert Scheduler.get_graph_partition_signature is active_signature

    assert config.custom_should_partition_ops == saved_ops
    assert Scheduler.get_graph_partition_signature is saved_signature


def test_unwrap_non_owning_owner_crosses_nested_views_and_storage_boxes() -> None:
    layout = ir.FixedLayout(torch.device("cpu"), torch.float32, [4])
    owner = ir.Buffer(name="buf_cat", layout=layout)
    inner = ir.ReinterpretView(data=ir.StorageBox(owner), layout=layout)
    outer = ir.ReinterpretView(data=ir.StorageBox(inner), layout=layout)
    view = ir.Buffer(name="buf_view", layout=ir.NonOwningLayout(outer))
    scheduler = SimpleNamespace(
        name_to_buf={"buf_view": SimpleNamespace(node=view)}, mutation_real_name={}
    )

    assert _unwrap_non_owning_owner(scheduler, "buf_view") == "buf_cat"


def _make_partition_node(
    *outputs: ir.Buffer,
    reads: tuple[StarDep | WeakDep, ...] = (),
    last_usage: tuple[str, ...] = (),
) -> SimpleNamespace:
    return SimpleNamespace(
        outputs_by_name={buf.get_name(): SimpleNamespace(node=buf) for buf in outputs},
        last_usage=OrderedSet(last_usage),
        read_writes=SimpleNamespace(reads=set(reads), writes=set()),
    )


@pytest.mark.parametrize(
    ("mid_touch", "graph_output"),
    [
        ("view", False),
        ("read", False),
        ("existing_input", False),
        ("aliased_input", False),
        (None, False),
        pytest.param("existing_input", True, id="live_graph_output"),
    ],
)
@pytest.mark.parametrize(
    "early_dep",
    [WeakDep(name="buf_cat_mutated", mutating_buf="other"), StarDep("buf_cat_mutated")],
    ids=["weak_dep", "read_only"],
)
def test_propagate_cross_partition_concat_owners_tracks_backing_buffer(
    mid_touch: str | None, graph_output: bool, early_dep: StarDep | WeakDep
) -> None:
    device = torch.device("cpu")
    rows = sympy.Symbol("s0", integer=True)
    inputs = {
        name: ir.Buffer(
            name=name, layout=ir.FixedLayout(device, torch.float32, [rows, 4])
        )
        for name in ("arg1", "arg0")
    }
    owner = ir.ConcatKernel(
        name="buf_cat",
        layout=ir.FixedLayout(device, torch.float32, [rows, 12]),
        inputs=[],
    )
    views = []
    for i in range(3):
        layout = ir.FixedLayout(device, torch.float32, [rows, 4], [12, 1], 4 * i)
        view = ir.ReinterpretView(data=ir.StorageBox(owner), layout=layout)
        views.append(ir.Buffer(name=f"buf_view{i}", layout=ir.NonOwningLayout(view)))

    first, mid, last = views
    if mid_touch is None:
        first_node = _make_partition_node(*views, owner, last_usage=("buf_cat",))
        mid_node, last_node = _make_partition_node(), _make_partition_node()
    else:
        first_node = _make_partition_node(first, last_usage=("buf_cat_mutated",))
        if mid_touch == "view":
            mid_node = _make_partition_node(mid)
        elif mid_touch == "read":
            mid_node = _make_partition_node(reads=(StarDep("buf_cat_mutated"),))
        elif mid_touch == "existing_input":
            mid_node = _make_partition_node(
                last_usage=("buf_cat", "buf_cat_mutated", "other")
            )
        else:
            mid_node = _make_partition_node()
        last_node = _make_partition_node(last, owner, last_usage=("buf_cat_mutated",))

    weak_read = (WeakDep(name="buf_cat_mutated", mutating_buf="other"),)
    partitions = [
        [_make_partition_node(reads=(early_dep,))],
        [first_node],
        [_make_partition_node(reads=weak_read)],
        [mid_node],
        [_make_partition_node()],
        [last_node],
    ]
    signatures = [
        ir.GraphPartitionSignature(
            symbol_inputs=OrderedSet(),
            input_nodes=dict(inputs),
            output_nodes=[first] if idx == 1 else [],
            input_deallocation=dict.fromkeys(inputs, False),
            skip_cudagraph=idx % 2 == 1,
            constant_names=[],
        )
        for idx in range(len(partitions))
    ]
    if mid_touch == "existing_input":
        signatures[3].input_nodes["buf_cat"] = owner
        signatures[3].input_deallocation["buf_cat"] = True
        signatures[3] = replace(signatures[3], symbol_inputs=OrderedSet([rows]))
    elif mid_touch == "aliased_input":
        signatures[3].input_nodes["buf_cat_mutated"] = owner
        signatures[3].input_deallocation["buf_cat_mutated"] = False
    buffers = {
        name: sbuf
        for partition in partitions
        for node in partition
        for name, sbuf in node.outputs_by_name.items()
    }
    name_to_node = inputs | {name: sbuf.node for name, sbuf in buffers.items()}
    refreshed = []

    def get_symbol_inputs(
        partition: list[SimpleNamespace], input_nodes: dict[str, ir.Buffer]
    ) -> OrderedSet[sympy.Symbol]:
        refreshed.append(partition)
        return OrderedSet(input_nodes["buf_cat"].get_size()[0].free_symbols)

    scheduler = SimpleNamespace(
        name_to_buf=buffers,
        get_name_to_nodes=lambda: name_to_node,
        get_graph_partition_symbol_inputs=get_symbol_inputs,
        mutation_real_name={"buf_cat_mutated": "buf_cat"},
    )
    graph = SimpleNamespace(
        graph_inputs=inputs,
        constants={},
        removed_buffers=set(),
        get_output_names=lambda: ["buf_cat_mutated"] if graph_output else [],
    )
    with V.set_graph_handler(graph):
        result = _propagate_cross_partition_concat_owners(
            scheduler, partitions, signatures
        )

    assert result[0].output_nodes == []
    if mid_touch is None:
        assert refreshed == []
        assert result[1].output_nodes == [first]
        assert all(list(sig.input_nodes) == list(inputs) for sig in result)
    else:
        if mid_touch == "existing_input":
            assert refreshed == [partitions[5]]
            assert isinstance(mid_node.last_usage, OrderedSet)
            assert mid_node.last_usage == OrderedSet(["other"])
        else:
            assert refreshed == [partitions[3], partitions[5]]
        assert first_node.last_usage == OrderedSet()
        assert last_node.last_usage == OrderedSet()
        assert result[1].output_nodes == [first, owner]
        assert result[3].output_nodes == [owner]
        assert result[5].output_nodes == ([owner] if graph_output else [])
        for idx, freed in ((3, False), (5, not graph_output)):
            sig = result[idx]
            expected_inputs = ["arg1", "arg0"]
            if idx == 3 and mid_touch == "aliased_input":
                expected_inputs.append("buf_cat_mutated")
            assert list(sig.input_nodes) == [*expected_inputs, "buf_cat"]
            assert sig.input_nodes["buf_cat"] is owner
            assert sig.input_deallocation["buf_cat"] is freed
            assert sig.symbol_inputs == OrderedSet([rows])
        for idx in (0, 1, 2, 4):
            assert list(result[idx].input_nodes) == ["arg1", "arg0"]
            assert not result[idx].symbol_inputs

    for sig in result:
        assert list(sig.input_nodes) == list(sig.input_deallocation)
        names = [node.get_name() for node in sig.output_nodes]
        assert len(names) == len(set(names))


@pytest.mark.parametrize(
    ("existing_input", "touch_order", "graph_output"),
    [
        pytest.param(False, None, False, id="new_input"),
        pytest.param(True, None, False, id="existing_input_and_outputs"),
        pytest.param(False, "owner_first", False, id="stale_last_usage"),
        pytest.param(False, "owner_first", True, id="live_graph_output"),
        pytest.param(False, "view_first", False, id="view_read_after_owner"),
    ],
)
def test_propagate_cross_partition_concat_owners_reconciles_final_touch(
    existing_input: bool, touch_order: str | None, graph_output: bool
) -> None:
    layout = ir.FixedLayout(torch.device("cpu"), torch.float32, [4])
    owner = ir.ConcatKernel(name="buf_cat", layout=layout, inputs=[])
    alias = ir.Buffer(name="buf_cat_mutated", layout=layout)
    view_layout = ir.NonOwningLayout(
        ir.ReinterpretView(data=ir.StorageBox(owner), layout=layout)
    )
    first_view = ir.Buffer(name="buf_view0", layout=view_layout)
    last_view = ir.Buffer(name="buf_view1", layout=view_layout)
    first_node = _make_partition_node(owner, first_view, last_usage=("buf_cat",))
    last_node = _make_partition_node(last_view)
    read_node = _make_partition_node(
        reads=(StarDep("buf_cat"),), last_usage=("buf_cat", "other")
    )
    last_partition = [last_node]
    if touch_order == "owner_first":
        last_partition.insert(0, read_node)
    elif touch_order == "view_first":
        last_partition.extend(
            [read_node, _make_partition_node(reads=(StarDep(last_view.get_name()),))]
        )
    partitions = [[first_node], last_partition]
    first_sig = ir.GraphPartitionSignature(
        symbol_inputs=OrderedSet(),
        input_nodes={},
        output_nodes=[first_view],
        input_deallocation={},
        skip_cudagraph=False,
        constant_names=[],
    )
    last_sig = replace(
        first_sig,
        input_nodes={"buf_cat": owner} if existing_input else {},
        output_nodes=[last_view, owner, alias] if existing_input else [last_view],
        input_deallocation={"buf_cat": False} if existing_input else {},
    )
    buffers = first_node.outputs_by_name | last_node.outputs_by_name
    scheduler = SimpleNamespace(
        name_to_buf=buffers,
        get_name_to_nodes=lambda: {name: sbuf.node for name, sbuf in buffers.items()},
        get_graph_partition_symbol_inputs=lambda _nodes, _inputs: OrderedSet(),
        mutation_real_name={"buf_cat_mutated": "buf_cat"},
    )
    graph = SimpleNamespace(
        graph_inputs={},
        constants={},
        removed_buffers=set(),
        get_output_names=lambda: ["buf_cat"] if graph_output else [],
    )
    with V.set_graph_handler(graph):
        first_sig, last_sig = _propagate_cross_partition_concat_owners(
            scheduler, partitions, [first_sig, last_sig]
        )

    assert first_node.last_usage == OrderedSet()
    assert first_sig.output_nodes == [first_view, owner]
    if touch_order is not None:
        assert isinstance(read_node.last_usage, OrderedSet)
        assert read_node.last_usage == OrderedSet(["other"])
    assert last_node.last_usage == OrderedSet()
    assert last_sig.input_nodes["buf_cat"] is owner
    assert last_sig.input_deallocation["buf_cat"] is (not graph_output)
    assert last_sig.output_nodes == (
        [last_view, owner] if graph_output else [last_view]
    )


def _assert_ownership_unchanged(owner: ir.Buffer, *, propagated: bool) -> None:
    name = owner.get_name()
    view = ir.ReinterpretView(data=ir.StorageBox(owner), layout=owner.layout)
    alias = ir.Buffer(name="buf_view", layout=ir.NonOwningLayout(view))
    first, last = (alias, owner) if propagated else (owner, alias)
    nodes = [
        _make_partition_node(first, last_usage=(name,)),
        _make_partition_node(reads=(StarDep(name),), last_usage=(name,)),
        _make_partition_node(last, last_usage=(name,)),
    ]
    buffers = nodes[0].outputs_by_name | nodes[2].outputs_by_name
    scheduler = SimpleNamespace(
        name_to_buf=buffers,
        get_name_to_nodes=lambda: {key: buf.node for key, buf in buffers.items()},
        get_graph_partition_symbol_inputs=lambda _nodes, _inputs: pytest.fail(
            "unexpected symbol refresh"
        ),
        mutation_real_name={},
    )
    graph = SimpleNamespace(
        graph_inputs={},
        constants={},
        removed_buffers=set(),
        get_output_names=lambda: [],
    )

    signatures = [
        ir.GraphPartitionSignature(
            symbol_inputs=OrderedSet(),
            input_nodes={name: owner} if propagated and idx else {},
            output_nodes=[owner] if idx == 0 else [],
            input_deallocation={name: False} if propagated and idx else {},
            skip_cudagraph=False,
            constant_names=[],
        )
        for idx in range(len(nodes))
    ]
    original = signatures.copy()
    usages = [node.last_usage for node in nodes]
    with V.set_graph_handler(graph):
        result = _propagate_cross_partition_concat_owners(
            scheduler, [[node] for node in nodes], signatures
        )

    assert result is signatures
    for idx, node in enumerate(nodes):
        sig = result[idx]
        assert sig is original[idx]
        assert sig.input_nodes == ({name: owner} if propagated and idx else {})
        assert sig.output_nodes == ([owner] if idx == 0 else [])
        assert sig.input_deallocation == ({name: False} if propagated and idx else {})
        assert sig.symbol_inputs == OrderedSet()
        assert sig.skip_cudagraph is False
        assert sig.constant_names == []
        assert node.last_usage is usages[idx]
        assert node.last_usage == OrderedSet([name])


def test_propagate_cross_partition_concat_owners_ignores_non_concat_non_owning_owner() -> (  # noqa: E501
    None
):
    layout = ir.FixedLayout(torch.device("cpu"), torch.float32, [4])
    _assert_ownership_unchanged(ir.Buffer(name="buf", layout=layout), propagated=False)


def test_propagate_cross_partition_concat_owners_noop_when_already_propagated() -> None:
    layout = ir.FixedLayout(torch.device("cpu"), torch.float32, [4])
    owner = ir.ConcatKernel(name="buf_cat", layout=layout, inputs=[])
    _assert_ownership_unchanged(owner, propagated=True)


@torch.library.custom_op(
    "test_vllm_73617::split_op", mutates_args=(), tags=(torch.Tag.flexible_layout,)
)
def _split_op(x: torch.Tensor) -> torch.Tensor:
    return x.clone(memory_format=torch.contiguous_format)


@torch.library.custom_op("test_vllm_73617::consumer_op", mutates_args=())
def _consumer_op(x: torch.Tensor) -> torch.Tensor:
    return x.clone(memory_format=torch.contiguous_format)


@_split_op.register_fake
@_consumer_op.register_fake
def _fake_clone(x: torch.Tensor) -> torch.Tensor:
    return torch.empty_like(x, memory_format=torch.contiguous_format)


def _compile_with_poisoned_allocations(
    fn: Callable[[torch.Tensor], torch.Tensor | tuple[torch.Tensor, ...]],
    x: torch.Tensor,
    monkeypatch: pytest.MonkeyPatch,
    *,
    combo_kernels: bool,
    poison: float,
    poisoned_shape: tuple[int, ...],
    expected_writers: list[int] | None = None,
) -> tuple[torch.Tensor | tuple[torch.Tensor, ...], int]:
    from torch._C._dynamo import guards

    partition_counts: list[int] = []
    poisoned_allocations = 0
    forwarded_buffers: dict[str, list[int]] = {}

    def inspect_signatures(
        scheduler: Scheduler,
        partitions: list[PartitionType],
        skip_cudagraphs: list[bool],
    ) -> list[ir.GraphPartitionSignature]:
        signatures = get_signature(scheduler, partitions, skip_cudagraphs)
        writers: dict[str, list[int]] = {}
        for idx, partition in enumerate(partitions):
            aliases = {
                name
                for node in partition
                for buf in node.get_outputs()
                for name in buf.get_aliases()
            }
            for name in aliases:
                writers.setdefault(name, []).append(idx)

        for name, parts in writers.items():
            if len(parts) < 2:
                continue
            first, *later = parts
            for buf in signatures[first].output_nodes:
                if (
                    isinstance(buf, ir.ConcatKernel)
                    and buf.get_name() == name
                    and tuple(buf.get_size()) == poisoned_shape
                ):
                    assert all(
                        signatures[idx].input_nodes[name] is buf for idx in later
                    )
                    forwarded_buffers[name] = parts
        return signatures

    def wrapper(
        partition: PartitionFnType, metadata: CUDAGraphWrapperMetadata
    ) -> PartitionFnType:
        partition_counts.append(metadata.num_partitions)
        return partition

    empty_strided = guards._empty_strided_cuda

    def poisoned_empty_strided(
        size: tuple[int, ...], stride: tuple[int, ...], dtype: torch.dtype
    ) -> torch.Tensor:
        nonlocal poisoned_allocations
        buffer = empty_strided(size, stride, dtype)
        if size == poisoned_shape and buffer.is_floating_point():
            poisoned_allocations += 1
            buffer.fill_(poison)
        return buffer

    saved_wrapper = _unstable_customized_partition_wrapper.wrapper
    set_customized_partition_wrappers(wrapper)
    try:
        with (
            config.patch(
                graph_partition=True,
                combo_kernels=combo_kernels,
                benchmark_combo_kernel=False,
                force_disable_caches=True,
                **{"triton.cudagraphs": False},
            ),
            inductor_partition_rule_context(["test_vllm_73617::split_op"]),
            monkeypatch.context() as hooks,
        ):
            get_signature = Scheduler.get_graph_partition_signature
            hooks.setattr(
                Scheduler, "get_graph_partition_signature", inspect_signatures
            )
            hooks.setattr(guards, "_empty_strided_cuda", poisoned_empty_strided)
            out = torch.compile(fn, backend="inductor", fullgraph=True, dynamic=False)(
                x
            )
    finally:
        set_customized_partition_wrappers(saved_wrapper)

    assert poisoned_allocations > 0
    if expected_writers is not None:
        assert poisoned_allocations == 1
        assert list(forwarded_buffers.values()) == [expected_writers]
    if combo_kernels:
        assert forwarded_buffers, "Inductor did not forward a padded backing buffer"
    assert partition_counts == [len(partition_counts)] * len(partition_counts)
    return out, len(partition_counts)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_cross_partition_concat_non_owning_layout_cuda(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fn(x: torch.Tensor) -> torch.Tensor:
        a = x * 2.0 + 1.0
        s = _split_op(a)
        b = s * 3.0 - 1.0
        cat = torch.cat([a, b], dim=-1)
        return _consumer_op(cat)

    x = torch.arange(4096, device="cuda", dtype=torch.float32)
    out, num_partitions = _compile_with_poisoned_allocations(
        fn,
        x,
        monkeypatch,
        combo_kernels=False,
        poison=777.0,
        poisoned_shape=(8192,),
    )

    assert num_partitions >= 2
    assert isinstance(out, torch.Tensor)
    assert torch.allclose(out, fn(x), rtol=0, atol=0)


def _three_layer_pad_tails(x: torch.Tensor) -> tuple[torch.Tensor, ...]:
    residual = hidden = x
    tails = []
    for layer in range(3):
        residual = residual + hidden
        normed = residual * torch.rsqrt(residual.square().mean(-1, True) + 1e-6)
        padded = F.pad(normed, (0, 192), value=0.0)
        consumed = _consumer_op(padded)
        tails.append(consumed[:, 2880:])
        if layer < 2:
            hidden = _split_op(consumed[:, :2880])
    return tuple(tails)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_combo_kernels_pad_across_partitions_cuda(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    x = torch.ones((32, 2880), device="cuda", dtype=torch.float32)
    tails, num_partitions = _compile_with_poisoned_allocations(
        _three_layer_pad_tails,
        x,
        monkeypatch,
        combo_kernels=True,
        poison=float("nan"),
        poisoned_shape=(32, 3072),
    )

    assert num_partitions >= 3
    assert isinstance(tails, tuple) and len(tails) == 3
    for tail in tails:
        assert torch.equal(tail, torch.zeros_like(tail))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_cross_partition_three_way_concat_cuda(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fn(x: torch.Tensor) -> torch.Tensor:
        a = (x * 2).sum(0, keepdim=True)
        b = _split_op(x * a)
        c = (b * 3).sum(0, keepdim=True)
        d = _split_op(x * c)
        e = (d * 4).sum(0, keepdim=True)
        return torch.cat([a, c, e])

    x = torch.ones((64, 128), device="cuda", dtype=torch.float32)
    out, num_partitions = _compile_with_poisoned_allocations(
        fn,
        x,
        monkeypatch,
        combo_kernels=False,
        poison=float("nan"),
        poisoned_shape=(3, 128),
        expected_writers=[0, 2, 4],
    )

    assert num_partitions >= 3
    assert isinstance(out, torch.Tensor)
    assert torch.equal(out, fn(x))
