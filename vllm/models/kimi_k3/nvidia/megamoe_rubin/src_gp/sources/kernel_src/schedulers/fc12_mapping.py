"""FC12 work-tile ABI and grouped or phase-interleaved task mapping."""

import dataclasses
from enum import IntEnum
from typing import List, Optional, Tuple

import cutlass
import cutlass.cute as cute
from cutlass._mlir import ir
from cutlass.cutlass_dsl import Boolean, Int32, extract_mlir_values, new_from_mlir_values

from ...helpers.iket_compat import iket
from ...helpers.utils import padded_expert_rows
from .base import SchedulerWorkTileBase


phase_bits = 16
phase_mask = (1 << phase_bits) - 1
peek_ready_bit = 1 << phase_bits






class Fc12WorkTileState(IntEnum):
    """Sentinel values carried in the expert index field."""

    Done = -1


class BlockPhase(IntEnum):
    """FC1/FC2 phase of one fused work tile; ``SharedLinear1/2`` are the shared expert's tiles on the same ABI."""

    None_ = 0
    Linear1 = 1
    Linear2 = 2
    SharedLinear1 = 3
    SharedLinear2 = 4


@dataclasses.dataclass(frozen=True)
class SwapAbFc12WorkTileInfo(SchedulerWorkTileBase):
    """Eight-field work tile for the swap-AB FC12 orientation."""

    storage_field_count = 8

    expert_idx: Int32
    tile_m_idx: Int32
    tile_n_idx: Int32
    cumulative_data_physical_row: Int32
    cumulative_sf_physical_row: Int32
    cumulative_token_block_count: Int32
    valid_tokens_in_cta_tile: Int32
    phase_and_flags: Int32

    @property
    def is_valid_tile(self):
        return self.expert_idx >= Int32(0)

    @property
    def phase(self) -> Int32:
        return self.phase_and_flags & Int32(phase_mask)

    @property
    def peek_ready(self):
        return self.phase_and_flags >= Int32(peek_ready_bit)

    def __extract_mlir_values__(self) -> List[ir.Value]:
        values: List[ir.Value] = []
        for field in (
            self.expert_idx,
            self.tile_m_idx,
            self.tile_n_idx,
            self.cumulative_data_physical_row,
            self.cumulative_sf_physical_row,
            self.cumulative_token_block_count,
            self.valid_tokens_in_cta_tile,
            self.phase_and_flags,
        ):
            values.extend(extract_mlir_values(field))
        return values

    def __new_from_mlir_values__(self, values: List[ir.Value]) -> "SwapAbFc12WorkTileInfo":
        if len(values) != self.storage_field_count:
            raise ValueError(
                f"SwapAbFc12WorkTileInfo expects {self.storage_field_count} MLIR values, got {len(values)}."
            )
        fields = (
            self.expert_idx,
            self.tile_m_idx,
            self.tile_n_idx,
            self.cumulative_data_physical_row,
            self.cumulative_sf_physical_row,
            self.cumulative_token_block_count,
            self.valid_tokens_in_cta_tile,
            self.phase_and_flags,
        )
        rebuilt = [new_from_mlir_values(field, [value]) for field, value in zip(fields, values)]
        return type(self)(*rebuilt)

    def to_rmem(self) -> cute.Tensor:
        registers = cute.make_rmem_tensor((self.storage_field_count,), cutlass.Int32)
        registers[0] = self.expert_idx
        registers[1] = self.tile_m_idx
        registers[2] = self.tile_n_idx
        registers[3] = self.cumulative_data_physical_row
        registers[4] = self.cumulative_sf_physical_row
        registers[5] = self.cumulative_token_block_count
        registers[6] = self.valid_tokens_in_cta_tile
        registers[7] = self.phase_and_flags
        return registers

    @classmethod
    def from_rmem(cls, registers: cute.Tensor) -> "SwapAbFc12WorkTileInfo":
        return cls(
            expert_idx=registers[0],
            tile_m_idx=registers[1],
            tile_n_idx=registers[2],
            cumulative_data_physical_row=registers[3],
            cumulative_sf_physical_row=registers[4],
            cumulative_token_block_count=registers[5],
            valid_tokens_in_cta_tile=registers[6],
            phase_and_flags=registers[7],
        )


@dataclasses.dataclass(frozen=True)
class NonSwapAbFc12WorkTileInfo(SchedulerWorkTileBase):
    """Eight-field work tile for the non-swap-AB FC12 orientation."""

    storage_field_count = 8

    expert_idx: Int32
    tile_m_idx: Int32
    tile_n_idx: Int32
    cumulative_data_physical_row: Int32
    cumulative_sf_physical_row: Int32
    cumulative_token_block_count: Int32
    valid_tokens_in_cta_cluster_tile: Int32
    phase_and_flags: Int32

    @property
    def is_valid_tile(self):
        return self.expert_idx >= Int32(0)

    @property
    def phase(self) -> Int32:
        return self.phase_and_flags & Int32(phase_mask)

    @property
    def peek_ready(self):
        return self.phase_and_flags >= Int32(peek_ready_bit)

    @property
    def valid_tokens_in_cta_tile(self) -> Int32:
        return self.valid_tokens_in_cta_cluster_tile >> Int32(16)

    @property
    def valid_tokens_in_cluster_tile(self) -> Int32:
        return self.valid_tokens_in_cta_cluster_tile & Int32(0xFFFF)

    def __extract_mlir_values__(self) -> List[ir.Value]:
        values: List[ir.Value] = []
        for field in (
            self.expert_idx,
            self.tile_m_idx,
            self.tile_n_idx,
            self.cumulative_data_physical_row,
            self.cumulative_sf_physical_row,
            self.cumulative_token_block_count,
            self.valid_tokens_in_cta_cluster_tile,
            self.phase_and_flags,
        ):
            values.extend(extract_mlir_values(field))
        return values

    def __new_from_mlir_values__(self, values: List[ir.Value]) -> "NonSwapAbFc12WorkTileInfo":
        if len(values) != self.storage_field_count:
            raise ValueError(
                f"NonSwapAbFc12WorkTileInfo expects {self.storage_field_count} MLIR values, got {len(values)}."
            )
        fields = (
            self.expert_idx,
            self.tile_m_idx,
            self.tile_n_idx,
            self.cumulative_data_physical_row,
            self.cumulative_sf_physical_row,
            self.cumulative_token_block_count,
            self.valid_tokens_in_cta_cluster_tile,
            self.phase_and_flags,
        )
        rebuilt = [new_from_mlir_values(field, [value]) for field, value in zip(fields, values)]
        return type(self)(*rebuilt)

    def to_rmem(self) -> cute.Tensor:
        registers = cute.make_rmem_tensor((self.storage_field_count,), cutlass.Int32)
        registers[0] = self.expert_idx
        registers[1] = self.tile_m_idx
        registers[2] = self.tile_n_idx
        registers[3] = self.cumulative_data_physical_row
        registers[4] = self.cumulative_sf_physical_row
        registers[5] = self.cumulative_token_block_count
        registers[6] = self.valid_tokens_in_cta_cluster_tile
        registers[7] = self.phase_and_flags
        return registers

    @classmethod
    def from_rmem(cls, registers: cute.Tensor) -> "NonSwapAbFc12WorkTileInfo":
        return cls(
            expert_idx=registers[0],
            tile_m_idx=registers[1],
            tile_n_idx=registers[2],
            cumulative_data_physical_row=registers[3],
            cumulative_sf_physical_row=registers[4],
            cumulative_token_block_count=registers[5],
            valid_tokens_in_cta_cluster_tile=registers[6],
            phase_and_flags=registers[7],
        )


class _Fc12TaskCursorState:
    """Register-resident cursor for the FC12 group/phase/expert state machine."""

    def __init__(
        self,
        current_group_first_expert: Int32,
        current_group_last_expert_exclusive: Int32,
        current_phase: Int32,
        current_expert_idx: Int32,
        current_expert_tile_start: Int32,
        current_expert_tile_end: Int32,
        current_group_fc1_subphase_end: Int32,
        current_group_end: Int32,
        cumulative_fc1_tiles_at_group_end: Int32,
        cumulative_fc2_tiles_at_group_end: Int32,
        current_data_cumulative: Int32,
        current_sf_cumulative: Int32,
        current_token_block_cumulative: Int32,
        group_start_data_cumulative: Int32,
        group_start_sf_cumulative: Int32,
        group_start_token_block_cumulative: Int32,
        current_token_block_count: Int32,
        current_expert_token_count: Int32,
    ) -> None:
        self.current_group_first_expert = current_group_first_expert
        self.current_group_last_expert_exclusive = current_group_last_expert_exclusive
        self.current_phase = current_phase
        self.current_expert_idx = current_expert_idx
        self.current_expert_tile_start = current_expert_tile_start
        self.current_expert_tile_end = current_expert_tile_end
        self.current_group_fc1_subphase_end = current_group_fc1_subphase_end
        self.current_group_end = current_group_end
        self.cumulative_fc1_tiles_at_group_end = cumulative_fc1_tiles_at_group_end
        self.cumulative_fc2_tiles_at_group_end = cumulative_fc2_tiles_at_group_end
        self.current_data_cumulative = current_data_cumulative
        self.current_sf_cumulative = current_sf_cumulative
        self.current_token_block_cumulative = current_token_block_cumulative
        self.group_start_data_cumulative = group_start_data_cumulative
        self.group_start_sf_cumulative = group_start_sf_cumulative
        self.group_start_token_block_cumulative = group_start_token_block_cumulative
        self.current_token_block_count = current_token_block_count
        self.current_expert_token_count = current_expert_token_count

    def __extract_mlir_values__(self) -> List[ir.Value]:
        values: List[ir.Value] = []
        for field in self._fields():
            values.extend(extract_mlir_values(field))
        return values

    def __new_from_mlir_values__(self, values: List[ir.Value]) -> "_Fc12TaskCursorState":
        value_index = 0
        rebuilt = []
        for field in self._fields():
            field_value_count = len(extract_mlir_values(field))
            rebuilt.append(new_from_mlir_values(field, values[value_index : value_index + field_value_count]))
            value_index += field_value_count
        if value_index != len(values):
            raise ValueError(
                f"_Fc12TaskCursorState MLIR value count mismatch: consumed {value_index}, got {len(values)}."
            )
        return type(self)(*rebuilt)

    def _fields(self) -> Tuple:
        return (
            self.current_group_first_expert,
            self.current_group_last_expert_exclusive,
            self.current_phase,
            self.current_expert_idx,
            self.current_expert_tile_start,
            self.current_expert_tile_end,
            self.current_group_fc1_subphase_end,
            self.current_group_end,
            self.cumulative_fc1_tiles_at_group_end,
            self.cumulative_fc2_tiles_at_group_end,
            self.current_data_cumulative,
            self.current_sf_cumulative,
            self.current_token_block_cumulative,
            self.group_start_data_cumulative,
            self.group_start_sf_cumulative,
            self.group_start_token_block_cumulative,
            self.current_token_block_count,
            self.current_expert_token_count,
        )


class Fc12TaskMappingState:
    """Runtime inputs and cursor for monotonic FC12 linear-ID mapping."""

    def __init__(
        self,
        expert_count,
        mapping_cta_tile_shape_mnk: Tuple[int, int, int],
        mapping_cluster_shape_mn: Tuple[int, int],
        group_hint: int,
        token_padding_block: int,
        sf_padding_block: int,
        is_swap_ab: bool,
        expert_token_sizes: Optional[cute.Tensor],
        expert_token_prefix_sum: Optional[cute.Tensor],
        cursor_state: _Fc12TaskCursorState,
        num_fc1_intermediate_blocks,
        num_fc2_hidden_blocks,
        raster_group_n: int | Tuple[int, int] = 0,
    ) -> None:
        phase_raster_group_n(raster_group_n)
        self.raster_group_n = tuple(raster_group_n) if isinstance(raster_group_n, list) else raster_group_n
        self.expert_count = expert_count
        self.mapping_cta_tile_shape_mnk = mapping_cta_tile_shape_mnk
        self.mapping_cluster_shape_mn = mapping_cluster_shape_mn
        self.group_hint = group_hint
        self.token_padding_block = token_padding_block
        self.sf_padding_block = sf_padding_block
        self.is_swap_ab = is_swap_ab
        self.expert_token_sizes = expert_token_sizes
        self.expert_token_prefix_sum = expert_token_prefix_sum
        self.cursor_state = cursor_state
        self.num_fc1_intermediate_blocks = num_fc1_intermediate_blocks
        self.num_fc2_hidden_blocks = num_fc2_hidden_blocks

    @property
    def mapping_cluster_tile_m(self) -> int:
        return self.mapping_cta_tile_shape_mnk[0] * self.mapping_cluster_shape_mn[0]

    def __extract_mlir_values__(self) -> List[ir.Value]:
        values: List[ir.Value] = []
        if isinstance(self.expert_count, Int32):
            values.extend(extract_mlir_values(self.expert_count))
        token_counts = self.expert_token_sizes if self.expert_token_sizes is not None else self.expert_token_prefix_sum
        values.extend(extract_mlir_values(token_counts))
        values.extend(extract_mlir_values(self.cursor_state))
        if isinstance(self.num_fc1_intermediate_blocks, Int32):
            values.extend(extract_mlir_values(self.num_fc1_intermediate_blocks))
        if isinstance(self.num_fc2_hidden_blocks, Int32):
            values.extend(extract_mlir_values(self.num_fc2_hidden_blocks))
        return values

    def __new_from_mlir_values__(self, values: List[ir.Value]) -> "Fc12TaskMappingState":
        value_index = 0

        def rebuild(field):
            nonlocal value_index
            field_value_count = len(extract_mlir_values(field))
            result = new_from_mlir_values(field, values[value_index : value_index + field_value_count])
            value_index += field_value_count
            return result

        expert_count = rebuild(self.expert_count) if isinstance(self.expert_count, Int32) else self.expert_count
        if self.expert_token_sizes is not None:
            expert_token_sizes = rebuild(self.expert_token_sizes)
            expert_token_prefix_sum = None
        else:
            expert_token_sizes = None
            expert_token_prefix_sum = rebuild(self.expert_token_prefix_sum)
        result = type(self)(
            expert_count=expert_count,
            mapping_cta_tile_shape_mnk=self.mapping_cta_tile_shape_mnk,
            mapping_cluster_shape_mn=self.mapping_cluster_shape_mn,
            group_hint=self.group_hint,
            token_padding_block=self.token_padding_block,
            sf_padding_block=self.sf_padding_block,
            is_swap_ab=self.is_swap_ab,
            expert_token_sizes=expert_token_sizes,
            expert_token_prefix_sum=expert_token_prefix_sum,
            cursor_state=rebuild(self.cursor_state),
            num_fc1_intermediate_blocks=(
                rebuild(self.num_fc1_intermediate_blocks)
                if isinstance(self.num_fc1_intermediate_blocks, Int32)
                else self.num_fc1_intermediate_blocks
            ),
            num_fc2_hidden_blocks=(
                rebuild(self.num_fc2_hidden_blocks)
                if isinstance(self.num_fc2_hidden_blocks, Int32)
                else self.num_fc2_hidden_blocks
            ),
            raster_group_n=self.raster_group_n,
        )
        if value_index != len(values):
            raise ValueError(
                f"Fc12TaskMappingState MLIR value count mismatch: consumed {value_index}, got {len(values)}."
            )
        return result


@cute.jit
def create_fc12_task_mapping_state(
    *,
    expert_count,
    intermediate_gateup_size,
    hidden_size,
    mapping_cta_tile_shape_mnk: Tuple[int, int, int],
    mapping_cluster_shape_mn: Tuple[int, int],
    group_hint: int,
    token_padding_block: int,
    sf_padding_block: int,
    is_swap_ab: bool,
    expert_token_sizes: Optional[cute.Tensor],
    expert_token_prefix_sum: Optional[cute.Tensor],
    raster_group_n: int | Tuple[int, int] = 0,
) -> Fc12TaskMappingState:
    """Create the register-resident state for one CTA's FC12 mapper."""
    cursor_state = _make_initial_fc12_cursor()
    mapping_cluster_tile_n = mapping_cluster_shape_mn[1] * mapping_cta_tile_shape_mnk[1]
    num_fc1_intermediate_blocks = (intermediate_gateup_size + mapping_cluster_tile_n - 1) // mapping_cluster_tile_n
    num_fc2_hidden_blocks = (hidden_size + mapping_cluster_tile_n - 1) // mapping_cluster_tile_n
    return Fc12TaskMappingState(
        expert_count=expert_count,
        mapping_cta_tile_shape_mnk=mapping_cta_tile_shape_mnk,
        mapping_cluster_shape_mn=mapping_cluster_shape_mn,
        group_hint=group_hint,
        token_padding_block=token_padding_block,
        sf_padding_block=sf_padding_block,
        is_swap_ab=is_swap_ab,
        expert_token_sizes=expert_token_sizes,
        expert_token_prefix_sum=expert_token_prefix_sum,
        cursor_state=cursor_state,
        num_fc1_intermediate_blocks=num_fc1_intermediate_blocks,
        num_fc2_hidden_blocks=num_fc2_hidden_blocks,
        raster_group_n=raster_group_n,
    )


def _make_initial_fc12_cursor() -> _Fc12TaskCursorState:
    """Cursor positioned before the first group; the mapper seeks forward from here."""
    return _Fc12TaskCursorState(
        current_group_first_expert=Int32(0),
        current_group_last_expert_exclusive=Int32(0),
        current_phase=Int32(BlockPhase.Linear1),
        current_expert_idx=Int32(-1),
        current_expert_tile_start=Int32(0),
        current_expert_tile_end=Int32(0),
        current_group_fc1_subphase_end=Int32(0),
        current_group_end=Int32(0),
        cumulative_fc1_tiles_at_group_end=Int32(0),
        cumulative_fc2_tiles_at_group_end=Int32(0),
        current_data_cumulative=Int32(0),
        current_sf_cumulative=Int32(0),
        current_token_block_cumulative=Int32(0),
        group_start_data_cumulative=Int32(0),
        group_start_sf_cumulative=Int32(0),
        group_start_token_block_cumulative=Int32(0),
        current_token_block_count=Int32(0),
        current_expert_token_count=Int32(0),
    )


@cute.jit
def rewind_fc12_mapping_cursor(mapping_state: Fc12TaskMappingState) -> Fc12TaskMappingState:
    """Restart the forward-only cursor so a lower linear ID (a non-monotonic CLC ticket) can be mapped."""
    mapping_state.cursor_state = _make_initial_fc12_cursor()
    return mapping_state


@cute.jit
def _warp_inclusive_sum(value: Int32, lane_idx: Int32) -> Int32:
    inclusive = value
    for step_log in cutlass.range_constexpr(5):
        step = Int32(1 << step_log)
        previous = Int32(cute.arch.shuffle_sync(inclusive, lane_idx - step))
        if lane_idx >= step:
            inclusive = inclusive + previous
    return inclusive


@cute.jit
def _first_matching_lane(predicate) -> Int32:
    mask = Int32(cute.arch.vote_ballot_sync(predicate))
    first_lane = Int32(-1)
    if mask != Int32(0):
        lowbit = mask & (-mask)
        first_lane = Int32(cute.arch.popc(lowbit - Int32(1)))
    return first_lane


@cute.jit
def _load_expert_batch_metrics(
    mapping_state: Fc12TaskMappingState, batch_base: Int32, active_begin: Int32, active_end: Int32, lane_idx: Int32
) -> Tuple[Int32, Int32, Int32, Int32, Int32, Int32, Int32]:
    expert_idx = batch_base + lane_idx
    token_count = Int32(0)
    if cutlass.const_expr(mapping_state.expert_token_sizes is not None):
        if expert_idx < mapping_state.expert_count:
            token_count = mapping_state.expert_token_sizes[expert_idx]
    else:
        prefix_end = Int32(0)
        if expert_idx < mapping_state.expert_count:
            prefix_end = mapping_state.expert_token_prefix_sum[expert_idx]
        prefix_begin = Int32(cute.arch.shuffle_sync(prefix_end, lane_idx - Int32(1)))
        if lane_idx == Int32(0):
            prefix_begin = Int32(0)
            if batch_base > Int32(0):
                prefix_begin = mapping_state.expert_token_prefix_sum[batch_base - Int32(1)]
        token_count = prefix_end - prefix_begin
    if (expert_idx < active_begin) | (expert_idx >= active_end):
        token_count = Int32(0)
    token_blocks = (token_count + Int32(mapping_state.mapping_cluster_tile_m - 1)) // Int32(
        mapping_state.mapping_cluster_tile_m
    )
    data_rows = padded_expert_rows(token_count, Int32(mapping_state.token_padding_block))
    sf_rows = padded_expert_rows(token_count, Int32(mapping_state.sf_padding_block))
    fc1_tiles = token_blocks * mapping_state.num_fc1_intermediate_blocks
    fc2_tiles = token_blocks * mapping_state.num_fc2_hidden_blocks
    return expert_idx, token_count, token_blocks, data_rows, sf_rows, fc1_tiles, fc2_tiles


def make_fc12_done_tile(is_swap_ab: bool) -> SchedulerWorkTileBase:
    """Build the terminal work tile for either FC12 orientation."""
    if cutlass.const_expr(is_swap_ab):
        return SwapAbFc12WorkTileInfo(
            expert_idx=Int32(Fc12WorkTileState.Done),
            tile_m_idx=Int32(0),
            tile_n_idx=Int32(0),
            cumulative_data_physical_row=Int32(0),
            cumulative_sf_physical_row=Int32(0),
            cumulative_token_block_count=Int32(0),
            valid_tokens_in_cta_tile=Int32(0),
            phase_and_flags=Int32(BlockPhase.None_),
        )
    return NonSwapAbFc12WorkTileInfo(
        expert_idx=Int32(Fc12WorkTileState.Done),
        tile_m_idx=Int32(0),
        tile_n_idx=Int32(0),
        cumulative_data_physical_row=Int32(0),
        cumulative_sf_physical_row=Int32(0),
        cumulative_token_block_count=Int32(0),
        valid_tokens_in_cta_cluster_tile=Int32(0),
        phase_and_flags=Int32(BlockPhase.None_),
    )


@cute.jit
def _switch_to_fc2(mapping_state: Fc12TaskMappingState) -> _Fc12TaskCursorState:
    cursor = mapping_state.cursor_state
    cursor.current_phase = Int32(BlockPhase.Linear2)
    cursor.current_expert_idx = cursor.current_group_first_expert - Int32(1)
    cursor.current_expert_tile_start = cursor.current_group_fc1_subphase_end
    cursor.current_expert_tile_end = cursor.current_group_fc1_subphase_end
    cursor.current_expert_token_count = Int32(0)
    cursor.current_token_block_count = Int32(0)
    cursor.current_data_cumulative = cursor.group_start_data_cumulative
    cursor.current_sf_cumulative = cursor.group_start_sf_cumulative
    cursor.current_token_block_cumulative = cursor.group_start_token_block_cumulative
    mapping_state.cursor_state = cursor
    return cursor


@cute.jit
def _sum_expert_range(
    mapping_state: Fc12TaskMappingState, expert_begin: Int32, expert_end: Int32
) -> Tuple[Int32, Int32, Int32]:
    lane_idx = Int32(cute.arch.lane_idx())
    data_rows = Int32(0)
    sf_rows = Int32(0)
    token_blocks = Int32(0)
    batch_base = (expert_begin // Int32(32)) * Int32(32)
    while batch_base < expert_end:
        (_, _, lane_token_blocks, lane_data_rows, lane_sf_rows, _, _) = _load_expert_batch_metrics(
            mapping_state, batch_base, expert_begin, expert_end, lane_idx
        )
        data_rows = data_rows + Int32(cute.arch.warp_redux_sync(lane_data_rows, "add"))
        sf_rows = sf_rows + Int32(cute.arch.warp_redux_sync(lane_sf_rows, "add"))
        token_blocks = token_blocks + Int32(cute.arch.warp_redux_sync(lane_token_blocks, "add"))
        batch_base = batch_base + Int32(32)
    return data_rows, sf_rows, token_blocks


@cute.jit
def _build_group_range(
    mapping_state: Fc12TaskMappingState, group_first_expert: Int32, base_fc1_tiles: Int32, base_fc2_tiles: Int32
) -> Tuple[Int32, Int32, Int32]:
    lane_idx = Int32(cute.arch.lane_idx())
    group_threshold = base_fc1_tiles + Int32(mapping_state.group_hint)
    group_last_expert = group_first_expert
    cumulative_fc1_tiles = base_fc1_tiles
    cumulative_fc2_tiles = base_fc2_tiles
    batch_base = (group_first_expert // Int32(32)) * Int32(32)

    while batch_base < mapping_state.expert_count and cumulative_fc1_tiles < group_threshold:
        (lane_expert_idx, _, _, _, _, lane_fc1_tiles, lane_fc2_tiles) = _load_expert_batch_metrics(
            mapping_state, batch_base, group_first_expert, Int32(mapping_state.expert_count), lane_idx
        )
        fc1_prefix = _warp_inclusive_sum(lane_fc1_tiles, lane_idx)
        reaches_threshold = (
            (lane_expert_idx >= group_first_expert) & (lane_expert_idx < mapping_state.expert_count)
        ) & (cumulative_fc1_tiles + fc1_prefix >= group_threshold)
        selected_lane = _first_matching_lane(reaches_threshold)
        included_fc2_tiles = lane_fc2_tiles
        if selected_lane >= Int32(0):
            if lane_idx > selected_lane:
                included_fc2_tiles = Int32(0)
        fc2_batch_tiles = Int32(cute.arch.warp_redux_sync(included_fc2_tiles, "add"))
        if selected_lane >= Int32(0):
            cumulative_fc1_tiles = cumulative_fc1_tiles + Int32(cute.arch.shuffle_sync(fc1_prefix, selected_lane))
            group_last_expert = batch_base + selected_lane + Int32(1)
        else:
            cumulative_fc1_tiles = cumulative_fc1_tiles + Int32(cute.arch.shuffle_sync(fc1_prefix, Int32(31)))
            batch_base = batch_base + Int32(32)
            group_last_expert = cutlass.min(batch_base, Int32(mapping_state.expert_count))
        cumulative_fc2_tiles = cumulative_fc2_tiles + fc2_batch_tiles

    return group_last_expert, cumulative_fc1_tiles, cumulative_fc2_tiles


@cute.jit
def _advance_group(mapping_state: Fc12TaskMappingState) -> _Fc12TaskCursorState:
    cursor = mapping_state.cursor_state

    residual_begin = cutlass.max(cursor.current_expert_idx, cursor.current_group_first_expert)
    residual_data_rows = Int32(0)
    residual_sf_rows = Int32(0)
    residual_token_blocks = Int32(0)
    if residual_begin < cursor.current_group_last_expert_exclusive:
        iket.range_push("scheduler.residual_scan")
        residual_data_rows, residual_sf_rows, residual_token_blocks = _sum_expert_range(
            mapping_state, residual_begin, cursor.current_group_last_expert_exclusive
        )
        iket.range_pop()
    cursor.current_data_cumulative = cursor.current_data_cumulative + residual_data_rows
    cursor.current_sf_cumulative = cursor.current_sf_cumulative + residual_sf_rows
    cursor.current_token_block_cumulative = cursor.current_token_block_cumulative + residual_token_blocks

    cursor.group_start_data_cumulative = cursor.current_data_cumulative
    cursor.group_start_sf_cumulative = cursor.current_sf_cumulative
    cursor.group_start_token_block_cumulative = cursor.current_token_block_cumulative

    base_fc1_tiles = cursor.cumulative_fc1_tiles_at_group_end
    base_fc2_tiles = cursor.cumulative_fc2_tiles_at_group_end
    cursor.current_group_first_expert = cursor.current_group_last_expert_exclusive

    iket.range_push("scheduler.group_scan")
    (cursor.current_group_last_expert_exclusive, cumulative_fc1_tiles, cumulative_fc2_tiles) = _build_group_range(
        mapping_state, cursor.current_group_first_expert, base_fc1_tiles, base_fc2_tiles
    )
    iket.range_pop()
    cursor.cumulative_fc1_tiles_at_group_end = cumulative_fc1_tiles
    cursor.cumulative_fc2_tiles_at_group_end = cumulative_fc2_tiles
    group_start_tile = cursor.current_group_end
    cursor.current_group_fc1_subphase_end = group_start_tile + cumulative_fc1_tiles - base_fc1_tiles
    cursor.current_group_end = cursor.current_group_fc1_subphase_end + cumulative_fc2_tiles - base_fc2_tiles

    cursor.current_phase = Int32(BlockPhase.Linear1)
    cursor.current_expert_idx = cursor.current_group_first_expert - Int32(1)
    cursor.current_expert_tile_start = group_start_tile
    cursor.current_expert_tile_end = group_start_tile
    cursor.current_expert_token_count = Int32(0)
    cursor.current_token_block_count = Int32(0)
    mapping_state.cursor_state = cursor
    return cursor


@cute.jit
def _seek_expert_for_work_id(linear_work_id: Int32, mapping_state: Fc12TaskMappingState) -> _Fc12TaskCursorState:
    cursor = mapping_state.cursor_state

    base_tile_end = cursor.current_expert_tile_end
    base_data_cumulative = cursor.current_data_cumulative
    base_sf_cumulative = cursor.current_sf_cumulative
    base_token_block_cumulative = cursor.current_token_block_cumulative
    if cursor.current_expert_idx >= cursor.current_group_first_expert:
        current_token_count = cursor.current_expert_token_count
        base_data_cumulative = base_data_cumulative + padded_expert_rows(
            current_token_count, Int32(mapping_state.token_padding_block)
        )
        base_sf_cumulative = base_sf_cumulative + padded_expert_rows(
            current_token_count, Int32(mapping_state.sf_padding_block)
        )
        base_token_block_cumulative = base_token_block_cumulative + cursor.current_token_block_count

    search_begin = cutlass.max(cursor.current_expert_idx + Int32(1), cursor.current_group_first_expert)
    batch_base = (search_begin // Int32(32)) * Int32(32)
    selected_expert = Int32(-1)
    selected_token_count = Int32(0)
    selected_token_blocks = Int32(0)
    selected_tile_start = Int32(0)
    selected_tile_end = Int32(0)
    selected_data_cumulative = Int32(0)
    selected_sf_cumulative = Int32(0)
    selected_token_block_cumulative = Int32(0)
    lane_idx = Int32(cute.arch.lane_idx())

    iket.range_push("scheduler.expert_scan")
    while selected_expert < Int32(0) and batch_base < cursor.current_group_last_expert_exclusive:
        (
            lane_expert_idx,
            lane_token_count,
            lane_token_blocks,
            lane_data_rows,
            lane_sf_rows,
            lane_fc1_tiles,
            lane_fc2_tiles,
        ) = _load_expert_batch_metrics(
            mapping_state, batch_base, search_begin, cursor.current_group_last_expert_exclusive, lane_idx
        )
        lane_phase_tiles = lane_fc1_tiles
        if cursor.current_phase == Int32(BlockPhase.Linear2):
            lane_phase_tiles = lane_fc2_tiles
        tile_prefix = _warp_inclusive_sum(lane_phase_tiles, lane_idx)
        candidate_tile_end = base_tile_end + tile_prefix
        contains_work = (
            (lane_expert_idx >= search_begin)
            & (lane_expert_idx < cursor.current_group_last_expert_exclusive)
            & (linear_work_id < candidate_tile_end)
        )
        selected_lane = _first_matching_lane(contains_work)

        included_data_rows = lane_data_rows
        included_sf_rows = lane_sf_rows
        included_token_blocks = lane_token_blocks
        if selected_lane >= Int32(0):
            if lane_idx > selected_lane:
                included_data_rows = Int32(0)
                included_sf_rows = Int32(0)
                included_token_blocks = Int32(0)
        batch_data_rows = Int32(cute.arch.warp_redux_sync(included_data_rows, "add"))
        batch_sf_rows = Int32(cute.arch.warp_redux_sync(included_sf_rows, "add"))
        batch_token_blocks = Int32(cute.arch.warp_redux_sync(included_token_blocks, "add"))
        if selected_lane >= Int32(0):
            selected_expert = batch_base + selected_lane
            selected_token_count = Int32(cute.arch.shuffle_sync(lane_token_count, selected_lane))
            selected_token_blocks = Int32(cute.arch.shuffle_sync(lane_token_blocks, selected_lane))
            selected_phase_tiles = Int32(cute.arch.shuffle_sync(lane_phase_tiles, selected_lane))
            selected_tile_end = base_tile_end + Int32(cute.arch.shuffle_sync(tile_prefix, selected_lane))
            selected_tile_start = selected_tile_end - selected_phase_tiles
            selected_data_rows = Int32(cute.arch.shuffle_sync(lane_data_rows, selected_lane))
            selected_sf_rows = Int32(cute.arch.shuffle_sync(lane_sf_rows, selected_lane))
            selected_data_cumulative = base_data_cumulative + batch_data_rows - selected_data_rows
            selected_sf_cumulative = base_sf_cumulative + batch_sf_rows - selected_sf_rows
            selected_token_block_cumulative = base_token_block_cumulative + batch_token_blocks - selected_token_blocks
        else:
            base_tile_end = base_tile_end + Int32(cute.arch.shuffle_sync(tile_prefix, Int32(31)))
            base_data_cumulative = base_data_cumulative + batch_data_rows
            base_sf_cumulative = base_sf_cumulative + batch_sf_rows
            base_token_block_cumulative = base_token_block_cumulative + batch_token_blocks
            batch_base = batch_base + Int32(32)
            search_begin = batch_base
    iket.range_pop()

    cursor.current_expert_idx = selected_expert
    cursor.current_expert_token_count = selected_token_count
    cursor.current_token_block_count = selected_token_blocks
    cursor.current_expert_tile_start = selected_tile_start
    cursor.current_expert_tile_end = selected_tile_end
    cursor.current_data_cumulative = selected_data_cumulative
    cursor.current_sf_cumulative = selected_sf_cumulative
    cursor.current_token_block_cumulative = selected_token_block_cumulative
    return cursor


def phase_raster_group_n(raster_group_n) -> Tuple[int, int]:
    """(Linear1, Linear2) output-block band widths of ``raster_group_n``: one int for both phases or a pair."""
    pair = tuple(raster_group_n) if isinstance(raster_group_n, (tuple, list)) else (raster_group_n, raster_group_n)
    if len(pair) != 2 or any(isinstance(group_n, bool) or not isinstance(group_n, int) for group_n in pair):
        raise ValueError(f"raster_group_n must be an int or a (linear1, linear2) pair of ints, got {raster_group_n!r}.")
    return pair


def _decode_raster_group(
    local_work_id: Int32, token_block_count: Int32, output_block_count, band_width: int
) -> Tuple[Int32, Int32]:
    """(token block, output block) of one tile in the raster_group_n order inside one expert's grid of a phase.

    Bands of ``band_width`` output blocks (the final band is narrower when it does not divide the block count); each
    band sweeps every token block, visiting its output blocks per token block, so a band's weight slice stays L2
    resident while the token side streams.  Odd bands sweep the token blocks backwards, so the token rows the
    previous band ended on are reused from L2.  ``band_width`` 1 is the output-block-major order (one output block
    per band, token blocks in order); a band covering every output block is the token-major order.
    """
    if band_width == 1:  # static (plain Python helper, traced inline)
        output_block_idx = local_work_id // token_block_count
        token_block_idx = local_work_id - output_block_idx * token_block_count
        return token_block_idx, output_block_idx
    band_tiles = token_block_count * Int32(band_width)
    band_idx = local_work_id // band_tiles
    tile_in_band = local_work_id - band_idx * band_tiles
    band_first_block = band_idx * Int32(band_width)
    if isinstance(output_block_count, int) and output_block_count % band_width == 0:
        token_block_idx = tile_in_band // Int32(band_width)
        output_block_idx = band_first_block + tile_in_band - token_block_idx * Int32(band_width)
    else:
        active_width = cutlass.min(Int32(band_width), Int32(output_block_count) - band_first_block)
        token_block_idx = tile_in_band // active_width
        output_block_idx = band_first_block + tile_in_band - token_block_idx * active_width
    odd_band = band_idx & Int32(1)
    token_block_idx = token_block_idx + odd_band * (token_block_count - Int32(1) - Int32(2) * token_block_idx)
    return token_block_idx, output_block_idx


@cute.jit
def _decode_inside_expert(
    linear_work_id: Int32, cta_id_in_mapping_cluster: cute.Coord, mapping_state: Fc12TaskMappingState
) -> SchedulerWorkTileBase:
    cursor = mapping_state.cursor_state
    cta_tile_m = mapping_state.mapping_cta_tile_shape_mnk[0]
    local_work_id = linear_work_id - cursor.current_expert_tile_start

    cluster_token_block_idx = Int32(0)
    cluster_output_block_idx = Int32(0)
    # Tile order inside one expert's (token blocks x output blocks) grid of a phase: token-major (token block outer,
    # the default) or the raster_group_n bands of output blocks (_decode_raster_group; band width 1 = output-block
    # major).  Correctness does not depend on it -- every tile waits for its own inputs and all of a group's Linear1
    # work IDs precede its Linear2 ones -- only stalls and L2 reuse do.
    linear1_group_n = mapping_state.raster_group_n
    linear2_group_n = mapping_state.raster_group_n
    if cutlass.const_expr(isinstance(mapping_state.raster_group_n, tuple)):
        linear1_group_n, linear2_group_n = mapping_state.raster_group_n
    if cursor.current_phase == Int32(BlockPhase.Linear1):
        if cutlass.const_expr(linear1_group_n > 0):
            cluster_token_block_idx, cluster_output_block_idx = _decode_raster_group(
                local_work_id,
                cursor.current_token_block_count,
                mapping_state.num_fc1_intermediate_blocks,
                linear1_group_n,
            )
        else:
            cluster_token_block_idx = local_work_id // mapping_state.num_fc1_intermediate_blocks
            cluster_output_block_idx = (
                local_work_id - cluster_token_block_idx * mapping_state.num_fc1_intermediate_blocks
            )
    else:
        if cutlass.const_expr(linear2_group_n > 0):
            cluster_token_block_idx, cluster_output_block_idx = _decode_raster_group(
                local_work_id,
                cursor.current_token_block_count,
                mapping_state.num_fc2_hidden_blocks,
                linear2_group_n,
            )
        else:
            cluster_token_block_idx = local_work_id // mapping_state.num_fc2_hidden_blocks
            cluster_output_block_idx = local_work_id - cluster_token_block_idx * mapping_state.num_fc2_hidden_blocks

    cta_token_block_idx = (
        cluster_token_block_idx * mapping_state.mapping_cluster_shape_mn[0] + cta_id_in_mapping_cluster[0]
    )
    cta_output_block_idx = (
        cluster_output_block_idx * mapping_state.mapping_cluster_shape_mn[1] + cta_id_in_mapping_cluster[1]
    )
    token_start = cta_token_block_idx * Int32(cta_tile_m)
    remaining_tokens = cutlass.max(cursor.current_expert_token_count - token_start, Int32(0))
    valid_tokens_in_cta_tile = cutlass.min(remaining_tokens, Int32(cta_tile_m))

    if cutlass.const_expr(mapping_state.is_swap_ab):
        return SwapAbFc12WorkTileInfo(
            expert_idx=cursor.current_expert_idx,
            tile_m_idx=cta_output_block_idx,
            tile_n_idx=cta_token_block_idx,
            cumulative_data_physical_row=cursor.current_data_cumulative,
            cumulative_sf_physical_row=cursor.current_sf_cumulative,
            cumulative_token_block_count=(cursor.current_token_block_cumulative),
            valid_tokens_in_cta_tile=valid_tokens_in_cta_tile,
            phase_and_flags=cursor.current_phase,
        )

    cluster_tile_m = mapping_state.mapping_cluster_shape_mn[0] * cta_tile_m
    cluster_token_start = cluster_token_block_idx * Int32(cluster_tile_m)
    remaining_cluster_tokens = cutlass.max(cursor.current_expert_token_count - cluster_token_start, Int32(0))
    valid_tokens_in_cluster_tile = cutlass.min(remaining_cluster_tokens, Int32(cluster_tile_m))
    valid_tokens_in_cta_cluster_tile = (valid_tokens_in_cta_tile << Int32(16)) | valid_tokens_in_cluster_tile
    return NonSwapAbFc12WorkTileInfo(
        expert_idx=cursor.current_expert_idx,
        tile_m_idx=cta_token_block_idx,
        tile_n_idx=cta_output_block_idx,
        cumulative_data_physical_row=cursor.current_data_cumulative,
        cumulative_sf_physical_row=cursor.current_sf_cumulative,
        cumulative_token_block_count=(cursor.current_token_block_cumulative),
        valid_tokens_in_cta_cluster_tile=(valid_tokens_in_cta_cluster_tile),
        phase_and_flags=cursor.current_phase,
    )


@cute.jit
def map_fc12_linear_work_id(
    linear_work_id: Int32, cta_id_in_mapping_cluster: cute.Coord, mapping_state: Fc12TaskMappingState
) -> Tuple[SchedulerWorkTileBase, Fc12TaskMappingState]:
    """Map one monotonically increasing scalar ID to an FC12 work tile."""
    cursor = mapping_state.cursor_state
    work_tile = make_fc12_done_tile(mapping_state.is_swap_ab)

    outer_group_end = cursor.current_group_end
    outer_expert_end = cursor.current_group_last_expert_exclusive
    while linear_work_id >= outer_group_end and outer_expert_end < mapping_state.expert_count:
        mapping_state.cursor_state = _advance_group(mapping_state)
        cursor = mapping_state.cursor_state
        outer_group_end = cursor.current_group_end
        outer_expert_end = cursor.current_group_last_expert_exclusive
    cursor = mapping_state.cursor_state

    if linear_work_id < cursor.current_group_end:
        if (
            cursor.current_phase == Int32(BlockPhase.Linear1)
            and linear_work_id >= cursor.current_group_fc1_subphase_end
        ):
            mapping_state.cursor_state = _switch_to_fc2(mapping_state)
        else:
            mapping_state.cursor_state = mapping_state.cursor_state
        cursor = mapping_state.cursor_state

        if linear_work_id >= cursor.current_expert_tile_end:
            mapping_state.cursor_state = _seek_expert_for_work_id(linear_work_id, mapping_state)
        else:
            mapping_state.cursor_state = mapping_state.cursor_state
        cursor = mapping_state.cursor_state
        work_tile = _decode_inside_expert(linear_work_id, cta_id_in_mapping_cluster, mapping_state)
    else:
        mapping_state.cursor_state = mapping_state.cursor_state
    return work_tile, mapping_state


class _PhaseFc12CursorState:
    """Monotonic expert cursor for one phase-local FC12 work-ID stream."""

    def __init__(
        self,
        expert_idx: Int32,
        expert_tile_start: Int32,
        expert_tile_end: Int32,
        current_expert_token_count: Int32,
        current_token_block_count: Int32,
        data_cumulative: Int32,
        sf_cumulative: Int32,
        token_block_cumulative: Int32,
        blocks_per_token_block: int,
    ) -> None:
        self.expert_idx = expert_idx
        self.expert_tile_start = expert_tile_start
        self.expert_tile_end = expert_tile_end
        self.current_expert_token_count = current_expert_token_count
        self.current_token_block_count = current_token_block_count
        self.data_cumulative = data_cumulative
        self.sf_cumulative = sf_cumulative
        self.token_block_cumulative = token_block_cumulative
        self.blocks_per_token_block = blocks_per_token_block

    def _runtime_fields(self) -> Tuple:
        return (
            self.expert_idx,
            self.expert_tile_start,
            self.expert_tile_end,
            self.current_expert_token_count,
            self.current_token_block_count,
            self.data_cumulative,
            self.sf_cumulative,
            self.token_block_cumulative,
        )

    @cute.jit
    def clone(self) -> "_PhaseFc12CursorState":
        """Fork this cursor while sharing its immutable initial SSA values."""
        return type(self)(*self._runtime_fields(), blocks_per_token_block=self.blocks_per_token_block)

    def __extract_mlir_values__(self) -> List[ir.Value]:
        values: List[ir.Value] = []
        for field in self._runtime_fields():
            values.extend(extract_mlir_values(field))
        return values

    def __new_from_mlir_values__(self, values: List[ir.Value]) -> "_PhaseFc12CursorState":
        value_index = 0
        rebuilt_fields = []
        for field in self._runtime_fields():
            field_value_count = len(extract_mlir_values(field))
            rebuilt_fields.append(new_from_mlir_values(field, values[value_index : value_index + field_value_count]))
            value_index += field_value_count
        if value_index != len(values):
            raise ValueError(
                f"_PhaseFc12CursorState MLIR value count mismatch: consumed {value_index}, got {len(values)}."
            )
        return type(self)(*rebuilt_fields, blocks_per_token_block=self.blocks_per_token_block)


class PhaseInterleavedFc12MappingState:
    """Runtime inputs and independent FC1/FC2 cursors for phase-local IDs."""

    def __init__(
        self,
        expert_count: int,
        mapping_cta_tile_shape_mnk: Tuple[int, int, int],
        mapping_cluster_shape_mn: Tuple[int, int],
        token_padding_block: int,
        sf_padding_block: int,
        is_swap_ab: bool,
        expert_token_sizes: Optional[cute.Tensor],
        expert_token_prefix_sum: Optional[cute.Tensor],
        fc1_cursor: _PhaseFc12CursorState,
        fc2_cursor: _PhaseFc12CursorState,
        num_fc1_intermediate_blocks: int,
        num_fc2_hidden_blocks: int,
        dfc1_m_group: int = 1,
        owner_index=0,
        owner_count: int = 1,  # die-aware owners (dies)
        expert_half: bool = False,
        expert_remap: Optional[cute.Tensor] = None,  # slot -> expert, expert_half only
        sizes_load_sorted: bool = False,
        warp_seek: bool = False,
    ) -> None:
        if type(dfc1_m_group) is not int or dfc1_m_group not in (1, 16):
            raise ValueError("dfc1_m_group must be 1 or 16")
        self.dfc1_m_group = dfc1_m_group
        # Owner: the weight-row half (n_split) or the expert half (expert_half) this state enumerates. Runtime Int32
        # die id (loop-carried: extracted and rebuilt), flipped to 1 - die for the steal pass. The data / sf /
        # token_block cumulatives stay global (fc1_done slot space).
        self.owner_index = owner_index
        self.owner_count = owner_count
        self.expert_half = expert_half
        self.expert_remap = expert_remap
        # Slots hold descending loads (every non-empty slot precedes every empty one): a cursor that reaches an
        # empty slot has reached the end of its stream, so a seek stops there instead of walking the empty tail.
        self.sizes_load_sorted = sizes_load_sorted
        # Warp-parallel phase-cursor seek (``_seek_phase_cursor_warp``): the caller runs the mapping on a whole,
        # converged warp with warp-uniform ids (the decode scheduler warp). Per-slot sizes only.
        if warp_seek and expert_token_sizes is None:
            raise ValueError("warp_seek needs the per-slot expert_token_sizes (not the prefix sum).")
        self.warp_seek = warp_seek
        self.expert_count = expert_count
        self.mapping_cta_tile_shape_mnk = mapping_cta_tile_shape_mnk
        self.mapping_cluster_shape_mn = mapping_cluster_shape_mn
        self.token_padding_block = token_padding_block
        self.sf_padding_block = sf_padding_block
        self.is_swap_ab = is_swap_ab
        self.expert_token_sizes = expert_token_sizes
        self.expert_token_prefix_sum = expert_token_prefix_sum
        self.fc1_cursor = fc1_cursor
        self.fc2_cursor = fc2_cursor
        self.num_fc1_intermediate_blocks = num_fc1_intermediate_blocks
        self.num_fc2_hidden_blocks = num_fc2_hidden_blocks
        # Per-owner share of the FC2 blocks per token block (the cursors are built with the divided counts); an
        # expert_half owner enumerates whole experts.
        self.fc2_claims_per_token_block = num_fc2_hidden_blocks // (1 if expert_half else self.owner_count)
        if fc2_cursor.blocks_per_token_block != self.fc2_claims_per_token_block:
            raise ValueError(
                "FC2 cursor blocks_per_token_block does not match the selected "
                "work-ID domain."
            )

    @property
    def mapping_cluster_tile_m(self) -> int:
        return self.mapping_cta_tile_shape_mnk[0] * self.mapping_cluster_shape_mn[0]

    def __extract_mlir_values__(self) -> List[ir.Value]:
        values: List[ir.Value] = []
        if isinstance(self.owner_index, Int32):
            values.extend(extract_mlir_values(self.owner_index))
        token_counts = self.expert_token_sizes if self.expert_token_sizes is not None else self.expert_token_prefix_sum
        values.extend(extract_mlir_values(token_counts))
        if self.expert_remap is not None:
            values.extend(extract_mlir_values(self.expert_remap))
        for field in (self.fc1_cursor, self.fc2_cursor):
            values.extend(extract_mlir_values(field))
        return values

    def __new_from_mlir_values__(self, values: List[ir.Value]) -> "PhaseInterleavedFc12MappingState":
        value_index = 0

        def rebuild(field):
            nonlocal value_index
            field_value_count = len(extract_mlir_values(field))
            result = new_from_mlir_values(field, values[value_index : value_index + field_value_count])
            value_index += field_value_count
            return result

        owner_index = rebuild(self.owner_index) if isinstance(self.owner_index, Int32) else self.owner_index
        if self.expert_token_sizes is not None:
            expert_token_sizes = rebuild(self.expert_token_sizes)
            expert_token_prefix_sum = None
        else:
            expert_token_sizes = None
            expert_token_prefix_sum = rebuild(self.expert_token_prefix_sum)
        expert_remap = rebuild(self.expert_remap) if self.expert_remap is not None else None
        result = type(self)(
            expert_count=self.expert_count,
            mapping_cta_tile_shape_mnk=self.mapping_cta_tile_shape_mnk,
            mapping_cluster_shape_mn=self.mapping_cluster_shape_mn,
            token_padding_block=self.token_padding_block,
            sf_padding_block=self.sf_padding_block,
            is_swap_ab=self.is_swap_ab,
            expert_token_sizes=expert_token_sizes,
            expert_token_prefix_sum=expert_token_prefix_sum,
            fc1_cursor=rebuild(self.fc1_cursor),
            fc2_cursor=rebuild(self.fc2_cursor),
            num_fc1_intermediate_blocks=self.num_fc1_intermediate_blocks,
            num_fc2_hidden_blocks=self.num_fc2_hidden_blocks,
            dfc1_m_group=self.dfc1_m_group,
            owner_index=owner_index,
            owner_count=self.owner_count,
            expert_half=self.expert_half,
            expert_remap=expert_remap,
            sizes_load_sorted=self.sizes_load_sorted,
            warp_seek=self.warp_seek,
        )
        if value_index != len(values):
            raise ValueError(
                f"PhaseInterleavedFc12MappingState MLIR value count mismatch: "
                f"consumed {value_index}, got {len(values)}."
            )
        return result


def _make_phase_cursor(blocks_per_token_block: int) -> _PhaseFc12CursorState:
    return _PhaseFc12CursorState(
        expert_idx=Int32(-1),
        expert_tile_start=Int32(0),
        expert_tile_end=Int32(0),
        current_expert_token_count=Int32(0),
        current_token_block_count=Int32(0),
        data_cumulative=Int32(0),
        sf_cumulative=Int32(0),
        token_block_cumulative=Int32(0),
        blocks_per_token_block=blocks_per_token_block,
    )


@cute.jit
def create_phase_interleaved_fc12_mapping_state(
    *,
    expert_count: int,
    intermediate_gateup_size: int,
    hidden_size: int,
    mapping_cta_tile_shape_mnk: Tuple[int, int, int],
    mapping_cluster_shape_mn: Tuple[int, int],
    token_padding_block: int,
    sf_padding_block: int,
    is_swap_ab: bool,
    expert_token_sizes: Optional[cute.Tensor],
    expert_token_prefix_sum: Optional[cute.Tensor],
    dfc1_m_group: int = 1,
    owner_index=0,
    owner_count: int = 1,
    expert_half: bool = False,
    expert_remap: Optional[cute.Tensor] = None,
    sizes_load_sorted: bool = False,
    warp_seek: bool = False,
) -> PhaseInterleavedFc12MappingState:
    """Create independent monotonic mapping cursors for the FC1 and FC2 streams.

    ``warp_seek``: seek the cursors 32 slots per step on the calling warp (every lane must call the mapping with the
    same id); the cursor state after a seek equals the one-slot walk's field by field."""
    mapping_cluster_tile_n = mapping_cluster_shape_mn[1] * mapping_cta_tile_shape_mnk[1]
    num_fc1_intermediate_blocks = (intermediate_gateup_size + mapping_cluster_tile_n - 1) // mapping_cluster_tile_n
    num_fc2_hidden_blocks = (hidden_size + mapping_cluster_tile_n - 1) // mapping_cluster_tile_n
    # n_split: per-owner block counts (the kernel's n_split check guarantees divisibility); _decode_phase_work_id adds
    # owner_index * that count as the block offset. expert_half owners enumerate whole experts.
    block_share = 1 if expert_half else owner_count
    cursor_fc1_blocks = num_fc1_intermediate_blocks // block_share
    cursor_fc2_blocks = num_fc2_hidden_blocks // block_share
    return PhaseInterleavedFc12MappingState(
        expert_count=expert_count,
        mapping_cta_tile_shape_mnk=mapping_cta_tile_shape_mnk,
        mapping_cluster_shape_mn=mapping_cluster_shape_mn,
        token_padding_block=token_padding_block,
        sf_padding_block=sf_padding_block,
        is_swap_ab=is_swap_ab,
        expert_token_sizes=expert_token_sizes,
        expert_token_prefix_sum=expert_token_prefix_sum,
        fc1_cursor=_make_phase_cursor(cursor_fc1_blocks),
        fc2_cursor=_make_phase_cursor(cursor_fc2_blocks),
        num_fc1_intermediate_blocks=num_fc1_intermediate_blocks,
        num_fc2_hidden_blocks=num_fc2_hidden_blocks,
        dfc1_m_group=dfc1_m_group,
        owner_index=owner_index,
        owner_count=owner_count,
        expert_half=expert_half,
        expert_remap=expert_remap,
        sizes_load_sorted=sizes_load_sorted,
        warp_seek=warp_seek,
    )


@cute.jit
def _owner_owns_slot(mapping_state, slot: Int32) -> Boolean:
    """expert_half: resolve the load-sorted slot to its expert, then test the owner's half
    ``[owner * E / 2, (owner + 1) * E / 2)`` (the half the host placed on that die)."""
    expert = mapping_state.expert_remap[slot]
    return (expert * Int32(mapping_state.owner_count)) // Int32(mapping_state.expert_count) == Int32(
        mapping_state.owner_index
    )


@cute.jit
def reset_phase_interleaved_cursors_for_owner(
    mapping_state: PhaseInterleavedFc12MappingState, owner_index: Int32
) -> PhaseInterleavedFc12MappingState:
    """Reset the forward-only cursors when switching owners (once, before the other die's first id is mapped).

    Assign the returned state (mapping = reset(...)) so a dynamic if yields the reset cursors.
    """
    mapping_state.fc1_cursor = _make_phase_cursor(mapping_state.fc1_cursor.blocks_per_token_block)
    mapping_state.fc2_cursor = _make_phase_cursor(mapping_state.fc2_cursor.blocks_per_token_block)
    mapping_state.owner_index = Int32(owner_index)
    return mapping_state


@cute.jit
def _advance_phase_cursor(
    cursor: _PhaseFc12CursorState, mapping_state: PhaseInterleavedFc12MappingState
) -> _PhaseFc12CursorState:
    previous_token_count = cursor.current_expert_token_count
    cursor.data_cumulative = cursor.data_cumulative + padded_expert_rows(
        previous_token_count, Int32(mapping_state.token_padding_block)
    )
    cursor.sf_cumulative = cursor.sf_cumulative + padded_expert_rows(
        previous_token_count, Int32(mapping_state.sf_padding_block)
    )
    cursor.token_block_cumulative = cursor.token_block_cumulative + cursor.current_token_block_count

    cursor.expert_idx = cursor.expert_idx + Int32(1)
    token_count = Int32(0)
    if cutlass.const_expr(mapping_state.expert_token_sizes is not None):
        token_count = mapping_state.expert_token_sizes[cursor.expert_idx]
    else:
        prefix_end = mapping_state.expert_token_prefix_sum[cursor.expert_idx]
        prefix_begin = Int32(0)
        if cursor.expert_idx > Int32(0):
            prefix_begin = mapping_state.expert_token_prefix_sum[cursor.expert_idx - Int32(1)]
        token_count = prefix_end - prefix_begin

    cursor.current_expert_token_count = token_count
    cursor.current_token_block_count = (token_count + Int32(mapping_state.mapping_cluster_tile_m - 1)) // Int32(
        mapping_state.mapping_cluster_tile_m
    )
    cursor.expert_tile_start = cursor.expert_tile_end
    tile_token_blocks = cursor.current_token_block_count
    if cutlass.const_expr(mapping_state.expert_half):
        # Another die's expert adds its rows and token blocks to the cumulatives but no tiles to this stream.
        if not _owner_owns_slot(mapping_state, cursor.expert_idx):
            tile_token_blocks = Int32(0)
    cursor.expert_tile_end = cursor.expert_tile_start + tile_token_blocks * Int32(cursor.blocks_per_token_block)
    return cursor


@cute.jit
def _seek_phase_cursor_warp(
    linear_work_id: Int32, cursor: _PhaseFc12CursorState, mapping_state: PhaseInterleavedFc12MappingState
) -> _PhaseFc12CursorState:
    """``_seek_phase_cursor`` 32 slots per step on the calling warp (all lanes, warp-uniform id and cursor).

    The one-slot walk advances into slot s = expert_idx + 1, + 2, ... and stops at the first s where the id lies
    below the slot's tile end, where s is the last slot, or (``sizes_load_sorted``) where s holds no tokens. Here lane
    l takes slot b + l of a batch starting at b = expert_idx + 1: it loads the slot's tokens (and, expert_half, its
    owner), forms its token blocks, padded rows and tiles with the walk's formulas, and a warp inclusive sum of the
    tiles gives every lane its slot's tile end. The first lane meeting the walk's stop rule is the slot the walk stops
    at; the cumulatives are the batch base plus the lanes before it. A batch with no stopping lane has 32 slots below
    expert_count (the last slot always stops), so it adds all 32 and the next batch starts 32 slots later. Every
    field equals the walk's (integer sums in the same order of terms), so the mapping is unchanged.
    """
    lane_idx = Int32(cute.arch.lane_idx())
    expert_count = Int32(mapping_state.expert_count)
    tile_m = mapping_state.mapping_cluster_tile_m
    blocks_per_token_block = Int32(cursor.blocks_per_token_block)
    previous_token_count = cursor.current_expert_token_count
    # Cumulatives at the start of the first slot to visit (the walk adds the current slot's rows when it leaves it).
    base_data = cursor.data_cumulative + padded_expert_rows(
        previous_token_count, Int32(mapping_state.token_padding_block)
    )
    base_sf = cursor.sf_cumulative + padded_expert_rows(previous_token_count, Int32(mapping_state.sf_padding_block))
    base_token_blocks = cursor.token_block_cumulative + cursor.current_token_block_count
    base_tile_end = cursor.expert_tile_end
    batch_first = cursor.expert_idx + Int32(1)

    selected_expert = cursor.expert_idx
    selected_tile_start = cursor.expert_tile_start
    selected_tile_end = cursor.expert_tile_end
    selected_token_count = cursor.current_expert_token_count
    selected_token_blocks = cursor.current_token_block_count
    selected_data = cursor.data_cumulative
    selected_sf = cursor.sf_cumulative
    selected_token_block_cumulative = cursor.token_block_cumulative

    searching = (linear_work_id >= cursor.expert_tile_end) & (batch_first < expert_count)
    while searching:
        slot = batch_first + lane_idx
        valid = slot < expert_count
        token_count = Int32(0)
        if valid:
            token_count = mapping_state.expert_token_sizes[slot]
        token_blocks = (token_count + Int32(tile_m - 1)) // Int32(tile_m)
        tile_token_blocks = token_blocks
        if cutlass.const_expr(mapping_state.expert_half):
            if valid:
                if not _owner_owns_slot(mapping_state, slot):
                    tile_token_blocks = Int32(0)
        tiles = tile_token_blocks * blocks_per_token_block
        data_rows = padded_expert_rows(token_count, Int32(mapping_state.token_padding_block))
        sf_rows = padded_expert_rows(token_count, Int32(mapping_state.sf_padding_block))
        tile_prefix = _warp_inclusive_sum(tiles, lane_idx)
        stops = (linear_work_id < base_tile_end + tile_prefix) | (slot == expert_count - Int32(1))
        if cutlass.const_expr(mapping_state.sizes_load_sorted):
            stops = stops | (token_count == Int32(0))
        selected_lane = _first_matching_lane(valid & stops)

        # Rows / blocks of the slots before the selected one (all 32 when no lane stops).
        included_data_rows = data_rows
        included_sf_rows = sf_rows
        included_token_blocks = token_blocks
        if selected_lane >= Int32(0):
            if lane_idx >= selected_lane:
                included_data_rows = Int32(0)
                included_sf_rows = Int32(0)
                included_token_blocks = Int32(0)
        batch_data_rows = Int32(cute.arch.warp_redux_sync(included_data_rows, "add"))
        batch_sf_rows = Int32(cute.arch.warp_redux_sync(included_sf_rows, "add"))
        batch_token_blocks = Int32(cute.arch.warp_redux_sync(included_token_blocks, "add"))
        if selected_lane >= Int32(0):
            selected_expert = batch_first + selected_lane
            selected_token_count = Int32(cute.arch.shuffle_sync(token_count, selected_lane))
            selected_token_blocks = Int32(cute.arch.shuffle_sync(token_blocks, selected_lane))
            selected_tile_end = base_tile_end + Int32(cute.arch.shuffle_sync(tile_prefix, selected_lane))
            selected_tile_start = selected_tile_end - Int32(cute.arch.shuffle_sync(tiles, selected_lane))
            selected_data = base_data + batch_data_rows
            selected_sf = base_sf + batch_sf_rows
            selected_token_block_cumulative = base_token_blocks + batch_token_blocks
            searching = Boolean(False)
        else:
            base_tile_end = base_tile_end + Int32(cute.arch.shuffle_sync(tile_prefix, Int32(31)))
            base_data = base_data + batch_data_rows
            base_sf = base_sf + batch_sf_rows
            base_token_blocks = base_token_blocks + batch_token_blocks
            batch_first = batch_first + Int32(32)

    cursor.expert_idx = selected_expert
    cursor.expert_tile_start = selected_tile_start
    cursor.expert_tile_end = selected_tile_end
    cursor.current_expert_token_count = selected_token_count
    cursor.current_token_block_count = selected_token_blocks
    cursor.data_cumulative = selected_data
    cursor.sf_cumulative = selected_sf
    cursor.token_block_cumulative = selected_token_block_cumulative
    return cursor


@cute.jit
def _seek_phase_cursor(
    linear_work_id: Int32, cursor: _PhaseFc12CursorState, mapping_state: PhaseInterleavedFc12MappingState
) -> _PhaseFc12CursorState:
    if cutlass.const_expr(mapping_state.warp_seek):
        cursor = _seek_phase_cursor_warp(linear_work_id, cursor, mapping_state)
    else:
        expert_tile_end = cursor.expert_tile_end
        next_expert_idx = cursor.expert_idx + Int32(1)
        while linear_work_id >= expert_tile_end and next_expert_idx < Int32(mapping_state.expert_count):
            cursor = _advance_phase_cursor(cursor, mapping_state)
            expert_tile_end = cursor.expert_tile_end
            next_expert_idx = cursor.expert_idx + Int32(1)
            if cutlass.const_expr(mapping_state.sizes_load_sorted):
                if cursor.current_expert_token_count == Int32(0):
                    next_expert_idx = Int32(mapping_state.expert_count)
    return cursor


@cute.jit
def resolve_phase_interleaved_fc1_claim_target(
    minimum_claim_count: Int32, mapping_state: PhaseInterleavedFc12MappingState
) -> Tuple[Int32, Boolean]:
    """Resolve the static FC1 watermark or the smaller runtime stream extent."""
    target_work_id = minimum_claim_count - Int32(1)
    probe_cursor = _seek_phase_cursor(target_work_id, mapping_state.fc1_cursor.clone(), mapping_state)
    stream_ends_before_target = target_work_id >= probe_cursor.expert_tile_end
    claim_target = minimum_claim_count
    if stream_ends_before_target:
        claim_target = probe_cursor.expert_tile_end
    return claim_target, stream_ends_before_target


@cute.jit
def _decode_phase_work_id(
    linear_work_id: Int32,
    phase: Int32,
    cta_id_in_mapping_cluster: cute.Coord,
    cursor: _PhaseFc12CursorState,
    mapping_state: PhaseInterleavedFc12MappingState,
) -> SchedulerWorkTileBase:
    local_work_id = linear_work_id - cursor.expert_tile_start
    cluster_token_block_idx = local_work_id // Int32(
        cursor.blocks_per_token_block
    )
    cluster_output_block_idx = local_work_id - cluster_token_block_idx * Int32(
        cursor.blocks_per_token_block
    )
    if cutlass.const_expr(mapping_state.dfc1_m_group > 1):
        if phase == Int32(BlockPhase.Linear2):
            # Within each small M strip, visit its rows for a fixed N weight
            # tile before advancing N. Only the per-expert rectangle is
            # permuted: expert ranges, real row/ready indices, and task counts
            # remain unchanged. A short final strip uses its actual row count
            # and therefore adds neither padding work nor duplicate tiles.
            strip_span = Int32(mapping_state.dfc1_m_group * cursor.blocks_per_token_block)
            strip = local_work_id // strip_span
            strip_m_begin = strip * Int32(mapping_state.dfc1_m_group)
            strip_rows = cutlass.max(Int32(1), cutlass.min(
                Int32(mapping_state.dfc1_m_group),
                cursor.current_token_block_count - strip_m_begin,
            ))
            in_strip = local_work_id - strip * strip_span
            cluster_output_block_idx = in_strip // strip_rows
            cluster_token_block_idx = (
                strip_m_begin + in_strip - cluster_output_block_idx * strip_rows
            )

    if cutlass.const_expr(mapping_state.owner_count > 1 and not mapping_state.expert_half):
        # n_split: offset into this owner's half. tile_m_idx stays global; only the weight/SF TMA views are die-major.
        cluster_output_block_idx = cluster_output_block_idx + Int32(mapping_state.owner_index) * Int32(
            cursor.blocks_per_token_block
        )
    cta_token_block_idx = (
        cluster_token_block_idx * Int32(mapping_state.mapping_cluster_shape_mn[0]) + cta_id_in_mapping_cluster[0]
    )
    cta_output_block_idx = (
        cluster_output_block_idx * Int32(mapping_state.mapping_cluster_shape_mn[1]) + cta_id_in_mapping_cluster[1]
    )

    cta_tile_m = mapping_state.mapping_cta_tile_shape_mnk[0]
    token_start = cta_token_block_idx * Int32(cta_tile_m)
    remaining_tokens = cutlass.max(cursor.current_expert_token_count - token_start, Int32(0))
    valid_tokens_in_cta_tile = cutlass.min(remaining_tokens, Int32(cta_tile_m))

    if cutlass.const_expr(mapping_state.is_swap_ab):
        return SwapAbFc12WorkTileInfo(
            expert_idx=cursor.expert_idx,
            tile_m_idx=cta_output_block_idx,
            tile_n_idx=cta_token_block_idx,
            cumulative_data_physical_row=cursor.data_cumulative,
            cumulative_sf_physical_row=cursor.sf_cumulative,
            cumulative_token_block_count=cursor.token_block_cumulative,
            valid_tokens_in_cta_tile=valid_tokens_in_cta_tile,
            phase_and_flags=phase,
        )

    cluster_tile_m = mapping_state.mapping_cluster_shape_mn[0] * cta_tile_m
    cluster_token_start = cluster_token_block_idx * Int32(cluster_tile_m)
    remaining_cluster_tokens = cutlass.max(cursor.current_expert_token_count - cluster_token_start, Int32(0))
    valid_tokens_in_cluster_tile = cutlass.min(remaining_cluster_tokens, Int32(cluster_tile_m))
    return NonSwapAbFc12WorkTileInfo(
        expert_idx=cursor.expert_idx,
        tile_m_idx=cta_token_block_idx,
        tile_n_idx=cta_output_block_idx,
        cumulative_data_physical_row=cursor.data_cumulative,
        cumulative_sf_physical_row=cursor.sf_cumulative,
        cumulative_token_block_count=cursor.token_block_cumulative,
        valid_tokens_in_cta_cluster_tile=(valid_tokens_in_cta_tile << Int32(16)) | valid_tokens_in_cluster_tile,
        phase_and_flags=phase,
    )


@cute.jit
def map_phase_interleaved_fc12_work_id(
    linear_work_id: Int32,
    phase: Int32,
    cta_id_in_mapping_cluster: cute.Coord,
    mapping_state: PhaseInterleavedFc12MappingState,
) -> Tuple[SchedulerWorkTileBase, Boolean, PhaseInterleavedFc12MappingState]:
    """Map one phase-local ID and report whether the selected stream contains it."""
    work_tile = make_fc12_done_tile(mapping_state.is_swap_ab)
    stream_has_work = Boolean(False)
    fc1_cursor = mapping_state.fc1_cursor
    fc2_cursor = mapping_state.fc2_cursor

    if phase == Int32(BlockPhase.Linear1):
        fc1_cursor = _seek_phase_cursor(linear_work_id, fc1_cursor, mapping_state)
        if linear_work_id < fc1_cursor.expert_tile_end:
            work_tile = _decode_phase_work_id(
                linear_work_id, phase, cta_id_in_mapping_cluster, fc1_cursor, mapping_state
            )
            stream_has_work = Boolean(True)
    else:
        fc2_cursor = _seek_phase_cursor(linear_work_id, fc2_cursor, mapping_state)
        if linear_work_id < fc2_cursor.expert_tile_end:
            work_tile = _decode_phase_work_id(
                linear_work_id, phase, cta_id_in_mapping_cluster, fc2_cursor, mapping_state
            )
            stream_has_work = Boolean(True)

    mapping_state.fc1_cursor = fc1_cursor
    mapping_state.fc2_cursor = fc2_cursor
    return work_tile, stream_has_work, mapping_state




__all__ = [
    "BlockPhase",
    "Fc12TaskMappingState",
    "Fc12WorkTileState",
    "NonSwapAbFc12WorkTileInfo",
    "PhaseInterleavedFc12MappingState",
    "SwapAbFc12WorkTileInfo",
    "create_fc12_task_mapping_state",
    "create_phase_interleaved_fc12_mapping_state",
    "make_fc12_done_tile",
    "map_fc12_linear_work_id",
    "map_phase_interleaved_fc12_work_id",
    "peek_ready_bit",
    "reset_phase_interleaved_cursors_for_owner",
    "resolve_phase_interleaved_fc1_claim_target",
    "rewind_fc12_mapping_cursor",
]
