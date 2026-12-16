# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Configuration for NCCL-EP algorithm, receive layout, and group capacities.

An expert input format describes the adapter contract. Runtime support also
depends on layout conversion and the expert kernel selected for the model.
"""

from dataclasses import replace
from typing import Annotated, Literal

from pydantic import Field, TypeAdapter

from vllm.config.utils import config

Algorithm = Literal["ht", "ll"]
Layout = Literal["flat", "rank_major", "expert_major"]

_VALID_ALGORITHM_LAYOUTS: set[tuple[Algorithm, Layout]] = {
    ("ht", "flat"),
    ("ht", "expert_major"),
    ("ll", "rank_major"),
    ("ll", "expert_major"),
}


def _validate_algorithm_layout(algorithm: Algorithm, layout: Layout) -> None:
    if (algorithm, layout) not in _VALID_ALGORITHM_LAYOUTS:
        raise ValueError(f"NCCL-EP does not support {algorithm}/{layout}")


def _uses_batched_experts(algorithm: Algorithm | None, layout: Layout | None) -> bool:
    return algorithm == "ll" and layout == "expert_major"


@config(frozen=True)
class NcclEPGroupConfig:
    """Communication settings for an NCCL-EP Group."""

    algorithm: Algorithm | None = None
    """Communication algorithm. An unset value inherits the default."""
    layout: Layout | None = None
    """Receive layout. An unset value inherits the default."""
    max_tokens_per_rank: Annotated[int, Field(strict=True, gt=0)] | Literal["auto"] = (
        "auto"
    )
    """Maximum number of tokens a rank can dispatch in one batch."""

    def __post_init__(self) -> None:
        if self.algorithm is not None and self.layout is not None:
            _validate_algorithm_layout(self.algorithm, self.layout)

    @property
    def uses_batched_experts(self) -> bool:
        return _uses_batched_experts(self.algorithm, self.layout)


@config(frozen=True)
class NcclEPAlgorithmLayout:
    """Resolved primary algorithm and layout with optional Group settings."""

    algorithm: Algorithm = Field(...)
    """Communication algorithm passed to NCCL-EP when creating the group."""
    layout: Layout = Field(...)
    """Native receive layout chosen when initializing a routing handle."""
    prefill: NcclEPGroupConfig | None = Field(default=None, repr=False)
    """Optional settings for the prefill Group."""
    decode: NcclEPGroupConfig | None = Field(default=None, repr=False)
    """Optional settings for the decode Group."""

    def __post_init__(self) -> None:
        _validate_algorithm_layout(self.algorithm, self.layout)

    @property
    def uses_batched_experts(self) -> bool:
        return _uses_batched_experts(self.algorithm, self.layout)

    def resolve_group_capacities(
        self,
        max_num_batched_tokens: int,
        max_decode_tokens: int,
    ) -> "NcclEPAlgorithmLayout":
        """Resolve configured capacities after the scheduler budget is known."""
        if self.prefill is None and self.decode is None:
            return self

        prefill_capacity: int = (
            self.prefill.max_tokens_per_rank
            if self.prefill is not None
            and isinstance(self.prefill.max_tokens_per_rank, int)
            else max_num_batched_tokens
        )
        if prefill_capacity < max_num_batched_tokens:
            raise ValueError(
                "NCCL-EP prefill.max_tokens_per_rank must be at least "
                f"max_num_batched_tokens ({max_num_batched_tokens})."
            )

        decode = self.decode
        if decode is not None:
            decode_capacity: int = (
                decode.max_tokens_per_rank
                if isinstance(decode.max_tokens_per_rank, int)
                else min(max_num_batched_tokens, max_decode_tokens)
            )
            same_mode = (decode.algorithm, decode.layout) == (
                self.algorithm,
                self.layout,
            )
            if decode_capacity > prefill_capacity or (
                decode_capacity == prefill_capacity and not same_mode
            ):
                raise ValueError(
                    "NCCL-EP decode.max_tokens_per_rank must be smaller than the "
                    f"prefill capacity ({prefill_capacity}) for separate Groups."
                )
            decode = replace(decode, max_tokens_per_rank=decode_capacity)

        return replace(
            self,
            prefill=NcclEPGroupConfig(
                algorithm=self.algorithm,
                layout=self.layout,
                max_tokens_per_rank=prefill_capacity,
            ),
            decode=decode,
        )


def get_default_nccl_ep_config(
    *,
    use_expert_major_for_ll: bool = False,
) -> NcclEPAlgorithmLayout:
    """Select the receive layout for the default LL algorithm."""
    return NcclEPAlgorithmLayout(
        algorithm="ll",
        layout="expert_major" if use_expert_major_for_ll else "rank_major",
    )


def resolve_nccl_ep_config(
    overrides: dict[str, object] | None,
) -> NcclEPAlgorithmLayout:
    """Resolve Group modes from nested settings or the shared shorthand."""
    if overrides is None:
        return get_default_nccl_ep_config()

    options = dict(overrides)
    prefill_options = options.get("prefill")
    if isinstance(prefill_options, dict):
        for key in ("algorithm", "layout"):
            if prefill_options.get(key) is not None:
                options.setdefault(key, prefill_options[key])

    config = TypeAdapter(NcclEPAlgorithmLayout).validate_python(options)
    prefill, decode = config.prefill, config.decode
    algorithm, layout = config.algorithm, config.layout
    if prefill is not None:
        algorithm = prefill.algorithm or algorithm
        layout = prefill.layout or layout
        prefill = replace(prefill, algorithm=algorithm, layout=layout)
    if decode is not None:
        decode = replace(
            decode,
            algorithm=decode.algorithm or algorithm,
            layout=decode.layout or layout,
        )
    return replace(
        config, algorithm=algorithm, layout=layout, prefill=prefill, decode=decode
    )


def resolve_nccl_ep_groups(
    overrides: dict[str, object] | None,
    *,
    tp_size: int,
    dp_size: int,
    pcp_size: int,
    use_ubatching: bool,
    max_num_batched_tokens: int,
    max_decode_tokens: int,
) -> NcclEPAlgorithmLayout:
    """Select prefill and decode Groups once the scheduler budget is known."""
    # Resolve "auto" from the original options when a copy has a new budget.
    mode = resolve_nccl_ep_config(overrides)
    if (
        "decode" not in (overrides or {})
        and (mode.algorithm, mode.layout) == ("ll", "rank_major")
        and tp_size == 1
        and dp_size > 1
        and pcp_size == 1
        and not use_ubatching
    ):
        decode = NcclEPGroupConfig(algorithm=mode.algorithm, layout=mode.layout)
        mode = replace(mode, decode=decode)
    return mode.resolve_group_capacities(max_num_batched_tokens, max_decode_tokens)
