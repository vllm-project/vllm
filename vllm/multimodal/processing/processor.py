# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from abc import ABC, abstractmethod
from bisect import bisect_left, bisect_right, insort
from collections import OrderedDict, defaultdict, deque
from collections.abc import Callable, Generator, ItemsView, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from enum import StrEnum
from functools import cache, lru_cache
from typing import (
    TYPE_CHECKING,
    Any,
    ClassVar,
    Generic,
    NamedTuple,
    Protocol,
    TypeAlias,
    assert_never,
)

import torch
from transformers.feature_extraction_utils import BatchFeature
from typing_extensions import TypeVar

from vllm.config import SchedulerConfig
from vllm.exceptions import PromptUpdateMismatchError, VLLMValidationError
from vllm.inputs import (
    MultiModalEncDecInput,
    MultiModalHashes,
    MultiModalInput,
    mm_enc_dec_input,
    mm_input,
)
from vllm.tokenizers import TokenizerLike
from vllm.utils.collection_utils import flatten_2d_lists, full_groupby

from ..hasher import MultiModalHasher
from ..inputs import (
    MultiModalFieldConfig,
    MultiModalFlatField,
    MultiModalKwargsItem,
    MultiModalKwargsItems,
    MultiModalKwargsOptionalItems,
    PlaceholderRange,
)
from ..parse import MultiModalDataItems, MultiModalUUIDItems, VideoProcessorItems
from ..utils import argsort_mm_positions
from ..vision_chunk import split_placeholder_by_embeds
from .context import BaseProcessingInfo, TimingContext, profiling_media
from .dummy_inputs import BaseDummyInputsBuilder, MultiModalDummyOptions
from .inputs import EPD_VIDEO_PARTITION_KEY, ProcessorInputs
from .video_kwargs import KNOWN_PER_VIDEO_KWARGS, VideoKwargScope

if TYPE_CHECKING:
    from ..cache import BaseMultiModalProcessorCache
    from ..cache.base import MultiModalProcessorCacheInItem
else:
    BaseMultiModalProcessorCache = object


@lru_cache(maxsize=2048)
def cached_encode(
    tokenizer: TokenizerLike,
    text: str,
    *,
    truncation: bool | None = None,
    add_special_tokens: bool = True,
) -> list[int]:
    """Encode text while caching repeated tokenizer calls."""
    return tokenizer.encode(
        text,
        truncation=truncation,
        add_special_tokens=add_special_tokens,
    )


class _GetMatchIndex(Protocol):
    def __call__(
        self,
        prompt: list[int],
        start_idx: int = 0,
    ) -> int | None: ...


class _GetTextMatchIndex(Protocol):
    def __call__(
        self,
        tokenizer: TokenizerLike,
        prompt: str,
        start_idx: int = 0,
    ) -> int | None: ...


@dataclass(slots=True)
class PromptIndex:
    """Resolves to an index in the prompt."""

    get_match_index: _GetMatchIndex

    get_text_match_index: _GetTextMatchIndex
    """
    Resolves the index against a decoded text prompt.

    Used only by the private text-based fallback of
    [`BaseMultiModalProcessor._apply_prompt_updates`][vllm.multimodal.processing.BaseMultiModalProcessor].
    """


class PromptIndexTargets:
    @staticmethod
    def start() -> PromptIndex:
        """Resolves to the start of the prompt (before the first token).

        This results in a match even if the prompt is empty.
        """
        return PromptIndex(
            lambda prompt, start_idx=0: 0,
            lambda tokenizer, prompt, start_idx=0: 0,
        )

    @staticmethod
    def prefix(seq: list[int]) -> PromptIndex:
        """Resolves to a location in the prompt after the given prefix."""

        def get_match_index(
            prompt: list[int],
            start_idx: int = 0,
        ) -> int | None:
            if start_idx != 0:
                return None

            match_idx = len(seq)
            return match_idx if prompt[:match_idx] == seq else None

        def get_text_match_index(
            tokenizer: TokenizerLike,
            prompt: str,
            start_idx: int = 0,
        ) -> int | None:
            if start_idx != 0:
                return None

            prefix = tokenizer.decode(seq)
            match_idx = len(prefix)
            return match_idx if prompt[:match_idx] == prefix else None

        return PromptIndex(get_match_index, get_text_match_index)

    @staticmethod
    def end() -> PromptIndex:
        """Resolves to the end of the prompt (after the last token).

        This results in a match even if the prompt is empty.
        """
        return PromptIndex(
            lambda prompt, start_idx=0: len(prompt),
            lambda tokenizer, prompt, start_idx=0: len(prompt),
        )


UpdateTarget: TypeAlias = list[int] | PromptIndex
"""
The token sequence to update.
"""

PromptUpdateTarget: TypeAlias = Callable[[int], UpdateTarget] | UpdateTarget
"""
Given the index of the processed item within
[`modality`][vllm.multimodal.processing.PromptUpdate.modality],
output the corresponding token sequence.

For convenience, you can directly pass in the token sequence
instead of a function if it does not depend on the input.
"""


@dataclass(slots=True)
class PromptUpdateDetails:
    """Details about the token sequence that is part of the update."""

    full: list[int]
    """The full content."""

    is_embed: Callable[[list[int]], torch.Tensor] | None = None
    """
    Given [`full`][vllm.multimodal.processing.PromptUpdateDetails.full],
    return a boolean mask of shape `(len(full),)` indicating which positions
    of `full` to assign embeddings to.

    `None` (default) means to assign embeddings to all positions of `full`.

    The embeddings are obtained by calling
    [`SupportsMultiModal.embed_multimodal`][vllm.model_executor.models.interfaces.SupportsMultiModal.embed_multimodal].
    """

    @staticmethod
    def from_seq(seq: list[int]) -> "PromptUpdateDetails":
        return PromptUpdateDetails(full=seq)

    @staticmethod
    def select_token_id(
        seq: list[int],
        embed_token_id: int,
    ) -> "PromptUpdateDetails":
        def is_embed(full: list[int]) -> torch.Tensor:
            return torch.tensor(full) == embed_token_id

        return PromptUpdateDetails(full=seq, is_embed=is_embed)

    @staticmethod
    def select_token_ids(
        seq: list[int],
        embed_token_ids: list[int],
    ) -> "PromptUpdateDetails":
        def is_embed(full: list[int]) -> torch.Tensor:
            return torch.isin(
                torch.tensor(full),
                torch.tensor(embed_token_ids),
            )

        return PromptUpdateDetails(full=seq, is_embed=is_embed)


PromptUpdateInfo: TypeAlias = list[int] | PromptUpdateDetails
"""
The token sequence that is part of the update.

If only part of the content corresponds to feature placeholders, you can
use [`PromptUpdateDetails`][vllm.multimodal.processing.PromptUpdateDetails] to
specify which part.
"""

PromptUpdateContent: TypeAlias = Callable[[int], PromptUpdateInfo] | PromptUpdateInfo
"""
Given the index of the processed item within
[`modality`][vllm.multimodal.processing.PromptUpdate.modality],
output the corresponding token sequence.

For convenience, you can directly pass in the token sequence
instead of a function if it does not depend on the input.
"""


class UpdateMode(StrEnum):
    INSERT = "insert"
    REPLACE = "replace"


@dataclass(slots=True)
class PromptUpdate(ABC):
    """Defines how to update a prompt with placeholder tokens.

    Note:
        The target and content are token sequences. When converting text
        to token sequences, remember to encode it with
        `add_special_tokens=False` to match how the prompt itself is
        tokenized. Otherwise, the updated prompt may contain duplicated
        special tokens or fail to match the target.

    """

    modality: str
    """The modality for which the update is made."""

    target: PromptUpdateTarget
    """The token sequence to update."""

    @property
    @abstractmethod
    def content(self) -> PromptUpdateContent:
        """The placeholder tokens that are part of the update."""
        raise NotImplementedError

    @property
    @abstractmethod
    def mode(self) -> UpdateMode:
        """Defines how to update the prompt."""
        raise NotImplementedError

    def _resolve_target(self, item_idx: int) -> UpdateTarget:
        target = self.target
        if callable(target):
            target = target(item_idx)

        return target

    def _resolve_content(self, item_idx: int) -> PromptUpdateDetails:
        content = self.content
        if callable(content):
            content = content(item_idx)

        if not isinstance(content, PromptUpdateDetails):
            content = PromptUpdateDetails.from_seq(content)

        return content

    def resolve(self, item_idx: int) -> "ResolvedPromptUpdate":
        """Given the index of the processed item within
        [`modality`][vllm.multimodal.processing.PromptUpdate.modality],
        output a copy of this object with its lazy attributes resolved.
        """
        return ResolvedPromptUpdate(
            modality=self.modality,
            item_idx=item_idx,
            mode=self.mode,
            target=self._resolve_target(item_idx),
            content=self._resolve_content(item_idx),
        )


@dataclass(slots=True)
class PromptInsertion(PromptUpdate):
    """Defines how to insert placeholder tokens into a prompt.

    Example:
    For each image, insert a number of `<image>` feature placeholders
    equal to the feature size of the vision encoder after the `<s>` token:

    ```python
    PromptInsertion(
        modality="image",
        target=[bos_token_id],
        insertion=[image_token_id] * image_feature_size,
    )
    ```

    Insert these tokens at the start of the prompt:

    ```python
    PromptInsertion(
        modality="image",
        target=PromptIndexTargets.start(),
        insertion=[image_token_id] * image_feature_size,
    )
    ```

    Insert these tokens after a prefix `Images:`:

    ```python
    PromptInsertion(
        modality="image",
        target=PromptIndexTargets.prefix(images_prefix_token_ids),
        insertion=[image_token_id] * image_feature_size,
    )
    ```

    Insert these tokens at the end of the prompt:

    ```python
    PromptInsertion(
        modality="image",
        target=PromptIndexTargets.end(),
        insertion=[image_token_id] * image_feature_size,
    )
    ```

    """

    insertion: PromptUpdateContent = field(repr=False)
    """
    Given the index of the processed item within
    [`modality`][vllm.multimodal.processing.PromptUpdate.modality],
    output the token sequence to insert right after
    [`target`][vllm.multimodal.processing.PromptUpdate.target].

    For convenience, you can directly pass in the token sequence
    instead of a function if it does not depend on the input.
    """

    @property
    def content(self) -> PromptUpdateContent:
        return self.insertion

    @property
    def mode(self) -> UpdateMode:
        return UpdateMode.INSERT


@dataclass(slots=True)
class PromptReplacement(PromptUpdate):
    """Defines how to replace portions of an input prompt with placeholder tokens.

    Example:
    For each image, replace one `<image>` input placeholder in the prompt
    with a number of `<image>` feature placeholders
    equal to the feature size of the vision encoder:

    ```python
    PromptReplacement(
        modality="image",
        target=[image_token_id],
        replacement=[image_token_id] * image_feature_size,
    )
    ```

    As above, but further pad the feature placeholders with `<image_bos>`
    and `<image_eos>`, which are not supposed to be passed to the vision
    encoder:

    ```python
    PromptReplacement(
        modality="image",
        target=[image_token_id],
        replacement=PromptUpdateDetails(
            full=(
                [image_bos_id] + [image_token_id] * image_feature_size + [image_eos_id]
            ),
            is_embed=lambda full: torch.tensor(full) == image_token_id,
        ),
    )
    ```

    """

    replacement: PromptUpdateContent = field(repr=False)
    """
    Given the index of the processed item within
    [`modality`][vllm.multimodal.processing.PromptUpdate.modality],
    output the token sequence to replace
    [`target`][vllm.multimodal.processing.PromptUpdate.target].

    For convenience, you can directly pass in the token sequence
    instead of a function if it does not depend on the input.
    """

    @property
    def content(self) -> PromptUpdateContent:
        return self.replacement

    @property
    def mode(self) -> UpdateMode:
        return UpdateMode.REPLACE


class _HasModalityAttr(Protocol):
    modality: str


class _HasModalityProp(Protocol):
    @property
    def modality(self) -> str: ...


_M = TypeVar("_M", bound=_HasModalityAttr | _HasModalityProp)


def full_groupby_modality(values: Iterable[_M]) -> ItemsView[str, list[_M]]:
    """Convenience function to apply
    [`full_groupby`][vllm.utils.collection_utils.full_groupby]
    based on modality.
    """
    return full_groupby(values, key=lambda x: x.modality)


class PromptTargetMatch(NamedTuple):
    start_idx: int
    end_idx: int


@dataclass(frozen=True, slots=True)
class ResolvedPromptUpdate:
    """A [`PromptUpdate`][vllm.multimodal.processing.PromptUpdate] with its
    lazy attributes resolved.
    """

    modality: str
    """The modality for which the update is made."""

    item_idx: int
    """The index within `modality` of the item this update pertains to."""

    mode: UpdateMode
    """Defines how to update the prompt."""

    target: UpdateTarget
    """The token sequence to update."""

    content: PromptUpdateDetails = field(repr=False)
    """The placeholder tokens that are part of the update."""

    def iter_token_matches(
        self,
        prompt: list[int],
        *,
        start_idx: int = 0,
    ) -> Generator[PromptTargetMatch]:
        """Yield each instance of `self.target` found in `prompt`."""
        target = self.target

        if isinstance(target, PromptIndex):
            match_idx = target.get_match_index(prompt, start_idx)
            if match_idx is not None:
                yield PromptTargetMatch(match_idx, match_idx)

            return

        for match in iter_token_matches(prompt, target, start_idx=start_idx):
            yield PromptTargetMatch(match.start_idx, match.end_idx)

    def with_target(self, target: UpdateTarget):
        return replace(self, target=target)

    def with_content(self, content: PromptUpdateInfo):
        if not isinstance(content, PromptUpdateDetails):
            content = PromptUpdateDetails.from_seq(content)

        return replace(self, content=content)


class _TokenMatch(NamedTuple):
    start_idx: int
    end_idx: int


def iter_token_matches(
    token_ids: list[int],
    match_ids: list[int],
    *,
    start_idx: int = 0,
) -> Generator[_TokenMatch]:
    """Yield each occurrence of `match_ids` in `token_ids`.

    Note that empty matches are ignored.
    """
    if start_idx < 0:
        raise ValueError("start_idx must be non-negative")

    prompt_len = len(token_ids)
    match_len = len(match_ids)

    if match_len == 0:
        return

    first_id = match_ids[0]
    last_start_idx = prompt_len - match_len

    while start_idx <= last_start_idx:
        # Fast-forward to the next candidate position using a C-level scan
        try:
            start_idx = token_ids.index(first_id, start_idx, last_start_idx + 1)
        except ValueError:
            return

        end_idx = start_idx + match_len

        if token_ids[start_idx:end_idx] == match_ids:
            yield _TokenMatch(start_idx=start_idx, end_idx=end_idx)

            # Exclude overlapping matches
            start_idx = end_idx
        else:
            start_idx += 1


def replace_token_matches(
    token_ids: list[int],
    match_ids: list[int],
    new_ids: list[int],
) -> list[int]:
    """Replace each occurrence of `match_ids` in `token_ids`
    with `new_ids`.

    Note that empty matches are ignored.
    """
    out_seqs = list[list[int]]()
    prev_end_idx = 0

    for match in iter_token_matches(token_ids, match_ids):
        start_idx = match.start_idx
        end_idx = match.end_idx

        out_seqs.append(token_ids[prev_end_idx:start_idx])
        out_seqs.append(new_ids)
        prev_end_idx = end_idx

    out_seqs.append(token_ids[prev_end_idx:])

    return flatten_2d_lists(out_seqs)


@dataclass(slots=True)
class PlaceholderFeaturesInfo:
    modality: str
    item_idx: int
    start_idx: int
    tokens: list[int]
    is_embed: torch.Tensor | None

    @property
    def length(self) -> int:
        return len(self.tokens)

    def to_range(self) -> PlaceholderRange:
        # TODO: Is it worth it to optimize this by stripping the
        # leading and ending positions where `is_embed=False`?
        return PlaceholderRange(
            offset=self.start_idx,
            length=self.length,
            is_embed=self.is_embed,
        )


class _MatchedUpdate(NamedTuple):
    """A resolved update selected for a match in the original prompt."""

    priority: int
    """The original item order used to preserve match tie-breaking."""

    update: ResolvedPromptUpdate
    """The selected update for the multimodal item."""

    update_idx: int
    """The selected update's index within the item's alternatives."""

    match: PromptTargetMatch
    """The target range in the original prompt."""


_UpdateQueue: TypeAlias = deque[tuple[int, Sequence[ResolvedPromptUpdate]]]
"""
Items with the same ordered match rules, stored as `(priority, alternatives)`.
"""

_QueueMatch: TypeAlias = tuple[_UpdateQueue, PromptTargetMatch, int]
"""A queue together with its next match and selected alternative index."""


def _target_key(target: UpdateTarget) -> tuple[str, object]:
    """Return a hashable key that preserves target matching semantics."""
    if isinstance(target, PromptIndex):
        return ("index", id(target))

    return ("tokens", tuple(target))


def _compile_prompt_update_queues(
    mm_prompt_updates: "MultiModalPromptUpdates",
) -> dict[
    tuple[tuple[UpdateMode, tuple[str, object]], ...],
    _UpdateQueue,
]:
    """Group items with identical match rules into ordered queues."""
    queues_by_signature = dict[
        tuple[tuple[UpdateMode, tuple[str, object]], ...],
        _UpdateQueue,
    ]()
    priority = 0

    for modality_updates in mm_prompt_updates.values():
        for updates in modality_updates:
            signature = tuple(
                (update.mode, _target_key(update.target)) for update in updates
            )
            queues_by_signature.setdefault(signature, deque()).append(
                (priority, updates)
            )
            priority += 1

    return queues_by_signature


_IterMatches: TypeAlias = Callable[
    [ResolvedPromptUpdate, int],
    Generator[PromptTargetMatch, None, None],
]
"""Yields each match of an update's target, given the search start index."""


def _find_queue_match(
    queue: _UpdateQueue,
    iter_matches: _IterMatches,
    *,
    start_idx: int,
    mode: UpdateMode | None = None,
) -> tuple[PromptTargetMatch, int] | None:
    """Find the first matching alternative for the next queued item."""
    _, updates = queue[0]
    for update_idx, update in enumerate(updates):
        if mode is not None and update.mode != mode:
            continue

        match = next(iter_matches(update, start_idx), None)
        if match is not None:
            return match, update_idx

    return None


def _next_priority(queue: _UpdateQueue) -> int:
    """Return the original priority of the next queued item."""
    priority, _ = queue[0]
    return priority


def _plan_prompt_updates_with(
    mm_prompt_updates: "MultiModalPromptUpdates",
    iter_matches: _IterMatches,
) -> tuple[list[_MatchedUpdate], "MultiModalPromptUpdatesApplyResult"]:
    """Plan non-overlapping prompt updates before rendering the output."""
    queues = list(_compile_prompt_update_queues(mm_prompt_updates).values())
    result: MultiModalPromptUpdatesApplyResult = {
        modality: [None] * len(items) for modality, items in mm_prompt_updates.items()
    }
    planned_updates = list[_MatchedUpdate]()
    prev_end_idx = 0

    while queues:
        first_matches = list[_QueueMatch]()
        for queue in queues:
            queue_match = _find_queue_match(
                queue,
                iter_matches,
                start_idx=prev_end_idx,
            )
            if queue_match is not None:
                prompt_match, update_idx = queue_match
                first_matches.append((queue, prompt_match, update_idx))

        if not first_matches:
            break

        mode_queue, _, mode_update_idx = min(
            first_matches,
            key=lambda item: _next_priority(item[0]),
        )
        _, mode_updates = mode_queue[0]
        mode = mode_updates[mode_update_idx].mode

        mode_matches = list[_QueueMatch]()
        for queue, prompt_match, first_update_idx in first_matches:
            if queue[0][1][first_update_idx].mode == mode:
                mode_matches.append((queue, prompt_match, first_update_idx))
                continue

            queue_match = _find_queue_match(
                queue,
                iter_matches,
                start_idx=prev_end_idx,
                mode=mode,
            )
            if queue_match is not None:
                prompt_match, update_idx = queue_match
                mode_matches.append((queue, prompt_match, update_idx))

        updates_to_apply = list[_MatchedUpdate]()
        non_empty_replacements = list[_QueueMatch]()
        for queue, match, update_idx in mode_matches:
            if mode == UpdateMode.REPLACE and match.start_idx != match.end_idx:
                non_empty_replacements.append((queue, match, update_idx))
            else:
                while queue:
                    priority, updates = queue.popleft()
                    updates_to_apply.append(
                        _MatchedUpdate(
                            priority=priority,
                            update=updates[update_idx],
                            update_idx=update_idx,
                            match=match,
                        )
                    )

        if non_empty_replacements:
            queue, match, update_idx = min(
                non_empty_replacements,
                key=lambda item: (item[1], _next_priority(item[0])),
            )
            priority, updates = queue.popleft()
            updates_to_apply.append(
                _MatchedUpdate(
                    priority=priority,
                    update=updates[update_idx],
                    update_idx=update_idx,
                    match=match,
                )
            )

        updates_to_apply.sort(key=lambda item: (item.match, item.priority))
        for matched_update in updates_to_apply:
            update = matched_update.update
            result[update.modality][update.item_idx] = matched_update.update_idx
            prev_end_idx = matched_update.match.end_idx
        planned_updates.extend(updates_to_apply)
        queues = [queue for queue in queues if queue]

    return planned_updates, result


def _plan_prompt_updates(
    prompt: list[int],
    mm_prompt_updates: "MultiModalPromptUpdates",
) -> tuple[list[_MatchedUpdate], "MultiModalPromptUpdatesApplyResult"]:
    """Plan non-overlapping prompt updates before rendering the output."""
    return _plan_prompt_updates_with(
        mm_prompt_updates,
        lambda update, start_idx: update.iter_token_matches(
            prompt, start_idx=start_idx
        ),
    )


def _all_items_found(
    mm_item_counts: dict[str, int],
    mm_found_counts: dict[str, int],
) -> bool:
    return all(
        item_idx >= mm_item_counts[modality]
        for modality, item_idx in mm_found_counts.items()
    )


def _apply_matches(
    prompt: list[int],
    mm_prompt_updates: "MultiModalPromptUpdates",
) -> tuple[list[list[int]], "MultiModalPromptUpdatesApplyResult"]:
    out_seqs = list[list[int]]()
    matched_updates, result = _plan_prompt_updates(prompt, mm_prompt_updates)

    prev_end_idx = 0
    for matched_update in matched_updates:
        update = matched_update.update
        match = matched_update.match

        if update.mode == UpdateMode.INSERT:
            end_idx_to_insert = match.end_idx
        elif update.mode == UpdateMode.REPLACE:
            end_idx_to_insert = match.start_idx
        else:
            assert_never(update.mode)

        out_seqs.append(prompt[prev_end_idx:end_idx_to_insert])
        out_seqs.append(update.content.full)
        prev_end_idx = match.end_idx

    out_seqs.append(prompt[prev_end_idx:])

    return out_seqs, result


def apply_token_matches(
    prompt: list[int],
    mm_prompt_updates: "MultiModalPromptUpdates",
) -> tuple[list[int], "MultiModalPromptUpdatesApplyResult"]:
    """Apply the updates in `mm_prompt_updates` to `prompt`.

    Matches are exclusive even when multiple modalities share
    the same placeholder tokens. In that case, the modality that
    appears earlier in `mm_prompt_updates` takes priority.
    """
    token_id_seqs, result = _apply_matches(prompt, mm_prompt_updates)

    return flatten_2d_lists(token_id_seqs), result


def _apply_token_matches_with_placeholders(
    token_ids: list[int],
    mm_prompt_updates: "MultiModalPromptUpdates",
) -> tuple[
    list[int],
    "MultiModalPromptUpdatesApplyResult",
    Mapping[str, list[PlaceholderFeaturesInfo]],
]:
    matched_updates, result = _plan_prompt_updates(token_ids, mm_prompt_updates)
    placeholders: dict[str, list[PlaceholderFeaturesInfo]] = {
        modality: [] for modality in mm_prompt_updates
    }

    new_token_ids = list[int]()
    prev_end_idx = 0
    for matched_update in matched_updates:
        update = matched_update.update
        match = matched_update.match

        if update.mode == UpdateMode.INSERT:
            end_idx_to_insert = match.end_idx
        elif update.mode == UpdateMode.REPLACE:
            end_idx_to_insert = match.start_idx
        else:
            assert_never(update.mode)

        new_token_ids.extend(token_ids[prev_end_idx:end_idx_to_insert])
        start_idx = len(new_token_ids)

        tokens = update.content.full
        if tokens:
            content_is_embed = update.content.is_embed
            if content_is_embed is not None:
                content_is_embed = content_is_embed(tokens)

            placeholders[update.modality].append(
                PlaceholderFeaturesInfo(
                    modality=update.modality,
                    item_idx=update.item_idx,
                    start_idx=start_idx,
                    tokens=tokens,
                    is_embed=content_is_embed,
                )
            )
            new_token_ids.extend(tokens)

        prev_end_idx = match.end_idx

    new_token_ids.extend(token_ids[prev_end_idx:])

    # Items with distinct targets (e.g. `<|image_2|>` before `<|image_1|>`)
    # can be matched out of order, but callers index placeholders by item
    for modality_placeholders in placeholders.values():
        modality_placeholders.sort(key=lambda p: p.item_idx)

    return new_token_ids, result, placeholders


def _iter_placeholders(
    prompt: list[int],
    mm_prompt_updates: "MultiModalPromptUpdates",
) -> Iterable[PlaceholderFeaturesInfo]:
    """Yield each set of placeholder tokens found in `prompt`.

    Matches are exclusive even when multiple modalities share
    the same placeholder tokens. In that case, the modality that
    appears earlier in `mm_prompt_updates` takes priority.

    Note that empty matches are ignored.
    """
    mm_item_counts = {m: len(items) for m, items in mm_prompt_updates.items()}
    item_idx_by_modality = {modality: 0 for modality in mm_prompt_updates}

    if _all_items_found(mm_item_counts, item_idx_by_modality):
        return

    prompt_len = len(prompt)
    start_idx = 0

    # The current (unfound) item's updates for each modality; rebuilt
    # whenever an item is found. Items are only resolved once the scan
    # reaches them.
    candidates: list[tuple[str, ResolvedPromptUpdate, list[int]]] | None = None

    while start_idx < prompt_len:
        if candidates is None:
            candidates = [
                (modality, update, update.content.full)
                for modality, modality_updates in mm_prompt_updates.items()
                if item_idx_by_modality[modality] < mm_item_counts.get(modality, 0)
                for update in modality_updates[item_idx_by_modality[modality]]
            ]
            if not candidates:
                return

        found = False
        first_token = prompt[start_idx]

        for modality, update, content_tokens_full in candidates:
            content_len_full = len(content_tokens_full)
            end_idx_full = start_idx + content_len_full

            if content_len_full == 0 or end_idx_full > prompt_len:
                continue

            # Check the first token before comparing the full slice
            if (
                first_token == content_tokens_full[0]
                and prompt[start_idx:end_idx_full] == content_tokens_full
            ):
                content = update.content
                content_is_embed = content.is_embed
                if content_is_embed is not None:
                    content_is_embed = content_is_embed(content.full)

                yield PlaceholderFeaturesInfo(
                    modality=modality,
                    item_idx=item_idx_by_modality[modality],
                    start_idx=start_idx,
                    tokens=content_tokens_full,
                    is_embed=content_is_embed,
                )

                # Exclude overlapping matches
                start_idx = end_idx_full
                item_idx_by_modality[modality] += 1
                if _all_items_found(mm_item_counts, item_idx_by_modality):
                    return

                candidates = None
                found = True
                break

        if not found:
            start_idx += 1


def find_mm_placeholders(
    prompt: list[int],
    mm_prompt_updates: "MultiModalPromptUpdates",
) -> Mapping[str, list[PlaceholderFeaturesInfo]]:
    it = _iter_placeholders(prompt, mm_prompt_updates)
    return dict(full_groupby_modality(it))


MultiModalIsCached = dict[str, list[bool]]
"""
A collection of the `is_cached` flag for each item, with a similar structure as
[`MultiModalKwargsItems`][vllm.multimodal.inputs.MultiModalKwargsItems].
"""

MultiModalPromptUpdates = Mapping[str, Sequence[Sequence[ResolvedPromptUpdate]]]
"""
A collection of prompt updates with a similar structure as
[`MultiModalKwargsItems`][vllm.multimodal.inputs.MultiModalKwargsItems].
"""

MultiModalPromptUpdatesApplyResult = Mapping[str, list[int | None]]
"""
For an item `MultiModalPromptUpdates[k][i]`,
`MultiModalPromptUpdatesApplyResult[k][i]` represents the index of the
`ResolvedPromptUpdate` instance that has been applied, or `None` if none of the
`ResolvedPromptUpdate` instances have been applied.
"""

_I = TypeVar("_I", bound=BaseProcessingInfo)


class HFMultiModalInputs(NamedTuple):
    hf_data: dict[str, object]
    """The data inputs to the HF processor."""

    hf_kwargs: Mapping[str, object]
    """The non-data inputs to the HF processor."""

    passthrough_data: dict[str, object]
    """The inputs to assign to the output of the HF processor,
    instead of passing them to the HF processor."""


_ChunkManifest: TypeAlias = tuple[
    Sequence["ResolvedPromptUpdate"], list[tuple[str, int]]
]


class MultiModalProcessingResult(NamedTuple):
    prompt_ids: list[int]
    kwargs: MultiModalKwargsOptionalItems
    hashes: MultiModalHashes
    prompt_updates: MultiModalPromptUpdates
    is_cached: MultiModalIsCached | None = None


def _decode_with_added_spans(
    tokenizer: TokenizerLike,
    token_ids: list[int],
    added_tokens: Mapping[int, str],
    decode_one: Callable[[int], str],
) -> tuple[str, list[tuple[int, int, list[int]]]] | None:
    """Decode `token_ids` and split them into segments, each being an added
    token or a run of other tokens, with its `(start, end, token_ids)` span in
    the decoded text.

    Added tokens are decoded on their own, without the spaces that some slow
    tokenizers put around them. Each run of other tokens is decoded after the
    added token preceding it, so that context-dependent decoders (e.g.
    stripping a leading space only at the start of the text) behave as in a
    full decode.
    Returns `None` if a run cannot be separated from its context.
    """
    pieces = list[str]()
    segments = list[tuple[int, int, list[int]]]()
    text_len = 0
    run_start = 0
    for i, token_id in enumerate([*token_ids, None]):
        if token_id is not None and token_id not in added_tokens:
            continue

        if run_start < i:
            run = token_ids[run_start:i]
            context_text = decode_one(token_ids[run_start - 1]) if run_start else ""
            text = tokenizer.decode(token_ids[max(run_start - 1, 0) : i])
            if not text.startswith(context_text):
                return None
            pieces.append(text[len(context_text) :])
            segments.append((text_len, text_len + len(pieces[-1]), run))
            text_len += len(pieces[-1])

        if token_id is not None:
            content = added_tokens[token_id]
            text = decode_one(token_id)
            pieces.append(content if text.strip() == content else text)
            segments.append((text_len, text_len + len(pieces[-1]), [token_id]))
            text_len += len(pieces[-1])
        run_start = i + 1

    return "".join(pieces), segments


class BaseMultiModalProcessor(ABC, Generic[_I]):
    """Abstract base class to process multi-modal inputs to be used in vLLM.

    Not to be confused with `transformers.ProcessorMixin`.
    """

    requires_tokenizer: ClassVar[bool] = True
    requires_rust_frontend: ClassVar[bool] = False
    """Only the Rust frontend preprocesses this model's media input, so
    `VLLM_USE_RUST_FRONTEND=auto` selects it while media input is on."""
    per_video_kwargs: ClassVar[Mapping[str, VideoKwargScope]] = {}
    """Fields whose list values are indexed by video position."""

    def __init__(
        self,
        info: _I,
        dummy_inputs: "BaseDummyInputsBuilder[_I]",
    ) -> None:
        super().__init__()

        if self.requires_tokenizer and info.ctx.tokenizer is None:
            raise ValueError(
                f"{type(self).__name__} requires a tokenizer and cannot be "
                "initialized when `skip_tokenizer_init=True`. Disable "
                "`--skip-tokenizer-init`."
            )

        self.info = info
        self.dummy_inputs = dummy_inputs

        self.data_parser = self.info.get_data_parser()
        self._chunk_manifests: OrderedDict[tuple[int, str], _ChunkManifest] = (
            OrderedDict()
        )

    def get_dummy_inputs(
        self,
        seq_len: int,
        mm_counts: Mapping[str, int],
        mm_options: MultiModalDummyOptions,
    ) -> ProcessorInputs:
        """Build the input which, after processing, results in
        the maximum possible number of placeholder tokens.

        Args:
            seq_len: Sequence length
            mm_counts: Count of items per modality
            mm_options: Configurable options per modality (optional)

        """
        builder = self.dummy_inputs
        dummy_text = builder.get_dummy_text(mm_counts)
        dummy_mm_data = builder.get_dummy_mm_data(seq_len, mm_counts, mm_options)
        dummy_mm_items = self.info.parse_mm_data(dummy_mm_data, validate=False)

        tokenizer = self.info.ctx.tokenizer
        dummy_prompt: list[int]
        if tokenizer is None:
            # Tokenizer-less models (e.g. `skip_tokenizer_init=True`) only
            # accept embeddings and have an empty dummy text, so there are no
            # prompt tokens.
            dummy_prompt = []
        else:
            dummy_prompt = cached_encode(tokenizer, dummy_text, truncation=False)

        return ProcessorInputs(
            prompt=dummy_prompt,
            mm_data_items=dummy_mm_items,
        )

    def get_dummy_mm_inputs(
        self,
        mm_counts: Mapping[str, int],
        *,
        cache: BaseMultiModalProcessorCache | None = None,
        scheduler_config: "SchedulerConfig | None" = None,
        seq_len: int | None = None,
    ) -> MultiModalInput:
        """Create dummy data for profiling the memory usage of a model."""
        model_config = self.info.ctx.model_config
        if seq_len is None:
            seq_len = self.info.get_dummy_seq_len(model_config.max_model_len)
        if scheduler_config is not None and scheduler_config.enable_chunked_prefill:
            seq_len = min(seq_len, scheduler_config.max_num_batched_tokens)

        mm_config = model_config.get_multimodal_config()

        processor_inputs = self.get_dummy_inputs(
            seq_len=seq_len,
            mm_counts=mm_counts,
            mm_options=mm_config.limit_per_prompt,
        )
        processor_inputs.cache = cache

        with profiling_media():
            mm_inputs = self.apply(
                processor_inputs,
                timing_ctx=TimingContext(enabled=False),
            )

        prompt_token_ids = mm_inputs["prompt_token_ids"]
        total_len = len(prompt_token_ids)
        if total_len < seq_len:
            prompt_token_ids.extend([0] * (seq_len - total_len))

        return mm_inputs

    def __call__(
        self,
        prompt: str | list[int],
        mm_items: MultiModalDataItems,
        mm_uuid_items: MultiModalUUIDItems | None = None,
        hf_processor_mm_kwargs: Mapping[str, object] | None = None,
        cache: BaseMultiModalProcessorCache | None = None,
    ) -> MultiModalInput:
        if isinstance(prompt, str):
            tokenizer = self.info.get_tokenizer()
            prompt = tokenizer.encode(
                prompt,
                **self.info.default_tok_params.get_encode_kwargs(),
            )

        processor_inputs = ProcessorInputs(
            prompt,
            mm_items,
            mm_uuid_items,
            hf_processor_mm_kwargs=hf_processor_mm_kwargs or {},
            cache=cache,
        )

        return self.apply(processor_inputs, TimingContext(enabled=False))

    @abstractmethod
    def _get_mm_fields_config(
        self,
        hf_inputs: BatchFeature,
        hf_processor_mm_kwargs: Mapping[str, object],
    ) -> Mapping[str, MultiModalFieldConfig]:
        """Given the HF-processed data, output the metadata of each field."""
        raise NotImplementedError

    def build_mm_kwargs_from_processed_tensors(
        self,
        tensors: Mapping[str, torch.Tensor],
    ) -> MultiModalKwargsItems:
        """Build multimodal kwargs from this processor's batched output tensors.

        Args:
            tensors: Batched processor outputs keyed by field name.

        Returns:
            The items, with this model's field metadata restored.

        Raises:
            ValueError: If `tensors` has fields the model does not declare,
                only CPU-side metadata fields, or a flat field whose sizes
                don't cover its tensor exactly.

        """
        hf_inputs = BatchFeature(dict(tensors))
        fields_config = self._get_mm_fields_config(hf_inputs, {})
        if unknown_fields := set(tensors).difference(fields_config):
            raise ValueError(
                "Processed multimodal tensor bundle contains unsupported fields: "
                f"{sorted(unknown_fields)}"
            )
        # Fields kept on the CPU (e.g. the image grid) are metadata; without
        # any other field there is nothing for the encoder.
        if all(fields_config[key].field.keep_on_cpu for key in tensors):
            raise ValueError(
                "Processed multimodal tensor bundle has only metadata fields "
                f"{sorted(tensors)} and no encoder input"
            )

        # The field sizes (e.g. from the image grid) must cover a flat tensor
        # exactly: slicing past the end or leaving rows unused drops data
        # silently, and negative sizes slice from the end.
        for key, config in fields_config.items():
            data = tensors.get(key)
            if data is None or not isinstance(config.field, MultiModalFlatField):
                continue
            end: int | None = None
            for item_slice in config.field.slices:
                index = (item_slice,) if isinstance(item_slice, slice) else item_slice
                if not isinstance(index[-1], slice):
                    continue
                dim, s = len(index) - 1, index[-1]
                length = data.shape[dim] if dim < data.ndim else -1
                start = 0 if s.start is None else s.start
                stop = length if s.stop is None else s.stop
                if s.step not in (None, 1) or not 0 <= start <= stop <= length:
                    raise ValueError(
                        f"Processed multimodal tensor {key!r} has shape "
                        f"{tuple(data.shape)}, which doesn't match its field sizes"
                    )
                end = max(stop, end or 0)
            if end is not None and end != length:
                raise ValueError(
                    f"Processed multimodal tensor {key!r} has shape "
                    f"{tuple(data.shape)}, but its field sizes cover {end} entries"
                )
        return MultiModalKwargsItems.from_hf_inputs(hf_inputs, fields_config)

    def validate_mm_field_layout(
        self, modality: str, item: MultiModalKwargsItem
    ) -> None:
        """Check the batching layout of a transported item against this processor."""
        from transformers.feature_extraction_utils import BatchFeature

        # Undo the per-item split before asking the processor for its layout.
        # For a single tensor, reducing a flat or batched field needs no copy.
        try:
            data = BatchFeature(
                data={key: elem.field.reduce_data([elem]) for key, elem in item.items()}
            )
            fields = self._get_mm_fields_config(data, {})
        except (AttributeError, IndexError, KeyError, RuntimeError, TypeError) as exc:
            raise ValueError("Cannot determine multimodal feature layout") from exc

        for key, elem in item.items():
            if (config := fields.get(key)) is None:
                continue
            expected = config.field
            actual = elem.field
            if config.modality != modality or type(expected) is not type(actual):
                raise ValueError(
                    f"Invalid batching layout for {modality} field {key!r}"
                )
            if (
                isinstance(expected, MultiModalFlatField)
                and isinstance(actual, MultiModalFlatField)
                and expected.dim != actual.dim
            ):
                raise ValueError(
                    f"Invalid batching dimension for {modality} field {key!r}"
                )

    def validate_preprocessed_item(
        self,
        modality: str,
        item: MultiModalKwargsItem,
        *,
        placeholder_length: int,
        metadata_only: bool,
        allow_metadata_only: bool,
    ) -> None:
        """Raise `ValueError` for invalid preprocessed input before admission.

        `metadata_only` describes the submitted item. `allow_metadata_only`
        indicates that a remote cache consumer can supply its embeddings.
        """
        if modality == "image" and not metadata_only:
            self.validate_mm_field_layout(modality, item)

    @abstractmethod
    def _get_prompt_updates(
        self,
        mm_items: MultiModalDataItems,
        hf_processor_mm_kwargs: Mapping[str, object],
        out_mm_kwargs: MultiModalKwargsItems,
    ) -> Sequence[PromptUpdate]:
        """Given the original multi-modal items for this modality
        and HF-processed data, output the updates to perform.

        The information returned by this method is used to update token inputs
        which bypass the HF processor. It is also used to update the output of
        HF processor if the HF process does not apply prompt updates to text
        inputs.

        Moreover, this information is critical to determine the token positions
        in order to construct
        [`PlaceholderRange`][vllm.multimodal.inputs.PlaceholderRange]
        for each multi-modal item.
        """
        raise NotImplementedError

    def _bind_and_group_updates(
        self,
        prompt_updates: Sequence[PromptUpdate],
        mm_item_counts: Mapping[str, int],
    ) -> MultiModalPromptUpdates:
        return {
            modality: [
                [update.resolve(item_idx) for update in updates]
                for item_idx in range(mm_item_counts.get(modality, 0))
            ]
            for modality, updates in full_groupby_modality(prompt_updates)
        }

    def _get_mm_prompt_updates(
        self,
        mm_items: MultiModalDataItems,
        hf_processor_mm_kwargs: Mapping[str, object],
        out_mm_kwargs: MultiModalKwargsItems,
    ) -> MultiModalPromptUpdates:
        unbound_prompt_updates = self._get_prompt_updates(
            mm_items=mm_items,
            hf_processor_mm_kwargs=hf_processor_mm_kwargs,
            out_mm_kwargs=out_mm_kwargs,
        )

        mm_prompt_updates = self._bind_and_group_updates(
            unbound_prompt_updates,
            mm_items.get_all_counts(),
        )

        return mm_prompt_updates

    def _find_mm_placeholders(
        self,
        new_token_ids: list[int],
        mm_prompt_updates: MultiModalPromptUpdates,
    ) -> Mapping[str, list[PlaceholderFeaturesInfo]]:
        return find_mm_placeholders(new_token_ids, mm_prompt_updates)

    def _get_hf_mm_text(self, mm_counts: Mapping[str, int]) -> str | None:
        """Get the text to pass to the HF processor alongside the multi-modal data.

        By default, no text is passed. If the HF processor requires that
        text and multi-modal items correspond to each other, you should
        override this method to return dummy text generated by
        [`DummyInputsBuilder`][vllm.multimodal.processing.BaseDummyInputsBuilder].
        """
        return None

    def _get_hf_mm_inputs(
        self,
        mm_items: MultiModalDataItems,
        hf_kwargs: Mapping[str, object],
    ) -> HFMultiModalInputs:
        """Extract the multi-modal data and corresponding keyword arguments
        for HF processing.

        If the HF processor expects the multi-modal data under different keys
        than those provided by the multi-modal items, or requires additional
        keyword arguments, you should override this method.
        """
        hf_data = dict[str, object]()
        passthrough_data = dict[str, object]()

        for items in mm_items.values():
            if not items:
                continue

            hf_data.update(items.get_processor_data())
            passthrough_data.update(items.get_passthrough_data())

        if hf_data:
            prompt_text = self._get_hf_mm_text(mm_items.get_all_counts())
            if prompt_text is not None:
                hf_data = dict(text=prompt_text, **hf_data)

                # vLLM needs the untruncated sequence to keep placeholder
                # tokens aligned. Note that the text inputs are just dummy
                # text, not the original prompt. The original prompt is
                # already tokenized by the renderer.
                hf_kwargs = {"truncation": False, **hf_kwargs}

        # HF processors accept (images, text, videos, audio)
        # so we need to remap vLLM's "audios" -> HF "audio"
        if "audios" in hf_data:
            hf_data["audio"] = hf_data.pop("audios")

        return HFMultiModalInputs(hf_data, hf_kwargs, passthrough_data)

    def _postprocess_hf_mm_data(
        self,
        mm_data: Mapping[str, object],
        hf_processor_mm_kwargs: Mapping[str, object],
        processed_data: BatchFeature,
    ) -> BatchFeature:
        """Post-process the combined processor and passthrough data.

        By default, the output is returned as-is. If you need to modify the
        output of the HF processor before it is converted into multi-modal
        keyword arguments, you should override this method.
        """
        return processed_data

    def _call_hf_processor(
        self,
        hf_data: Mapping[str, object],
        hf_kwargs: Mapping[str, object],
    ) -> BatchFeature:
        """Call the HF processor on the normalized multi-modal inputs."""
        return self.info.ctx.call_hf_processor(
            self.info.get_hf_processor(**hf_kwargs),
            hf_data,
            hf_kwargs,
        )

    def _finalize_hf_mm_data(
        self,
        hf_data: Mapping[str, object],
        hf_kwargs: Mapping[str, object],
        passthrough_data: Mapping[str, object],
        processed_data: BatchFeature | None = None,
    ) -> BatchFeature:
        """Merge passthrough fields and apply model-specific postprocessing."""
        if processed_data is None:
            processed_data = BatchFeature()

        processed_data.update(passthrough_data)
        return self._postprocess_hf_mm_data(hf_data, hf_kwargs, processed_data)

    def _apply_hf_processor_main(
        self,
        mm_items: MultiModalDataItems,
        hf_kwargs: Mapping[str, object],
    ) -> BatchFeature:
        """Apply the HF processor on the multi-modal data."""
        hf_data, hf_kwargs, passthrough_data = self._get_hf_mm_inputs(
            mm_items, hf_kwargs
        )

        if hf_data:
            processed_data = self._call_hf_processor(hf_data, hf_kwargs)
        else:
            processed_data = None

        return self._finalize_hf_mm_data(
            hf_data, hf_kwargs, passthrough_data, processed_data
        )

    def _postprocess_prompt(self, prompt: list[int]) -> list[int]:
        """Post-process the prompt token IDs before locating or applying
        multi-modal prompt updates.

        By default, the prompt is returned as-is. If the HF processor (or
        chat template) applies additional transformations to the prompt
        that are not reflected in its multi-modal outputs, you should
        override this method to replicate them.
        """
        return prompt

    def _split_mm_item_for_chunking(
        self,
        modality: str,
        mm_item: MultiModalKwargsItem,
        mm_hash: str,
        max_patches_per_chunk: int,
    ) -> list[tuple[MultiModalKwargsItem, str, int]] | None:
        return None

    def _get_mm_chunk_max_patches(self) -> int | None:
        if (
            type(self)._split_mm_item_for_chunking
            is BaseMultiModalProcessor._split_mm_item_for_chunking
        ):
            return None
        mm_config = self.info.ctx.model_config.multimodal_config
        return (
            mm_config.mm_encoder_max_patches_per_chunk
            if mm_config is not None
            else None
        )

    def _get_chunk_manifest(
        self, cache: BaseMultiModalProcessorCache, mm_hash: str
    ) -> _ChunkManifest | None:
        manifest_key = (id(cache), mm_hash)
        if (manifest := self._chunk_manifests.get(manifest_key)) is None:
            return None
        if all(cache.is_cached_item(chunk_hash) for chunk_hash, _ in manifest[1]):
            self._chunk_manifests.move_to_end(manifest_key)
            return manifest
        del self._chunk_manifests[manifest_key]
        return None

    def _set_chunk_manifest(
        self,
        cache: BaseMultiModalProcessorCache,
        mm_hash: str,
        updates: Sequence[ResolvedPromptUpdate],
        chunks: list[tuple[str, int]],
    ) -> None:
        if not all(cache.is_cached_item(chunk_hash) for chunk_hash, _ in chunks):
            return
        manifest_key = (id(cache), mm_hash)
        self._chunk_manifests[manifest_key] = (tuple(updates), chunks)
        self._chunk_manifests.move_to_end(manifest_key)
        while len(self._chunk_manifests) > 4096:
            self._chunk_manifests.popitem(last=False)

    def _get_cache_missing_items(
        self,
        cache: BaseMultiModalProcessorCache,
        mm_data_items: MultiModalDataItems,
        mm_hashes: MultiModalHashes,
    ) -> tuple[MultiModalIsCached, MultiModalDataItems]:
        check_chunks = self._get_mm_chunk_max_patches() is not None
        mm_is_cached = {
            modality: [
                cache.is_cached_item(item_hash)
                or self._get_chunk_manifest(cache, item_hash) is not None
                for item_hash in hashes
            ]
            if check_chunks
            else cache.is_cached(hashes)
            for modality, hashes in mm_hashes.items()
        }

        mm_missing_idxs = {
            modality: [
                idx
                for idx, item_is_cached in enumerate(items_is_cached)
                if not item_is_cached
            ]
            for modality, items_is_cached in mm_is_cached.items()
        }

        mm_missing_data = {}
        mm_missing_idxs_without_data: dict[str, list[int]] = {}
        for modality, idxs in mm_missing_idxs.items():
            if not idxs:
                continue

            missing_modality_data = []
            for idx in idxs:
                data = mm_data_items[modality][idx]
                if data is None:
                    mm_missing_idxs_without_data.setdefault(modality, []).append(idx)
                else:
                    missing_modality_data.append(data)

            mm_missing_data[modality] = missing_modality_data

        if mm_missing_idxs_without_data:
            missing_items = "; ".join(
                f"{modality} at index {', '.join(map(str, idxs))}"
                for modality, idxs in mm_missing_idxs_without_data.items()
            )
            raise ValueError(
                f"Cache miss for {missing_items} but data is not provided."
            )

        mm_missing_items = self.info.parse_mm_data(mm_missing_data, validate=False)

        # Re-parsing unwrapped videos drops side metadata; restore it on misses.
        for modality, idxs in mm_missing_idxs.items():
            src_items = mm_data_items[modality]
            dst_items = mm_missing_items.get(modality)
            if (
                isinstance(src_items, VideoProcessorItems)
                and isinstance(dst_items, VideoProcessorItems)
                and isinstance(src_items.metadata, list)
            ):
                dst_items.metadata = [src_items.metadata[idx] for idx in idxs]

        return mm_is_cached, mm_missing_items

    def _recompute_cached_prompt_update(
        self,
        cached_update: ResolvedPromptUpdate,
        new_item_idx: int,
    ) -> ResolvedPromptUpdate:
        """Override this if other attributes of `ResolvedPromptUpdate`
        also need to be recomputed after retrieving from the cache.
        """
        return replace(cached_update, item_idx=new_item_idx)

    def _get_mm_hashes(self, inputs: ProcessorInputs) -> MultiModalHashes:
        """Get each item's processor and encoder cache identity."""
        if self.per_video_kwargs and "video" in inputs.mm_data_items:
            count = inputs.mm_data_items.get_count("video")
            kwargs = self._resolve_per_video_kwargs(inputs.hf_processor_mm_kwargs)
            values = self._get_per_video_lists(kwargs, count)
            if values:
                return self._get_per_video_hashes(inputs, values, range(count))
        return self._get_base_mm_hashes(inputs)

    def _get_base_mm_hashes(self, inputs: ProcessorInputs) -> MultiModalHashes:
        return inputs.get_mm_hashes(
            self.info.model_id,
            self.info.ctx.get_mm_config().mm_hasher_algorithm,
        )

    def _get_per_video_hashes(
        self,
        inputs: ProcessorInputs,
        values: Mapping[str, list[Any]],
        indices: Iterable[int],
    ) -> MultiModalHashes:
        # Keep non-video keys and shadowed values in their original form.
        raw_kwargs = inputs.hf_processor_mm_kwargs
        video_kwargs = self._update_per_video_lists(raw_kwargs, dict.fromkeys(values))
        hashes: dict[str, list[str]] = {}
        for modality in inputs.mm_data_items:
            hashes.update(
                self._get_base_mm_hashes(
                    replace(
                        inputs,
                        mm_data_items=inputs.mm_data_items.select({modality}),
                        hf_processor_mm_kwargs=(
                            video_kwargs if modality == "video" else raw_kwargs
                        ),
                    )
                )
            )
        hashes["video"] = self._hash_video_items(
            hashes["video"],
            ({key: items[i] for key, items in values.items()} for i in indices),
        )
        return hashes

    def _get_cache_missing_processor_kwargs(
        self,
        inputs: ProcessorInputs,
        mm_is_cached: MultiModalIsCached,
    ) -> Mapping[str, object]:
        """Select processor options for the items missing from the cache."""
        raw_kwargs = inputs.hf_processor_mm_kwargs
        if not self.per_video_kwargs or "video" not in mm_is_cached:
            return raw_kwargs
        hits = mm_is_cached["video"]
        kwargs = self._resolve_per_video_kwargs(raw_kwargs)
        values = self._get_per_video_lists(kwargs, len(hits))
        if not values:
            return raw_kwargs
        selected = self._select_per_video_kwargs(
            values, (i for i, hit in enumerate(hits) if not hit)
        )
        return self._update_per_video_lists(kwargs, selected)

    def _resolve_per_video_kwargs(
        self, kwargs: Mapping[str, object]
    ) -> Mapping[str, object]:
        """Resolve the model's processor kwargs before selecting video lists."""
        return self.info.ctx.get_merged_mm_kwargs(kwargs)

    @staticmethod
    def _video_kwarg_scope(
        kwargs: Mapping[str, Any], key: str, scope: VideoKwargScope
    ) -> Mapping[str, Any]:
        scoped = kwargs.get("videos_kwargs")
        if scope == "video_or_flat" and isinstance(scoped, Mapping) and key in scoped:
            return scoped
        return kwargs

    def _get_per_video_lists(
        self, kwargs: Mapping[str, object], num_videos: int = 0
    ) -> dict[str, list[Any]]:
        values = {
            key: value
            for key, scope in self.per_video_kwargs.items()
            if isinstance(
                value := self._video_kwarg_scope(kwargs, key, scope).get(key), list
            )
        }
        for key, items in values.items():
            if len(items) < num_videos:
                raise ValueError(
                    f"{key} must have at least {num_videos} entries "
                    f"(one per video); got {len(items)}."
                )
        return values

    def _update_per_video_lists(
        self, kwargs: Mapping[str, object], values: Mapping[str, list[Any] | None]
    ) -> dict[str, Any]:
        updated = dict(kwargs)
        video_scope = updated.get("videos_kwargs")
        scoped = {}
        if isinstance(video_scope, Mapping):
            scoped = dict(video_scope)
            updated["videos_kwargs"] = scoped
        for key, items in values.items():
            target = (
                scoped
                if self.per_video_kwargs[key] == "video_or_flat" and key in scoped
                else updated
            )
            if items is not None:
                target[key] = items
            elif isinstance(target.get(key), list):
                target.pop(key)
        return updated

    @staticmethod
    def _select_per_video_kwargs(
        values: Mapping[str, Sequence[Any]], indices: Iterable[int]
    ) -> dict[str, list[Any]]:
        indices = tuple(indices)
        return {key: [items[i] for i in indices] for key, items in values.items()}

    def _select_epd_video_kwargs(
        self,
        inputs: ProcessorInputs,
        values: Mapping[str, Sequence[Any]],
        video_index: int,
    ) -> dict[str, list[Any]]:
        videos = inputs.mm_data_items.get("video")
        uuids = (inputs.mm_uuid_items or {}).get("video")
        if (
            not isinstance(videos, VideoProcessorItems)
            or len(videos) != 1
            or (videos[0] is None and not (uuids and uuids[0] is not None))
        ):
            raise VLLMValidationError(
                "EPD video kwargs partitioning requires a single raw video.",
                parameter="mm_processor_kwargs",
            )
        if videos[0] is None and inputs.cache is None:
            raise ValueError(
                "Cache miss for video at index 0 but data is not provided."
            )
        return self._select_per_video_kwargs(values, (video_index,))

    def _hash_video_items(
        self, base_hashes: Iterable[str], factors: Iterable[Mapping[str, object]]
    ) -> list[str]:
        algorithm = self.info.ctx.get_mm_config().mm_hasher_algorithm
        return [
            MultiModalHasher.hash_kwargs(algorithm, mm_hash=base_hash, **item_factors)
            for base_hash, item_factors in zip(base_hashes, factors, strict=True)
        ]

    def _reject_unsupported_epd_video_kwargs(
        self, kwargs: Mapping[str, object]
    ) -> None:
        for key, scope in KNOWN_PER_VIDEO_KWARGS.items():
            if key in self.per_video_kwargs:
                continue
            value = self._video_kwarg_scope(kwargs, key, scope).get(key)
            if isinstance(value, (list, tuple)):
                raise VLLMValidationError(
                    f"This processor does not support EPD video kwargs "
                    f"partitioning for {key}.",
                    parameter="mm_processor_kwargs",
                )

    def _partition_video_kwargs(
        self, inputs: ProcessorInputs, video_index: int, num_videos: int
    ) -> ProcessorInputs:
        if not self.per_video_kwargs:
            return inputs
        kwargs = self._resolve_per_video_kwargs(inputs.hf_processor_mm_kwargs)
        values = self._get_per_video_lists(kwargs, num_videos)
        if not values:
            return inputs
        selected = self._select_epd_video_kwargs(inputs, values, video_index)
        return self._apply_per_video_partition(
            inputs, self._update_per_video_lists(kwargs, selected), values, video_index
        )

    def _apply_per_video_partition(
        self,
        inputs: ProcessorInputs,
        kwargs: Mapping[str, object],
        values: Mapping[str, list[Any]],
        video_index: int,
    ) -> ProcessorInputs:
        hashes = self._get_per_video_hashes(inputs, values, (video_index,))
        return replace(
            inputs,
            hf_processor_mm_kwargs=kwargs,
            mm_hashes_override=hashes,
        )

    def _merge_mm_kwargs(
        self,
        cache: BaseMultiModalProcessorCache,
        mm_hashes: MultiModalHashes,
        mm_is_cached: MultiModalIsCached,
        mm_missing_kwargs: MultiModalKwargsItems,
        mm_missing_prompt_updates: MultiModalPromptUpdates,
    ) -> tuple[MultiModalKwargsOptionalItems, MultiModalPromptUpdates]:
        # A request can exceed the cache capacity. Retain local payloads before
        # inserting misses can evict hits that occur later in this request.
        cached_items = {
            item_hash: cache.get_cached_item(item_hash)
            for hashes in mm_hashes.values()
            for item_hash in hashes
        }

        # Need to touch all mm hashes before update to avoid hash in updated
        # list evict during update
        for hashes in mm_hashes.values():
            for item_hash in hashes:
                cache.touch_sender_cache_item(item_hash)

        merged_kwargs: dict[str, list[MultiModalKwargsItem | None]] = {
            modality: [None] * len(hashes)
            for modality, hashes in mm_hashes.items()
            if hashes
        }
        merged_prompt_updates: dict[str, list[Sequence[ResolvedPromptUpdate]]] = {
            modality: [()] * len(hashes)
            for modality, hashes in mm_hashes.items()
            if hashes
        }

        def merge_item(
            modality: str,
            item_idx: int,
            item_hash: str,
            item: "MultiModalProcessorCacheInItem",
        ) -> None:
            kwargs, updates = cache.get_and_update_item(item, item_hash)
            merged_kwargs[modality][item_idx] = kwargs
            merged_prompt_updates[modality][item_idx] = [
                self._recompute_cached_prompt_update(update, item_idx)
                for update in updates
            ]

        # Serve the hits before inserting the misses. A request can be larger
        # than the cache, and an insert may evict any entry -- including one
        # this request was promised as a hit but has not read yet. Reading hits
        # first removes that window without changing the order in which the
        # request's misses are cached.
        for modality, hashes in mm_hashes.items():
            for item_idx, item_hash in enumerate(hashes):
                if mm_is_cached[modality][item_idx]:
                    merge_item(
                        modality,
                        item_idx,
                        item_hash,
                        cached_items.get(item_hash),
                    )

        for modality, hashes in mm_hashes.items():
            missing_items = zip(
                mm_missing_kwargs.get(modality, []),
                mm_missing_prompt_updates.get(modality, []),
            )
            for item_idx, item_hash in enumerate(hashes):
                if not mm_is_cached[modality][item_idx]:
                    merge_item(modality, item_idx, item_hash, next(missing_items))

        mm_kwargs = MultiModalKwargsItems(merged_kwargs)
        mm_prompt_updates = dict(merged_prompt_updates)

        return mm_kwargs, mm_prompt_updates

    def _assemble_deferred_mm_kwargs(
        self,
        cache: BaseMultiModalProcessorCache,
        mm_hashes: MultiModalHashes,
        mm_is_cached: MultiModalIsCached,
        mm_missing_kwargs: MultiModalKwargsItems,
        mm_missing_prompt_updates: MultiModalPromptUpdates,
    ) -> tuple[MultiModalKwargsOptionalItems, MultiModalPromptUpdates]:
        assembled_kwargs: dict[str, list[MultiModalKwargsItem | None]] = {
            modality: [None] * len(hashes)
            for modality, hashes in mm_hashes.items()
            if hashes
        }
        assembled_prompt_updates: dict[str, list[Sequence[ResolvedPromptUpdate]]] = {
            modality: [()] * len(hashes)
            for modality, hashes in mm_hashes.items()
            if hashes
        }
        for modality, hashes in mm_hashes.items():
            missing_items = zip(
                mm_missing_kwargs.get(modality, []),
                mm_missing_prompt_updates.get(modality, []),
            )
            for item_idx, item_hash in enumerate(hashes):
                if mm_is_cached[modality][item_idx]:
                    manifest = self._get_chunk_manifest(cache, item_hash)
                    updates = (
                        manifest[0]
                        if manifest is not None
                        else cache.get_cached_prompt_updates(item_hash)
                    )
                else:
                    raw_item, updates = next(missing_items)
                    assembled_kwargs[modality][item_idx] = raw_item
                assembled_prompt_updates[modality][item_idx] = [
                    self._recompute_cached_prompt_update(update, item_idx)
                    for update in updates
                ]

        return MultiModalKwargsItems(assembled_kwargs), assembled_prompt_updates

    def _apply_hf_processor(
        self,
        inputs: ProcessorInputs,
        timing_ctx: TimingContext,
    ) -> MultiModalProcessingResult:
        with timing_ctx.record("apply_hf_processor"):
            mm_processed_data = self._apply_hf_processor_main(
                mm_items=inputs.mm_data_items,
                hf_kwargs=inputs.hf_processor_mm_kwargs,
            )

        mm_kwargs = MultiModalKwargsItems.from_hf_inputs(
            mm_processed_data,
            self._get_mm_fields_config(
                mm_processed_data, inputs.hf_processor_mm_kwargs
            ),
        )

        # Use overrides if provided; fallback to data-dependent hashing.
        with timing_ctx.record("get_mm_hashes"):
            mm_hashes = inputs.mm_hashes_override or self._get_mm_hashes(inputs)

        mm_prompt_updates = self._get_mm_prompt_updates(
            inputs.mm_data_items,
            inputs.hf_processor_mm_kwargs,
            mm_kwargs,
        )

        return MultiModalProcessingResult(
            prompt_ids=self._postprocess_prompt(inputs.prompt),
            kwargs=mm_kwargs,
            hashes=mm_hashes,
            prompt_updates=mm_prompt_updates,
        )

    def _cached_apply_hf_processor(
        self,
        inputs: ProcessorInputs,
        timing_ctx: TimingContext,
    ) -> MultiModalProcessingResult:
        """Apply the HF processor on the full prompt text,
        caching the results and reusing cached results.
        """
        cache = inputs.cache
        has_passthrough_data = any(
            len(items.get_passthrough_data()) > 0
            for items in inputs.mm_data_items.values()
        )

        if cache is None or has_passthrough_data:
            return self._apply_hf_processor(inputs, timing_ctx)

        with timing_ctx.record("get_mm_hashes"):
            mm_hashes = inputs.mm_hashes_override or self._get_mm_hashes(inputs)

        with timing_ctx.record("get_cache_missing_items"):
            mm_is_cached, mm_missing_data_items = self._get_cache_missing_items(
                cache=cache,
                mm_data_items=inputs.mm_data_items,
                mm_hashes=mm_hashes,
            )

        missing_processor_kwargs = self._get_cache_missing_processor_kwargs(
            inputs, mm_is_cached
        )

        # NOTE: The prompt does not correspond to `mm_missing_data_items`,
        # so we can't apply prompt updates until the new multimodal
        # items are combined with the cached multimodal items
        with timing_ctx.record("apply_hf_processor"):
            mm_missing_processed_data = self._apply_hf_processor_main(
                mm_items=mm_missing_data_items,
                hf_kwargs=missing_processor_kwargs,
            )

        mm_missing_kwargs = MultiModalKwargsItems.from_hf_inputs(
            mm_missing_processed_data,
            self._get_mm_fields_config(
                mm_missing_processed_data, missing_processor_kwargs
            ),
        )

        mm_missing_prompt_updates = self._get_mm_prompt_updates(
            mm_missing_data_items,
            missing_processor_kwargs,
            mm_missing_kwargs,
        )

        if self._get_mm_chunk_max_patches() is not None:
            mm_kwargs, mm_prompt_updates = self._assemble_deferred_mm_kwargs(
                cache,
                mm_hashes=mm_hashes,
                mm_is_cached=mm_is_cached,
                mm_missing_kwargs=mm_missing_kwargs,
                mm_missing_prompt_updates=mm_missing_prompt_updates,
            )
            return MultiModalProcessingResult(
                prompt_ids=self._postprocess_prompt(inputs.prompt),
                kwargs=mm_kwargs,
                hashes=mm_hashes,
                prompt_updates=mm_prompt_updates,
                is_cached=mm_is_cached,
            )

        with timing_ctx.record("merge_mm_kwargs"):
            try:
                mm_kwargs, mm_prompt_updates = self._merge_mm_kwargs(
                    cache,
                    mm_hashes=mm_hashes,
                    mm_is_cached=mm_is_cached,
                    mm_missing_kwargs=mm_missing_kwargs,
                    mm_missing_prompt_updates=mm_missing_prompt_updates,
                )
            finally:
                cache.release_sender_touches()

        return MultiModalProcessingResult(
            prompt_ids=self._postprocess_prompt(inputs.prompt),
            kwargs=mm_kwargs,
            hashes=mm_hashes,
            prompt_updates=mm_prompt_updates,
        )

    def _apply_token_matches(
        self,
        prompt: list[int],
        mm_prompt_updates: MultiModalPromptUpdates,
    ) -> tuple[list[int], MultiModalPromptUpdatesApplyResult]:
        return apply_token_matches(prompt, mm_prompt_updates)

    def _apply_token_matches_with_placeholders(
        self,
        token_ids: list[int],
        mm_prompt_updates: MultiModalPromptUpdates,
    ) -> tuple[
        list[int],
        MultiModalPromptUpdatesApplyResult,
        Mapping[str, list[PlaceholderFeaturesInfo]],
    ]:
        return _apply_token_matches_with_placeholders(
            token_ids,
            mm_prompt_updates,
        )

    def _iter_text_matches(
        self,
        update: ResolvedPromptUpdate,
        prompt_text: str,
        tokenizer: TokenizerLike,
        decode: Callable[[list[int]], str],
        *,
        start_idx: int = 0,
    ) -> Generator[PromptTargetMatch, None, None]:
        """Yield each instance of `update.target` found in `prompt_text`."""
        target = update.target

        if isinstance(target, PromptIndex):
            match_idx = target.get_text_match_index(tokenizer, prompt_text, start_idx)
            if match_idx is not None:
                yield PromptTargetMatch(match_idx, match_idx)

            return

        target_text = decode(target)
        if not target_text:
            return

        idx = prompt_text.find(target_text, start_idx)
        while idx != -1:
            end_idx = idx + len(target_text)
            yield PromptTargetMatch(idx, end_idx)
            idx = prompt_text.find(target_text, end_idx)

    def _apply_prompt_updates_via_text(
        self,
        token_ids: list[int],
        mm_prompt_updates: MultiModalPromptUpdates,
    ) -> tuple[list[int], MultiModalPromptUpdatesApplyResult]:
        """Apply multi-modal prompt updates in text space.

        A non-special-token target may be tokenized differently inside the
        prompt because the tokens may go across the boundaries of the target
        (e.g. when searching for "foo" in "food", if "food" itself makes up
        a token, then the token ID of "foo" will not appear at all). Since
        it is inefficient to search for all possible tokenizations of the
        target in the prompt, we instead match the targets in the decoded
        token IDs.

        Prompt tokens outside of the matches and the update contents are
        kept as token IDs. Only text that a match cuts out of a run of
        regular tokens is encoded again.

        A text occurrence of a target only matches if it has the same added
        tokens as the target and does not cut through one. Raises
        `PromptUpdateMismatchError` if the re-encoded text would contain an
        added token (e.g. the text spelling of a special token).
        """
        tokenizer = self.info.get_tokenizer()
        added_tokens = {v: k for k, v in tokenizer.get_added_vocab().items()}
        mismatch_error = PromptUpdateMismatchError(
            "Matching multimodal placeholders in the decoded prompt would "
            "change its special tokens. Make sure the prompt keeps one "
            "placeholder token per multimodal item (e.g. that "
            "truncate_prompt_tokens does not remove them)."
        )

        @cache
        def decode_one(token_id: int) -> str:
            return tokenizer.decode([token_id])

        def decode_segments(
            ids: list[int],
        ) -> tuple[str, list[tuple[int, int, list[int]]]]:
            decoded = _decode_with_added_spans(tokenizer, ids, added_tokens, decode_one)
            if decoded is None:
                raise mismatch_error
            return decoded

        prompt_text, segments = decode_segments(token_ids)
        seg_starts = [start for start, _, _ in segments]

        def first_segment(start_idx: int) -> int:
            return max(bisect_left(seg_starts, start_idx) - 1, 0)

        run_prefix_lens = dict[int, tuple[dict[int, int], list[int]]]()

        def encode(text: str, prev_ids: list[int]) -> list[int]:
            """Encode `text` to decode as is after the token `prev_ids`, if any.

            Sentencepiece adds a leading space at the start of a text, so the
            text is encoded after a context that is then removed: the previous
            token, or a newline in case the text merges with it."""
            prev_text = "".join(map(decode_one, prev_ids))
            prev_context = "".join(
                added_tokens.get(t) or decode_one(t) for t in prev_ids
            )
            for context in (prev_context, "\n", "") if prev_ids else ("",):
                ids = tokenizer.encode(context + text, add_special_tokens=False)
                k = 0
                while k < len(ids) and len(tokenizer.decode(ids[:k])) < len(context):
                    k += 1
                ids = ids[k:]
                if tokenizer.decode([*prev_ids, *ids]) == prev_text + text:
                    break
            if any(t in added_tokens for t in ids):
                raise mismatch_error
            return ids

        @cache
        def context_at(seg_idx: int, n: int) -> tuple[list[int], str] | None:
            """Return the shortest tail of the first `n` tokens of a regular run
            that decodes on its own (e.g. all byte tokens of a character), or the
            added token before the run if `n` is 0."""
            if not n:
                context = segments[seg_idx - 1][2] if seg_idx else []
                return context, decode_one(context[0]) if context else ""
            seg_ids = segments[seg_idx][2]
            for k in range(1, min(n, 4) + 1):
                if "\ufffd" not in (text := tokenizer.decode(seg_ids[n - k : n])):
                    return seg_ids[n - k : n], text
            return None

        def run_prefix_len(seg_idx: int, num_tokens: int) -> int | None:
            """Return the text length of the first `num_tokens` tokens of a
            regular run, or `None` if they end inside a character.

            Decodes from the closest known token boundary before it."""
            seg_start, seg_end, seg_ids = segments[seg_idx]
            known, anchors = run_prefix_lens.setdefault(
                seg_idx, ({0: 0, len(seg_ids): seg_end - seg_start}, [0])
            )
            if num_tokens in known:
                return known[num_tokens]
            i = bisect_left(anchors, num_tokens)
            while (context := context_at(seg_idx, anchor := anchors[i - 1])) is None:
                i -= 1
            context, context_text = context
            text = tokenizer.decode(context + seg_ids[anchor:num_tokens])
            piece = text[len(context_text) :]
            if not text.startswith(context_text) or not prompt_text.startswith(
                piece, seg_start + known[anchor]
            ):
                return None
            known[num_tokens] = known[anchor] + len(piece)
            insort(anchors, num_tokens)
            return known[num_tokens]

        def split_run(
            seg_idx: int, start_idx: int, end_idx: int
        ) -> Generator[tuple[int, int, list[int]], None, None]:
            """Split the part `[start_idx, end_idx)` of a regular run into the
            whole tokens it contains and the text of the tokens it cuts."""
            seg_start, _, seg_ids = segments[seg_idx]

            def boundary(n: int, step: int) -> tuple[int, int]:
                """Return the closest token index from `n` in the direction of
                `step` that does not split a character, and its text index."""
                # A character spans at most 4 (byte) tokens
                for k in range(n, n + 4 * step, step):
                    if (length := run_prefix_len(seg_idx, k)) is not None:
                        return k, seg_start + length
                raise LookupError

            bounds = range(len(seg_ids) + 1)
            try:
                first, first_start = boundary(
                    bisect_left(bounds, start_idx, key=lambda n: boundary(n, 1)[1]), 1
                )
                num_before = bisect_right(
                    bounds, end_idx, lo=first, key=lambda n: boundary(n, -1)[1]
                )
                last, last_end = boundary(max(num_before - 1, first), -1)
            except LookupError:
                first = last = 0

            if first >= last:
                yield start_idx, end_idx, []
                return
            if start_idx < first_start:
                yield start_idx, first_start, []
            yield first_start, last_end, seg_ids[first:last]
            if last_end < end_idx:
                yield last_end, end_idx, []

        def iter_segments(
            start_idx: int, end_idx: int | None
        ) -> Generator[tuple[int, int, list[int]], None, None]:
            """Yield the segments starting in `[start_idx, end_idx)`, and split
            a regular run that overlaps it partially."""
            if end_idx is not None and start_idx > end_idx:
                raise mismatch_error
            for k in range(first_segment(start_idx), len(segments)):
                seg_start, seg_end, seg_ids = segments[k]
                if end_idx is not None and seg_start >= end_idx:
                    break
                if start_idx <= seg_start and (end_idx is None or seg_end <= end_idx):
                    yield seg_start, seg_end, seg_ids
                    continue
                cut_start = max(start_idx, seg_start)
                cut_end = seg_end if end_idx is None else min(end_idx, seg_end)
                if cut_start < cut_end:
                    if seg_ids[0] in added_tokens:
                        raise mismatch_error
                    yield from split_run(k, cut_start, cut_end)

        def get_added_ids(start_idx: int, end_idx: int) -> list[int] | None:
            """Return the added tokens in `[start_idx, end_idx)`, or `None` if
            the span cuts through one."""
            added_ids = list[int]()
            for k in range(first_segment(start_idx), len(segments)):
                seg_start, seg_end, seg_ids = segments[k]
                if seg_start >= end_idx:
                    break
                if seg_ids[0] not in added_tokens:
                    continue
                if seg_start < start_idx < seg_end or seg_end > end_idx:
                    return None
                if seg_start >= start_idx:
                    added_ids.append(seg_ids[0])
            return added_ids

        def iter_valid_matches(
            update: ResolvedPromptUpdate, start_idx: int
        ) -> Generator[PromptTargetMatch, None, None]:
            target_added_ids = (
                []
                if isinstance(update.target, PromptIndex)
                else [t for t in update.target if t in added_tokens]
            )
            for match in self._iter_text_matches(
                update,
                prompt_text,
                tokenizer,
                lambda ids: decode_segments(ids)[0],
                start_idx=start_idx,
            ):
                if get_added_ids(match.start_idx, match.end_idx) == target_added_ids:
                    yield match

        matched_updates, result = _plan_prompt_updates_with(
            mm_prompt_updates, iter_valid_matches
        )

        new_token_ids = list[int]()

        def keep(start_idx: int, end_idx: int | None) -> None:
            for seg_start, seg_end, seg_ids in iter_segments(start_idx, end_idx):
                text = prompt_text[seg_start:seg_end]
                new_token_ids.extend(seg_ids or encode(text, new_token_ids[-1:]))

        prev_end_idx = 0
        for matched_update in matched_updates:
            update = matched_update.update
            match = matched_update.match

            if update.mode == UpdateMode.INSERT:
                end_idx_to_insert = match.end_idx
            elif update.mode == UpdateMode.REPLACE:
                end_idx_to_insert = match.start_idx
            else:
                assert_never(update.mode)

            keep(prev_end_idx, end_idx_to_insert)
            new_token_ids.extend(update.content.full)
            prev_end_idx = match.end_idx

        keep(prev_end_idx, None)

        return new_token_ids, result

    def _matched_updates_from_result(
        self,
        mm_prompt_updates: MultiModalPromptUpdates,
        match_result: MultiModalPromptUpdatesApplyResult,
    ) -> dict[str, list[Sequence[ResolvedPromptUpdate]]]:
        matched_updates = defaultdict[str, list[Sequence[ResolvedPromptUpdate]]](list)
        for modality, update_idxs in match_result.items():
            for item_idx, update_idx in enumerate(update_idxs):
                if update_idx is None:
                    raise PromptUpdateMismatchError(
                        "Failed to apply prompt replacement for "
                        f"mm_items[{modality!r}][{item_idx}]"
                    )

                matched_updates[modality].append(
                    [mm_prompt_updates[modality][item_idx][update_idx]]
                )

        return dict(matched_updates)

    def _apply_prompt_updates(
        self,
        token_ids: list[int],
        mm_prompt_updates: MultiModalPromptUpdates,
    ) -> tuple[list[int], Mapping[str, list[PlaceholderFeaturesInfo]]]:
        """Apply multi-modal prompt updates to token IDs."""
        new_token_ids, match_result, placeholders = (
            self._apply_token_matches_with_placeholders(
                token_ids,
                mm_prompt_updates,
            )
        )

        if all(
            all(update_idx is not None for update_idx in update_idxs)
            for update_idxs in match_result.values()
        ):
            placeholders = {
                modality: modality_placeholders
                for modality, modality_placeholders in placeholders.items()
                if modality_placeholders
            }
            return new_token_ids, placeholders

        # A non-special-token target may be tokenized differently inside
        # the prompt, so fall back to performing the updates on the
        # decoded text, then encoding the result back.
        new_token_ids, match_result = self._apply_prompt_updates_via_text(
            token_ids,
            mm_prompt_updates,
        )

        placeholders = self._find_mm_placeholders(
            new_token_ids,
            self._matched_updates_from_result(mm_prompt_updates, match_result),
        )

        return new_token_ids, placeholders

    def _validate_mm_kwargs(
        self,
        mm_kwargs: MultiModalKwargsOptionalItems,
        mm_item_counts: Mapping[str, int],
    ) -> None:
        for modality, item_count in mm_item_counts.items():
            items = mm_kwargs.get(modality, [])

            if len(items) != item_count:
                raise RuntimeError(
                    f"Expected there to be {item_count} {modality} items in "
                    f"keyword arguments corresponding to {item_count} "
                    f"{modality} data items, but only found {len(items)}! "
                    "There is likely a problem with your "
                    "implementation of merged multi-modal processor for this "
                    "model (usually arising from an inconsistency between "
                    "`_apply_hf_processor_main` and `_get_mm_fields_config`)."
                )

    def _validate_mm_updates(
        self,
        mm_updates: MultiModalPromptUpdates,
        mm_item_counts: Mapping[str, int],
    ) -> None:
        for modality, item_count in mm_item_counts.items():
            placeholders = mm_updates.get(modality, [])

            if len(placeholders) != item_count:
                raise RuntimeError(
                    f"Expected there to be {item_count} prompt updates "
                    f"corresponding to {item_count} {modality} items, but "
                    f"instead found {len(placeholders)} prompt updates! "
                    "This is likely because you forgot to include input "
                    "placeholder tokens (e.g., `<image>`, `<|image_pad|>`) "
                    "in the prompt. If the model has a chat template, make "
                    "sure you have applied it before calling `LLM.generate`."
                )

    def _validate_mm_placeholders(
        self,
        mm_placeholders: Mapping[str, list[PlaceholderFeaturesInfo]],
        mm_item_counts: Mapping[str, int],
    ) -> None:
        for modality, item_count in mm_item_counts.items():
            placeholders = mm_placeholders.get(modality, [])

            if len(placeholders) != item_count:
                raise RuntimeError(
                    f"Expected there to be {item_count} prompt placeholders "
                    f"corresponding to {item_count} {modality} items, but "
                    f"instead found {len(placeholders)} prompt placeholders! "
                    "Make sure the implementation of `_apply_hf_processor_main` "
                    "and `_get_mm_fields_config` are consistent with each other."
                )

    def _maybe_apply_prompt_updates(
        self,
        mm_items: MultiModalDataItems,
        mm_res: MultiModalProcessingResult,
    ) -> tuple[list[int], Mapping[str, list[PlaceholderFeaturesInfo]]]:
        mm_item_counts = mm_items.get_all_counts()
        self._validate_mm_kwargs(mm_res.kwargs, mm_item_counts)
        self._validate_mm_updates(mm_res.prompt_updates, mm_item_counts)

        prompt_ids, mm_placeholders = self._apply_prompt_updates(
            mm_res.prompt_ids,
            mm_res.prompt_updates,
        )

        self._validate_mm_placeholders(mm_placeholders, mm_item_counts)

        return prompt_ids, mm_placeholders

    def apply(
        self,
        inputs: ProcessorInputs,
        timing_ctx: TimingContext,
    ) -> MultiModalInput:
        """Process multi-modal inputs to be used in vLLM.

        The main steps are:

        1. Perform MM-specific post-processing to the token inputs.
        2. Apply HF Processor on multi-modal data together with optional
           dummy text, outputting processed multi-modal data tensors.
        3. Find and update sequences in the token IDs with placeholder tokens.
           The number of placeholder tokens equals the feature size of the
           multi-modal data outputted by the multi-modal encoder.
        4. Extract information about the placeholder tokens from the
           processed token IDs.
        """
        if EPD_VIDEO_PARTITION_KEY in inputs.hf_processor_mm_kwargs:
            kwargs = dict(inputs.hf_processor_mm_kwargs)
            partition = kwargs.pop(EPD_VIDEO_PARTITION_KEY)
            if (
                not isinstance(partition, list)
                or len(partition) != 2
                or any(type(value) is not int for value in partition)
                or not 0 <= partition[0] < partition[1]
            ):
                raise VLLMValidationError(
                    "Invalid EPD video position.",
                    parameter="mm_processor_kwargs",
                )
            self._reject_unsupported_epd_video_kwargs(kwargs)
            inputs = self._partition_video_kwargs(
                replace(inputs, hf_processor_mm_kwargs=kwargs), *partition
            )
        mm_res = self._cached_apply_hf_processor(inputs, timing_ctx)

        with timing_ctx.record("apply_prompt_updates"):
            prompt_ids, mm_placeholders = self._maybe_apply_prompt_updates(
                mm_items=inputs.mm_data_items,
                mm_res=mm_res,
            )

        mm_placeholder_ranges = {
            modality: [item.to_range() for item in placeholders]
            for modality, placeholders in mm_placeholders.items()
        }

        mm_kwargs, mm_hashes = mm_res.kwargs, mm_res.hashes
        if (max_patches := self._get_mm_chunk_max_patches()) is not None:
            mm_kwargs, mm_hashes, mm_placeholder_ranges = (
                self._expand_chunked_mm_inputs(
                    mm_res=mm_res,
                    mm_placeholder_ranges=mm_placeholder_ranges,
                    max_patches=max_patches,
                    cache=inputs.cache if mm_res.is_cached is not None else None,
                )
            )

        return mm_input(
            prompt_token_ids=prompt_ids,
            mm_kwargs=mm_kwargs,
            mm_hashes=mm_hashes,
            mm_placeholders=mm_placeholder_ranges,
        )

    def _expand_chunked_mm_inputs(
        self,
        mm_res: MultiModalProcessingResult,
        mm_placeholder_ranges: Mapping[str, list[PlaceholderRange]],
        max_patches: int,
        cache: BaseMultiModalProcessorCache | None,
    ) -> tuple[
        MultiModalKwargsOptionalItems,
        MultiModalHashes,
        dict[str, list[PlaceholderRange]],
    ]:
        expanded_kwargs: dict[str, list[MultiModalKwargsItem | None]] = {}
        expanded_hashes: dict[str, list[str]] = {}
        expanded_placeholders = {
            modality: list(ranges) for modality, ranges in mm_placeholder_ranges.items()
        }
        expanded_is_hit: dict[str, list[bool]] = {}
        expanded_updates: dict[str, list[Sequence[ResolvedPromptUpdate]]] = {}
        pending_manifests: list[
            tuple[str, Sequence[ResolvedPromptUpdate], list[tuple[str, int]]]
        ] = []
        any_chunked = False

        for modality, hashes in mm_res.hashes.items():
            if not hashes:
                continue
            items = mm_res.kwargs.get(modality, [])
            placeholders = mm_placeholder_ranges.get(modality, [])
            is_cached_list = (
                mm_res.is_cached[modality] if mm_res.is_cached is not None else None
            )
            prompt_updates_list = mm_res.prompt_updates.get(modality, [])
            modality_kwargs: list[MultiModalKwargsItem | None] = []
            modality_hashes: list[str] = []
            modality_placeholders: list[PlaceholderRange] = []
            modality_is_hit: list[bool] = []
            modality_updates: list[Sequence[ResolvedPromptUpdate]] = []

            for item_idx, (item, item_hash, placeholder) in enumerate(
                zip(items, hashes, placeholders)
            ):
                is_hit = (
                    is_cached_list[item_idx] if is_cached_list is not None else False
                )
                raw_updates = (
                    prompt_updates_list[item_idx]
                    if item_idx < len(prompt_updates_list)
                    else ()
                )
                if (
                    is_hit
                    and cache is not None
                    and (manifest := self._get_chunk_manifest(cache, item_hash))
                    is not None
                ):
                    any_chunked = True
                    chunk_specs = manifest[1]
                    chunk_placeholders = split_placeholder_by_embeds(
                        placeholder, [num_embeds for _, num_embeds in chunk_specs]
                    )
                    for (chunk_hash, _), chunk_placeholder in zip(
                        chunk_specs, chunk_placeholders
                    ):
                        modality_kwargs.append(None)
                        modality_hashes.append(chunk_hash)
                        modality_placeholders.append(chunk_placeholder)
                        modality_is_hit.append(True)
                        modality_updates.append(())
                elif (
                    not is_hit
                    and item is not None
                    and (
                        split := self._split_mm_item_for_chunking(
                            modality, item, item_hash, max_patches
                        )
                    )
                    and len(split) > 1
                ):
                    any_chunked = True
                    chunk_specs = [
                        (chunk_hash, num_embeds) for _, chunk_hash, num_embeds in split
                    ]
                    chunk_placeholders = split_placeholder_by_embeds(
                        placeholder, [num_embeds for _, num_embeds in chunk_specs]
                    )
                    if cache is not None:
                        pending_manifests.append((item_hash, raw_updates, chunk_specs))
                    for (chunk_item, chunk_hash, _), chunk_placeholder in zip(
                        split, chunk_placeholders
                    ):
                        modality_kwargs.append(chunk_item)
                        modality_hashes.append(chunk_hash)
                        modality_placeholders.append(chunk_placeholder)
                        modality_is_hit.append(
                            cache is not None and cache.is_cached_item(chunk_hash)
                        )
                        modality_updates.append(())
                else:
                    modality_kwargs.append(item)
                    modality_hashes.append(item_hash)
                    modality_placeholders.append(placeholder)
                    modality_is_hit.append(is_hit)
                    modality_updates.append(raw_updates)

            expanded_kwargs[modality] = modality_kwargs
            expanded_hashes[modality] = modality_hashes
            expanded_placeholders[modality] = modality_placeholders
            expanded_is_hit[modality] = modality_is_hit
            expanded_updates[modality] = modality_updates

        if cache is None:
            if not any_chunked:
                return mm_res.kwargs, mm_res.hashes, dict(mm_placeholder_ranges)
            return (
                MultiModalKwargsItems(expanded_kwargs),
                expanded_hashes,
                expanded_placeholders,
            )

        ordered_positions = [
            (modality, item_idx)
            for modality, item_idx in argsort_mm_positions(expanded_placeholders)
            if modality in expanded_hashes
        ]
        try:
            cached_items = {
                expanded_hashes[modality][item_idx]: cache.get_cached_item(
                    expanded_hashes[modality][item_idx]
                )
                for modality, item_idx in ordered_positions
            }
            for modality, item_idx in ordered_positions:
                cache.touch_sender_cache_item(expanded_hashes[modality][item_idx])

            for modality, item_idx in ordered_positions:
                if expanded_is_hit[modality][item_idx]:
                    item_hash = expanded_hashes[modality][item_idx]
                    expanded_kwargs[modality][item_idx] = cache.get_and_update_item(
                        cached_items.get(item_hash), item_hash
                    )[0]

            for modality, item_idx in ordered_positions:
                if not expanded_is_hit[modality][item_idx]:
                    item_hash = expanded_hashes[modality][item_idx]
                    raw_item = expanded_kwargs[modality][item_idx]
                    if raw_item is not None:
                        cache_in = (raw_item, expanded_updates[modality][item_idx])
                        expanded_kwargs[modality][item_idx] = cache.get_and_update_item(
                            cache_in, item_hash
                        )[0]

            for item_hash, raw_updates, chunk_specs in pending_manifests:
                self._set_chunk_manifest(cache, item_hash, raw_updates, chunk_specs)
        finally:
            cache.release_sender_touches()

        return (
            MultiModalKwargsItems(expanded_kwargs),
            expanded_hashes,
            expanded_placeholders,
        )


class EncDecMultiModalProcessor(BaseMultiModalProcessor[_I]):
    skip_decoder_start_token: bool = False
    """Set this if the decoder prompt always carries its complete prefix,
    so the decoder start token must not be prepended to it."""

    def should_skip_decoder_start_token(
        self,
        decoder_prompt_token_ids: list[int],
    ) -> bool:
        """Whether to leave the decoder start token out of this decoder prompt.

        Override this instead of setting `skip_decoder_start_token` if only
        some decoder prompts carry their complete prefix.
        """
        return self.skip_decoder_start_token

    @abstractmethod
    def create_encoder_prompt(
        self,
        prompt: list[int],
        mm_items: MultiModalDataItems,
    ) -> list[int]:
        """Create input prompt for the encoder. HF processor will be applied on
        this prompt during profiling and generation.
        """
        raise NotImplementedError

    def create_decoder_prompt(
        self,
        prompt: str | list[int],
        mm_items: MultiModalDataItems,
    ) -> str | list[int]:
        """Create input prompt for the decoder."""
        return prompt

    def _get_enc_dec_inputs(
        self,
        prompt: list[int],
        mm_items: MultiModalDataItems,
        encoder_inputs: MultiModalInput,
    ):
        tokenizer = self.info.get_tokenizer()
        decoder_prompt_raw = self.create_decoder_prompt(prompt, mm_items)
        if isinstance(decoder_prompt_raw, str):
            decoder_prompt_text = decoder_prompt_raw
            decoder_prompt_ids = tokenizer.encode(
                decoder_prompt_raw, add_special_tokens=False
            )
        else:
            decoder_prompt_text = None
            decoder_prompt_ids = decoder_prompt_raw

        return mm_enc_dec_input(
            encoder_inputs,
            decoder_prompt_ids,
            decoder_prompt=decoder_prompt_text,
        )

    def apply(
        self,
        inputs: ProcessorInputs,
        timing_ctx: TimingContext,
    ) -> MultiModalEncDecInput:
        """Process multi-modal inputs to be used in vLLM.
        The main processing steps are modified to fit encoder-decoder model:
        1. Create encoder prompt from input prompt text.
        2. Apply the HF processor on encoder prompt.
        3. Copy the input prompt text as decoder prompt inputs.
        """
        encoder_prompt = self.create_encoder_prompt(
            inputs.prompt,
            inputs.mm_data_items,
        )
        encoder_processor_inputs = ProcessorInputs(
            encoder_prompt,
            inputs.mm_data_items,
            inputs.mm_uuid_items,
            hf_processor_mm_kwargs=inputs.hf_processor_mm_kwargs,
            media_io_kwargs=inputs.media_io_kwargs,
            cache=inputs.cache,
        )

        encoder_inputs = super().apply(encoder_processor_inputs, timing_ctx)

        return self._get_enc_dec_inputs(
            prompt=inputs.prompt,
            mm_items=inputs.mm_data_items,
            encoder_inputs=encoder_inputs,
        )
