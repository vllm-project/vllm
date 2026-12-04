# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Generic, Literal, Protocol, TypeVar

import msgspec

from vllm.logger import init_logger
from vllm.v1.kv_hints.fields import ApplyAt, Location
from vllm.v1.kv_hints.protocol import KvHintAction, KvHintsEnvelope

if TYPE_CHECKING:
    from vllm.v1.request import Request

logger = init_logger(__name__)
Payload = TypeVar("Payload")
Payload_contra = TypeVar("Payload_contra", contravariant=True)


@dataclass(frozen=True)
class KvHintResult:
    """Engine-local outcome of one action.

    `rejected` means the payload is malformed. `unsupported` means it is valid
    but this engine cannot run it."""

    status: Literal["applied", "deferred", "rejected", "unsupported"]
    reason: str | None = None


class KvHintExecutor(Protocol[Payload_contra]):
    """Runs one action type. The dispatcher calls `apply` once per hook with
    every hint of that type, and expects one result per hint, in order."""

    @property
    def locations(self) -> frozenset[Location]:
        """Media that this executor serves; hints at other media are
        unsupported."""
        ...

    def apply(
        self, hints: Sequence[Payload_contra], request: "Request | None"
    ) -> Sequence[KvHintResult]: ...


@dataclass(frozen=True)
class UnsupportedExecutor:
    """Accepts hints at `locations` and reports each one as unsupported. A
    placeholder until a real executor is registered."""

    locations: frozenset[Location]
    reason: str

    def apply(
        self, hints: Sequence[Any], request: "Request | None"
    ) -> Sequence[KvHintResult]:
        return [KvHintResult("unsupported", reason=self.reason)] * len(hints)


@dataclass(frozen=True)
class _Registration(Generic[Payload]):
    payload_type: type[Payload]
    executor: KvHintExecutor[Payload]
    # None: the payload's own `apply_at` field decides.
    apply_at: ApplyAt | None


@dataclass(frozen=True)
class _Hint:
    index: int
    message_id: str
    action: KvHintAction
    registration: _Registration[Any]
    payload: Any


def _has_apply_at_field(payload_type: type) -> bool:
    return "apply_at" in getattr(payload_type, "__struct_fields__", ())


class KvHintDispatcher:
    """Decode native actions at admission and run them at their hook."""

    def __init__(self) -> None:
        self._registrations: dict[tuple[str, str], _Registration[Any]] = {}
        self._pending: dict[str, list[_Hint]] = {}

    def register(
        self,
        action_type: str,
        action_version: str,
        payload_type: type[Payload],
        executor: KvHintExecutor[Payload],
        *,
        apply_at: ApplyAt | None = None,
    ) -> None:
        """Register an executor. A payload type with an `apply_at` field picks
        its hook per hint; any other type passes one fixed `apply_at` here."""
        if not action_type.startswith("vllm."):
            raise ValueError(f"Native KV hint types start with 'vllm.': {action_type}")
        if _has_apply_at_field(payload_type) == (apply_at is not None):
            raise ValueError(
                "Set apply_at either as a payload field or at registration, "
                f"not both or neither: {action_type}"
            )
        # TODO: Allow one executor per location of the same action type (for
        # example vllm.set_priority on GPU and on CPU) once a second one exists.
        key = (action_type, action_version)
        if key in self._registrations:
            raise ValueError(f"KV hint executor already registered: {key}")
        self._registrations[key] = _Registration(payload_type, executor, apply_at)

    def dispatch(self, request: "Request") -> list[tuple[KvHintAction, KvHintResult]]:
        """Run admission hints and defer completion hints. Backend-owned
        actions are left untouched."""
        envelope = request.kv_hints
        if envelope is None:
            return []
        results: dict[int, tuple[KvHintAction, KvHintResult]] = {}
        admitted: list[_Hint] = []
        for index, action in enumerate(envelope.actions):
            if not action.action_type.startswith("vllm."):
                continue
            hint_or_result = self._decode(index, envelope, action)
            if isinstance(hint_or_result, KvHintResult):
                results[index] = (action, hint_or_result)
                continue
            hint = hint_or_result
            when = hint.registration.apply_at or hint.payload.apply_at
            if when == "admission":
                admitted.append(hint)
            else:
                self._pending.setdefault(request.request_id, []).append(hint)
                results[index] = (action, KvHintResult("deferred"))
        results.update(self._run(admitted, request))
        return [results[index] for index in sorted(results)]

    def finish(
        self, request: "Request", *, successful: bool
    ) -> list[tuple[KvHintAction, KvHintResult]]:
        """Release completion hints on every terminal path; run them only on
        success."""
        pending = self._pending.pop(request.request_id, [])
        if not successful:
            return []
        results = self._run(pending, request)
        return [results[hint.index] for hint in pending]

    def _decode(
        self, index: int, envelope: KvHintsEnvelope, action: KvHintAction
    ) -> "_Hint | KvHintResult":
        registration = self._registrations.get(
            (action.action_type, action.action_version)
        )
        if envelope.protocol_version != "0.1" or registration is None:
            return KvHintResult("unsupported")
        try:
            payload = msgspec.convert(
                action.payload, type=registration.payload_type, strict=True
            )
        except (msgspec.ValidationError, ValueError) as exc:
            result = KvHintResult("rejected", reason=str(exc))
            _log_rejection(envelope.message_id, action, result)
            return result
        # TODO: Choose the executor by location here once a type has several.
        location = getattr(payload, "location", None)
        if location is not None and location not in registration.executor.locations:
            return KvHintResult(
                "unsupported", reason=f"No executor for location {location}"
            )
        return _Hint(index, envelope.message_id, action, registration, payload)

    @staticmethod
    def _run(
        hints: list[_Hint], request: "Request | None"
    ) -> dict[int, tuple[KvHintAction, KvHintResult]]:
        """Call each executor once with all of its hints."""
        groups: dict[int, list[_Hint]] = {}
        for hint in hints:
            groups.setdefault(id(hint.registration), []).append(hint)
        results = {}
        for group in groups.values():
            executor = group[0].registration.executor
            outcomes = executor.apply([hint.payload for hint in group], request)
            if len(outcomes) != len(group):
                raise RuntimeError(
                    f"{type(executor).__name__} returned {len(outcomes)} results "
                    f"for {len(group)} hints"
                )
            for hint, result in zip(group, outcomes):
                _log_rejection(hint.message_id, hint.action, result)
                results[hint.index] = (hint.action, result)
        return results


def _log_rejection(message_id: str, action: KvHintAction, result: KvHintResult) -> None:
    if result.status == "rejected":
        logger.warning(
            "Rejected KV hint %s/%s: %s", message_id, action.action_id, result.reason
        )
