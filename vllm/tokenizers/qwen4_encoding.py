# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Qwen4 chat protocol encoder.

Adapted from https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/main/encoding_qwen4.py.
Input: OpenAI-compatible messages (+ optional `tools`).
Output: an ordered list of `EncodeSegment` -- each a chunk of text tagged with
`allow_special`. Only protocol delimiters use `allow_special=True`; data cannot
inject control tokens.
"""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass
from typing import Any, ClassVar, Literal, TypeAlias

IM_START = "<|im_start|>"
IM_END = "<|im_end|>"
TOOL_CALL_O, TOOL_CALL_C = "<tool_call>", "</tool_call>"
THINK_O, THINK_C = "<think>", "</think>"
VISION_START, VISION_END, IMAGE_PAD, VIDEO_PAD = (
    "<|vision_start|>",
    "<|vision_end|>",
    "<|image_pad|>",
    "<|video_pad|>",
)
AUDIO_START, AUDIO_END, AUDIO_PAD = (
    "<|audio_start|>",
    "<|audio_end|>",
    "<|audio_pad|>",
)

ReasoningEffort: TypeAlias = Literal["xhigh", "high", "low", "off"]
ReasoningEffortType: TypeAlias = ReasoningEffort | None


@dataclass
class EncodeSegment:
    """One contiguous chunk of the rendered conversation."""

    text: str
    allow_special: bool
    trainable: bool = False
    tag: str = ""

    def __repr__(self) -> str:
        flag = "S" if self.allow_special else "."
        tr = "T" if self.trainable else "."
        return f"Seg[{flag}{tr} {self.tag}]{self.text!r}"


class Qwen4ChatEncoder:
    DEFAULT_TOOL_SYSTEM = ""
    SUPPORTED_ROLES = ("system", "user", "assistant", "tool")
    SUPPORTED_REASONING_EFFORTS: ClassVar[tuple[ReasoningEffort, ...]] = (
        "xhigh",
        "high",
        "low",
        "off",
    )
    REASONING_INSTRUCTIONS: ClassVar[dict[ReasoningEffort, str]] = {
        effort_level: f"Reasoning effort is set to {effort_level}."
        for effort_level in SUPPORTED_REASONING_EFFORTS
    }
    # (enable_thinking, reasoning_effort) -> effective_reasoning_effort
    THINKING_MAPPING: ClassVar[
        dict[tuple[bool | None, ReasoningEffortType], ReasoningEffortType]
    ] = {
        (None, None): "high",
        (None, "off"): "off",
        (None, "low"): "low",
        (None, "high"): "high",
        (None, "xhigh"): "xhigh",
        (False, None): "off",
        (False, "off"): "off",
        (False, "low"): None,
        (False, "high"): None,
        (False, "xhigh"): None,
        (True, None): "high",
        (True, "off"): None,
        (True, "low"): "low",
        (True, "high"): "high",
        (True, "xhigh"): "xhigh",
    }

    def __init__(self) -> None:
        self.strict_arguments = True
        self.reorder_tool_results = True

    @classmethod
    def normalize_thinking_controls(
        cls,
        enable_thinking: bool | None = None,
        reasoning_effort: ReasoningEffortType = "high",
    ) -> ReasoningEffort:
        """Validate and normalize the thinking control values."""
        if enable_thinking is not None and not isinstance(enable_thinking, bool):
            raise ValueError(
                f"unsupported enable_thinking value: {enable_thinking!r}, "
                "expected True, False, or None"
            )

        if (
            reasoning_effort is not None
            and reasoning_effort not in cls.SUPPORTED_REASONING_EFFORTS
        ):
            raise ValueError(
                f"unsupported reasoning_effort value: {reasoning_effort!r}, "
                f"expected one of {cls.SUPPORTED_REASONING_EFFORTS}"
            )

        effective_reasoning_effort = cls.THINKING_MAPPING.get(
            (enable_thinking, reasoning_effort), None
        )
        if effective_reasoning_effort is None:
            raise ValueError(
                f"conflict thinking settings: {enable_thinking=} {reasoning_effort=} "
            )
        return effective_reasoning_effort

    def normalize_messages(
        self,
        messages: list[dict[str, Any]],
        *,
        preserve_thinking: bool | None = True,
    ) -> list[dict[str, Any]]:
        """Apply reasoning/role normalization and align tool results."""
        if preserve_thinking is not None and not isinstance(preserve_thinking, bool):
            raise ValueError(
                f"unsupported preserve_thinking value: {preserve_thinking!r}, "
                "expected True, False, or None"
            )

        if preserve_thinking is None:
            preserve_thinking = True

        msgs = copy.deepcopy(messages)

        for m in msgs:
            if m.get("role") == "developer":
                m["role"] = "system"

            if m["role"] not in self.SUPPORTED_ROLES:
                raise ValueError(
                    f"unsupported message role: {m['role']!r}, "
                    f"expected {self.SUPPORTED_ROLES}"
                )

            if "reasoning_content" not in m and "reasoning" in m:
                m["reasoning_content"] = m["reasoning"]
                del m["reasoning"]

        if not preserve_thinking:
            last_user = next(
                (
                    i
                    for i in range(len(msgs) - 1, -1, -1)
                    if msgs[i].get("role") == "user"
                ),
                -1,
            )
            for i, m in enumerate(msgs):
                if i < last_user and m.get("role") == "assistant":
                    m["reasoning_content"] = []

        if self.reorder_tool_results:
            msgs = self._reorder_tool_results(msgs)
        return msgs

    def encode(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        *,
        add_generation_prompt: bool = False,
        enable_thinking: bool | None = None,
        reasoning_effort: ReasoningEffortType = None,
        preserve_thinking: bool | None = True,
    ) -> list[EncodeSegment]:
        """Build the segment list for a whole conversation."""
        effective_effort = self.normalize_thinking_controls(
            enable_thinking, reasoning_effort
        )
        msgs = self.normalize_messages(messages, preserve_thinking=preserve_thinking)

        segs: list[EncodeSegment] = []
        tools_norm = self._normalize_tools(tools)

        effort_instructions = self.REASONING_INSTRUCTIONS.get(effective_effort)
        if effort_instructions is not None:
            msgs.insert(0, {"role": "system", "content": effort_instructions})

        # Decide where tools go, synthesizing a leading system turn if needed.
        tools_target = None
        if tools_norm:
            if msgs and msgs[0].get("role") == "system":
                tools_target = 0
            else:
                msgs.insert(0, {"role": "system", "content": self.DEFAULT_TOOL_SYSTEM})
                tools_target = 0

        for i, m in enumerate(msgs):
            role = m.get("role")
            if role == "system":
                self._render_system(
                    segs,
                    m,
                    tools_norm if i == tools_target else None,
                )
            elif role == "user":
                self._render_user(segs, m)
            elif role == "assistant":
                self._render_assistant(segs, m, thinking_off=effective_effort == "off")
            elif role == "tool":
                self._render_tool(segs, m)
            else:
                raise ValueError(
                    f"unsupported message role: {role!r}, "
                    f"expected {self.SUPPORTED_ROLES}"
                )

        if add_generation_prompt:
            self._sp(segs, f"{IM_START}assistant\n", "gen", trainable=False)
            self._sp(segs, THINK_O, "gen", trainable=False)
            if effective_effort == "off":
                self._sp(segs, THINK_C, "gen", trainable=False)
        return segs

    def _sp(
        self,
        segs: list[EncodeSegment],
        text: str,
        tag: str,
        trainable: bool = False,
    ) -> None:
        """Scaffolding (special tokens recognized)."""
        if not text:
            return
        segs.append(
            EncodeSegment(text, allow_special=True, trainable=trainable, tag=tag)
        )

    def _dt(
        self,
        segs: list[EncodeSegment],
        text: str,
        tag: str,
        trainable: bool = False,
    ) -> None:
        """Data (special tokens not recognized -> anti-injection)."""
        if not text:
            return
        segs.append(
            EncodeSegment(text, allow_special=False, trainable=trainable, tag=tag)
        )

    def _render_system(
        self,
        segs: list[EncodeSegment],
        m: dict[str, Any],
        tools_norm: list[dict[str, Any]] | None,
    ) -> None:
        self._sp(segs, f"{IM_START}system\n", "sys/role")
        content = m.get("content")
        content_segs: list[EncodeSegment] = []
        self._render_content(content_segs, content, "sys/content", trainable=False)
        segs.extend(content_segs)
        if tools_norm:
            if any(s.text for s in content_segs):
                self._sp(segs, "\n\n", "sys/sep")
            self._render_tools_block(segs, tools_norm)
        self._sp(segs, f"{IM_END}\n", "sys/role")

    def _render_user(self, segs: list[EncodeSegment], m: dict[str, Any]) -> None:
        self._sp(segs, f"{IM_START}user\n", "user/role")
        self._render_content(segs, m.get("content"), "user/content", trainable=False)
        self._sp(segs, f"{IM_END}\n", "user/role")

    def _render_tool(self, segs: list[EncodeSegment], m: dict[str, Any]) -> None:
        self._sp(segs, f"{IM_START}tool\n", "tool/role")
        self._render_content(segs, m.get("content"), "tool/content", trainable=False)
        self._sp(segs, f"\n{IM_END}\n", "tool/role")

    def _render_assistant(
        self,
        segs: list[EncodeSegment],
        m: dict[str, Any],
        *,
        thinking_off: bool = False,
    ) -> None:
        self._sp(segs, f"{IM_START}assistant\n", "asst/role", trainable=False)
        content = m.get("content")
        reasoning = m.get("reasoning_content")
        tool_calls = m.get("tool_calls") or []

        content_block: list[EncodeSegment] = []
        self._render_content(content_block, content, "asst/content", trainable=True)

        # Canonicalize only the outer data-text boundaries of the content field,
        # stopping at the first media/control segment.
        for segment in content_block:
            if not segment.text:
                continue
            if segment.allow_special:
                break
            segment.text = segment.text.lstrip()
            if segment.text:
                break
        for segment in reversed(content_block):
            if not segment.text:
                continue
            if segment.allow_special:
                break
            segment.text = segment.text.rstrip()
            if segment.text:
                break

        reasoning_text = self._reasoning_to_text(reasoning).strip()
        self._sp(segs, THINK_O, "asst/think", trainable=False)
        self._dt(segs, reasoning_text, "asst/think", trainable=True)
        self._sp(
            segs,
            THINK_C,
            "asst/think",
            trainable=not (thinking_off and not reasoning_text),
        )

        if content_block:
            segs.extend(content_block)
        for tc in tool_calls:
            segs.extend(self._tool_call_segments(tc, trainable=True))

        self._sp(segs, IM_END, "asst/role", trainable=True)
        self._sp(segs, "\n", "asst/role", trainable=False)

    def _tool_call_segments(
        self, tc: dict[str, Any], *, trainable: bool
    ) -> list[EncodeSegment]:
        name, arguments = self._tc_fields(tc)
        pairs = self._normalize_arguments(arguments)
        body = ["<function=", name, ">\n"]
        for k, v in pairs:
            body.extend(
                (
                    "<parameter=",
                    self._as_text(k),
                    ">\n",
                    self._as_text(v),
                    "\n</parameter>\n",
                )
            )
        body.append("</function>\n")
        return [
            EncodeSegment(f"{TOOL_CALL_O}\n", True, trainable, "tc/open"),
            EncodeSegment("".join(body), False, trainable, "tc/body"),
            EncodeSegment(TOOL_CALL_C, True, trainable, "tc/close"),
        ]

    @staticmethod
    def _tool_call_id_index(tool_calls: Any) -> dict[str, tuple[int, Any]]:
        index: dict[str, tuple[int, Any]] = {}
        if not isinstance(tool_calls, list):
            return index
        for position, tool_call in enumerate(tool_calls, start=1):
            if not isinstance(tool_call, dict):
                continue
            call_id = tool_call.get("id")
            if call_id is None:
                continue
            key = str(call_id)
            if key in index:
                continue
            function = tool_call.get("function")
            name = (
                function.get("name")
                if isinstance(function, dict)
                else tool_call.get("name")
            )
            index[key] = (position, name)
        return index

    def _reorder_tool_results(
        self, messages: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        id_index: dict[str, tuple[int, Any]] = {}
        i, n = 0, len(messages)
        while i < n:
            m = messages[i]
            role = m.get("role")
            if role == "assistant":
                id_index = self._tool_call_id_index(m.get("tool_calls"))
                out.append(m)
                i += 1
                continue
            if role != "tool":
                out.append(m)
                i += 1
                continue
            run: list[tuple[int, int, dict[str, Any], Any]] = []
            off, unresolved = 0, False
            while i < n and messages[i].get("role") == "tool":
                tm = messages[i]
                cid = tm.get("tool_call_id", tm.get("id"))
                matched = id_index.get(str(cid)) if cid is not None else None
                if matched is None:
                    unresolved = True
                    run.append((-1, off, tm, None))
                else:
                    pos, name = matched
                    run.append((pos, off, tm, name))
                off += 1
                i += 1
            if unresolved:
                out.extend(t[2] for t in run)
            else:
                run.sort(key=lambda t: (t[0], t[1]))
                for _, _, tool_message, name in run:
                    resolved = dict(tool_message)
                    if name is not None:
                        resolved["tool"] = name
                        if "name" in resolved:
                            resolved["name"] = name
                    out.append(resolved)
        return out

    @staticmethod
    def _tc_fields(tc: dict[str, Any]) -> tuple[str, Any]:
        if "function" in tc and isinstance(tc["function"], dict):
            fn = tc["function"]
            return fn.get("name", ""), fn.get("arguments")
        return tc.get("name", ""), tc.get("arguments")

    def _normalize_arguments(self, arguments: Any) -> list[tuple[str, Any]]:
        """Normalize arguments to an ordered list of `(key, value)` pairs."""
        if arguments is None:
            return []
        if isinstance(arguments, str):
            s = arguments.strip()
            if s == "":
                return []
            try:
                arguments = json.loads(s)
            except json.JSONDecodeError as e:
                if self.strict_arguments:
                    raise ValueError(
                        f"tool arguments not valid JSON: {arguments!r}"
                    ) from e
                return [("", arguments)]
        if isinstance(arguments, dict):
            return list(arguments.items())
        if isinstance(arguments, list):
            pairs: list[tuple[str, Any]] = []
            for item in arguments:
                if isinstance(item, dict):
                    pairs.extend(item.items())
                elif self.strict_arguments:
                    raise ValueError(
                        f"list argument element must be dict, got {item!r}"
                    )
            return pairs
        if self.strict_arguments:
            raise ValueError(f"unsupported arguments type: {type(arguments)}")
        return [("", arguments)]

    @staticmethod
    def _as_text(v: Any) -> str:
        if isinstance(v, str):
            return v
        return json.dumps(v, ensure_ascii=False)

    @classmethod
    def _reasoning_to_text(cls, reasoning: Any) -> str:
        if reasoning is None:
            return ""
        if isinstance(reasoning, str):
            return reasoning
        if isinstance(reasoning, list):
            out: list[str] = []
            for part in reasoning:
                if isinstance(part, str):
                    out.append(part)
                elif isinstance(part, dict) and part.get("type") in (None, "text"):
                    out.append(part.get("text", ""))
                else:
                    out.append(cls._as_text(part))
            return "".join(out)
        return cls._as_text(reasoning)

    def _render_tools_block(
        self, segs: list[EncodeSegment], tools_norm: list[dict[str, Any]]
    ) -> None:
        self._sp(
            segs,
            "# Tools\n\n"
            "You may call one or more functions to assist with the user query.\n\n"
            "You are provided with function signatures within <tools></tools> "
            "XML tags:\n"
            "<tools>\n",
            "tools/prose",
        )
        for t in tools_norm:
            self._dt(segs, json.dumps(t, ensure_ascii=False), "tools/schema")
            self._sp(segs, "\n", "tools/sep")
        self._sp(
            segs,
            "</tools>\n\nIf you choose to call a function, use exactly this format:\n",
            "tools/prose2",
        )
        self._sp(segs, f"{TOOL_CALL_O}\n", "tools/ex")
        self._dt(
            segs,
            "<function={function-name}>\n"
            "<parameter={parameter-name}>\n"
            "{parameter-value}\n"
            "</parameter>\n"
            "</function>\n",
            "tools/ex",
        )
        self._sp(segs, TOOL_CALL_C, "tools/ex")

    @staticmethod
    def _normalize_tools(tools: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
        if not tools:
            return []
        out: list[dict[str, Any]] = []
        for t in tools:
            if isinstance(t, dict) and t.get("type") == "function" and "function" in t:
                out.append(t)
            elif isinstance(t, dict) and "function" in t:
                out.append({"type": "function", "function": t["function"]})
            elif isinstance(t, dict):
                out.append({"type": "function", "function": t})
            else:
                raise ValueError(f"unsupported tool spec: {t!r}")
        return out

    def _render_content(
        self,
        segs: list[EncodeSegment],
        content: Any,
        tag: str,
        *,
        trainable: bool,
    ) -> None:
        if content is None:
            return
        if isinstance(content, str):
            self._dt(segs, content, tag, trainable=trainable)
            return
        if isinstance(content, list):
            for part in content:
                if isinstance(part, str):
                    self._dt(segs, part, tag, trainable=trainable)
                    continue
                ptype = part.get("type")
                if ptype == "text":
                    self._dt(segs, part.get("text", ""), tag, trainable=trainable)
                elif ptype in ("image", "image_url"):
                    self._sp(
                        segs, f"{VISION_START}{IMAGE_PAD}{VISION_END}", f"{tag}/image"
                    )
                elif ptype in ("video", "video_url"):
                    self._sp(
                        segs, f"{VISION_START}{VIDEO_PAD}{VISION_END}", f"{tag}/video"
                    )
                elif ptype in ("audio", "audio_url"):
                    self._sp(
                        segs, f"{AUDIO_START}{AUDIO_PAD}{AUDIO_END}", f"{tag}/audio"
                    )
                else:
                    raise ValueError(f"unsupported content part type: {ptype!r}")
            return
        self._dt(segs, self._as_text(content), tag, trainable=trainable)
