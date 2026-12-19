# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Deterministic shape policy shared by every TP rank; no device queries."""

from dataclasses import dataclass

MIN_ROWS = 4096
MAX_ROWS = 32768


@dataclass(frozen=True)
class Geometry:
    tokens: int
    parts: int

    @property
    def rows(self):
        return self.tokens // self.parts

    @property
    def owner_rows(self):
        return self.tokens // 4


def select(rows, max_rows):
    if not MIN_ROWS <= rows <= min(max_rows, MAX_ROWS):
        return None
    parts = 2 if rows < 8192 else 4 if rows < 16384 else 8
    alignment = 4 * parts * 64
    return Geometry(rows // alignment * alignment, parts)


def prepared_geometries(max_rows):
    return sorted(
        {
            select(rows, max_rows)
            for rows in range(MIN_ROWS, min(max_rows, MAX_ROWS) + 1)
        },
        key=lambda x: x.tokens,
    )
