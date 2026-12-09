# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Startup policy for R2O-owned flags and the ALU companion convention."""

import os
import re

_TRUE = frozenset(("1", "true", "yes", "on"))
_FALSE = frozenset(("", "0", "false", "no", "off"))


def read_bool(name: str, default: bool = False) -> bool:
    """Unset uses the default; explicit empty is off. Reject unknown values."""
    raw = os.getenv(name)
    if raw is None:
        return default
    value = raw.strip(" \t\n\r\v\f").lower()
    if value in _TRUE:
        return True
    if value in _FALSE:
        return False
    raise ValueError(f"{name}: expected 1/0, true/false, yes/no, or on/off")


def read_alu_bool(name: str) -> bool:
    """Preserve the companion convention, including fail-closed disables."""
    return os.getenv(name, "").strip(" \t\n\r\v\f").lower() not in _FALSE


def read_gdn_decode_mode() -> int:
    name = "VLLM_ROCM_GFX1030_GDN_ALU"
    value = os.getenv(name, "0").strip(" \t\n\r\v\f").lower()
    if value == "2":
        return 2
    return int(read_bool(name))


def read_bounded_int(name: str, default: int, low: int, high: int) -> int:
    raw = os.getenv(name)
    if raw is None:
        return default
    value = raw.strip()
    if not re.fullmatch(r"[0-9]+", value):
        raise ValueError(f"{name}: expected integer in [{low}, {high}]")
    # Avoid conversion of arbitrarily long strings.
    digits = value.lstrip("0") or "0"
    if len(digits) > len(str(high)):
        raise ValueError(f"{name}: expected integer in [{low}, {high}]")
    number = int(digits)
    if not low <= number <= high:
        raise ValueError(f"{name}: expected integer in [{low}, {high}]")
    return number
