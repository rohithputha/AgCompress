from __future__ import annotations

import json
import re
from typing import Any


def _normalize(candidate: str) -> str:
    """Apply common repairs: Python literals, trailing commas, unquoted keys."""
    candidate = re.sub(r"\bTrue\b", "true", candidate)
    candidate = re.sub(r"\bFalse\b", "false", candidate)
    candidate = re.sub(r"\bNone\b", "null", candidate)
    candidate = re.sub(r",\s*([}\]])", r"\1", candidate)
    candidate = re.sub(r"(\{|,)\s*([A-Za-z_][A-Za-z0-9_]*)\s*:", r'\1 "\2":', candidate)
    return candidate


def _try_close_truncated(candidate: str) -> dict[str, Any] | None:
    """Progressively strip trailing characters, close open structures, and parse."""
    max_strip = min(300, len(candidate) - 1)
    for strip in range(max_strip):
        base = candidate[: len(candidate) - strip] if strip > 0 else candidate
        base = base.rstrip(", \t\n:")
        if not base or base[0] != "{":
            continue

        # Close an unclosed string literal (odd number of unescaped quotes).
        unescaped_quotes = len(re.findall(r'(?<!\\)"', base))
        if unescaped_quotes % 2 == 1:
            base += '"'

        # Close unclosed arrays and objects.
        open_brackets = base.count("[") - base.count("]")
        open_braces = base.count("{") - base.count("}")
        if open_brackets < 0 or open_braces < 0:
            continue

        closed = base + "]" * open_brackets + "}" * open_braces
        closed = re.sub(r",\s*([}\]])", r"\1", closed)

        try:
            result = json.loads(closed)
            if isinstance(result, dict):
                return result
        except json.JSONDecodeError:
            continue
    return None


def parse_json_with_repair(raw: str) -> dict[str, Any]:
    # Fast path: valid JSON as-is.
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        pass

    start = raw.find("{")
    if start < 0:
        raise ValueError("No JSON object found in model output")

    end = raw.rfind("}")
    if end > start:
        # If there is non-trivial content after the last }, the output is
        # truncated and the last } is an inner brace — take the full string.
        trailing = raw[end + 1 :].strip()
        if not trailing:
            candidate = raw[start : end + 1]
        else:
            candidate = raw[start:]
    else:
        candidate = raw[start:]

    candidate = _normalize(candidate)

    try:
        return json.loads(candidate)
    except json.JSONDecodeError:
        pass

    # Truncation repair: progressively strip and close structures.
    result = _try_close_truncated(candidate)
    if result is not None:
        return result

    raise ValueError("Unable to repair JSON from model output")
