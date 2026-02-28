from __future__ import annotations

from .types import Message


def _format_existing_slots(existing_slots: dict[str, str]) -> str:
    """Decompose slot keys so the model sees the exact field values to reuse."""
    lines: list[str] = []
    for slot_key, value in existing_slots.items():
        parts = slot_key.split(":")
        if len(parts) >= 3:
            stype = parts[0] or "fact"
            entity = parts[1] or "main"
            attribute = parts[2] or "value"
            qualifiers = parts[3] if len(parts) >= 4 else ""
            line = f'  attribute="{attribute}", type="{stype}", entity="{entity}"'
            if qualifiers:
                line += f', qualifiers="{qualifiers}"'
            line += f" → {value}"
        else:
            line = f"  {slot_key}: {value}"
        lines.append(line)
    return "\n".join(lines)


def build_single_pass_prompt(
    current_query: str,
    old_turns: list[Message],
    existing_slots: dict[str, str] | None = None,
) -> str:
    indexed = []
    for i, t in enumerate(old_turns):
        indexed.append(f"[{i}] {t.role.upper()}: {t.content}")

    slots_section = ""
    if existing_slots:
        slots_section = (
            "CURRENTLY KNOWN FACTS (when emitting fact_candidates that update these, "
            "use the exact attribute, type, and entity values shown):\n"
            f"{_format_existing_slots(existing_slots)}\n\n"
        )

    return (
        "You are a memory compressor for a conversation system.\n"
        "Return ONLY valid JSON. No preamble, no explanation, no markdown fences.\n\n"
        "OUTPUT SCHEMA:\n"
        "{\n"
        '  "relevance": {"0": 0.8, "1": 0.2},\n'
        '  "facts": ["fact_a", "fact_b"],\n'
        '  "fact_candidates": [\n'
        '    {"op":"create","type":"goal","entity":"main","attribute":"goal","value":"value_a","qualifiers":""},\n'
        '    {"op":"update","type":"constraint","entity":"main","attribute":"attribute_b","value":"value_b","qualifiers":""}\n'
        "  ],\n"
        '  "summary": "short summary of the conversation so far"\n'
        "}\n\n"
        "RULES:\n"
        "1. relevance: score each turn 0.0-1.0 for how relevant it is to the current topic.\n"
        "2. facts: list key facts as short plain-text strings.\n"
        "3. fact_candidates: structured updates to the memory store.\n"
        "   - op=create: use when a fact is mentioned for the first time.\n"
        "   - op=update: use when a value that was stated before has been CHANGED or CORRECTED.\n"
        "     Example: user said budget is $20,000 then later said budget is $25,000 ->\n"
        '     emit {"op":"update","type":"constraint","entity":"main","attribute":"budget","value":"$25,000","qualifiers":""}.\n'
        "     CRITICAL: whenever a number, name, date, or decision is corrected in the conversation,\n"
        "     you MUST emit op=update with the latest corrected value. Never preserve a stale value.\n"
        "   - op=retract: use when a fact is explicitly cancelled or no longer applies.\n"
        "4. summary: 1-3 sentences covering the durable context.\n\n"
        f"{slots_section}"
        f"CURRENT TOPIC:\n{current_query}\n\n"
        f"CONVERSATION TURNS:\n{chr(10).join(indexed)}\n\n"
        "JSON:"
    )
