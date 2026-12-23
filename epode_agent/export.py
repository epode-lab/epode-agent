"""Turn agent runs into training rows.

A row is {"messages": [...], "tools": [...], "meta": {...}} in the OpenAI chat format, which the Epode chat template renders with
native Hermes-style <tool_call> / <tool_response> blocks. Only the information a model should learn from is kept: no finish reasons,
no fitted (shortened) context, no hidden reasoning.
"""
from __future__ import annotations

import json
from typing import Optional

from .agent import RunResult

KEEP = ("role", "content", "tool_calls", "tool_call_id", "name")


def to_row(result: RunResult, tools: Optional[list], meta: Optional[dict] = None, drop_system: bool = False) -> dict:
    msgs = []
    for m in result.messages:
        if drop_system and m["role"] == "system":
            continue
        r = {k: m[k] for k in KEEP if k in m and m[k] not in (None, "")}
        if m["role"] == "assistant" and "content" not in r:
            r["content"] = ""
        if m["role"] == "tool":
            r.setdefault("content", "")
        msgs.append(r)
    return {"messages": msgs, "tools": tools or [], "meta": dict(meta or {}, steps=result.steps, calls=result.calls,
                                                                 tool_errors=result.tool_errors, stopped=result.stopped)}


def write_rows(rows, path):
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
