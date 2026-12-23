#!/usr/bin/env python3
"""build_sft.py TRAJECTORIES.jsonl [MORE.jsonl ...] OUT.jsonl [--all-tools] [--keep-failed]: agent SFT rows from bench trajectories.

Keeps the runs whose checker passed and that ended with an answer, and writes {"id", "src", "messages", "tools"} rows in the layout
of the Epode tool renderer (epode-posttraining ody_chat.render_tools): assistant tool calls as [{"name", "arguments": {...}}], tool
results as "tool" messages. The tool list of each row is the compact core set (what the `epode` profile serves) plus any other tool
the run used, so training matches deployment. Exact duplicates (same task prompt and same calls) are dropped. Prints counts."""
import argparse
import collections
import hashlib
import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from epode_agent import default_toolbox  # noqa: E402
from epode_agent.client import CORE_TOOLS  # noqa: E402


def convert(row, schemas_compact):
    msgs, used = [], set()
    for m in row["messages"]:
        r = {"role": m["role"], "content": m.get("content") or ""}
        if m["role"] == "assistant" and m.get("tool_calls"):
            calls = []
            for tc in m["tool_calls"]:
                fn = tc.get("function", tc)
                a = fn.get("arguments", {})
                if isinstance(a, str):
                    try:
                        a = json.loads(a) if a.strip() else {}
                    except json.JSONDecodeError:
                        return None, used          # never train on an unreadable call
                calls.append({"name": fn["name"], "arguments": a})
                used.add(fn["name"])
            r["tool_calls"] = calls
        msgs.append(r)
    names = list(CORE_TOOLS) + sorted(n for n in used if n not in CORE_TOOLS)
    missing = [n for n in names if n not in schemas_compact]
    if missing:
        return None, used
    return {"messages": msgs, "tools": [schemas_compact[n] for n in names]}, used


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("files", nargs="+")
    ap.add_argument("--keep-failed", action="store_true")
    a = ap.parse_args()
    *inputs, out = a.files
    tb = default_toolbox(tempfile.mkdtemp(), allow=("read", "write", "exec"))      # only the schemas are used: nothing runs here
    compact = {s["function"]["name"]: s for s in tb.schemas(compact=True)}
    n = collections.Counter()
    seen = set()
    with open(out, "w") as f:
        for path in inputs:
            for line in open(path):
                row = json.loads(line)
                meta = row.get("meta", {})
                fam = meta.get("family", "unknown")
                n["read"] += 1
                if not a.keep_failed and (not meta.get("passed") or meta.get("stopped") != "answer"):
                    n["not_passed"] += 1
                    continue
                conv, used = convert(row, compact)
                if conv is None:
                    n["unconvertible"] += 1
                    continue
                key = hashlib.sha256(json.dumps([m for m in conv["messages"] if m["role"] != "tool"], sort_keys=True).encode()).hexdigest()
                if key in seen:
                    n["duplicate"] += 1
                    continue
                seen.add(key)
                conv.update(id=f"agent_{meta.get('task', n['kept'])}".replace("/", "_"), src=f"agent_env_{fam}")
                f.write(json.dumps(conv, ensure_ascii=False) + "\n")
                n["kept"] += 1
                n["fam_" + fam] += 1
                for u in used:
                    n["tool_" + u] += 1
    print(json.dumps(dict(n), indent=1))


if __name__ == "__main__":
    main()
