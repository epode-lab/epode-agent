#!/usr/bin/env python3
"""agent_gsm8k.py OUT.json [--url URL] [--model NAME] [--n 300] [--workers 64]: does tool use help? The same GSM8K test problems
(first N) answered (a) directly, one greedy reply, and (b) by the agent with the python and calculator tools (at most 6 steps).
Reports accuracy, the share of runs that called a tool, calls per run, malformed calls and step-limit stops. The final answer is the
last number of the reply (\\boxed{} first)."""
import argparse
import concurrent.futures as cf
import json
import os
import re
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from epode_agent import Agent, ChatClient, Profile, default_toolbox  # noqa: E402
from epode_agent.agent import SYSTEM  # noqa: E402

NUM = re.compile(r"-?\d[\d,]*\.?\d*")
HINT = ("You may write a short Python program in a ```python block that prints the result; it will be run and you will see its "
        "output before you answer.")
SYSTEMS = {
    "none": None,
    "default": SYSTEM,
    "code": ("Solve the problem step by step. When a calculation is needed, write a short Python program in a ```python block that "
             "prints the result; it will be run and you will see its output. Then finish with the final answer."),
}


def final_number(text):
    i = text.rfind("\\boxed{")
    if i >= 0:
        j = text.find("}", i)
        if j > i:
            text = text[i + 7:j]
    nums = NUM.findall((text or "").replace("$", ""))
    return nums[-1].replace(",", "").rstrip(".") if nums else None


def same(a, b):
    try:
        return a is not None and abs(float(a) - float(b)) < 1e-6
    except ValueError:
        return False


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out")
    ap.add_argument("--url", default="http://127.0.0.1:8401/v1")
    ap.add_argument("--model", default="odyssey-chat")
    ap.add_argument("--profile", default="odyssey-r003")
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--workers", type=int, default=64)
    ap.add_argument("--system", default="code", choices=sorted(SYSTEMS), help="system prompt of the agent runs")
    ap.add_argument("--no-schemas", action="store_true", help="code-block mode: do not send the tool signatures")
    ap.add_argument("--hint", action="store_true", help="put the code instruction in the user message instead of a system prompt")
    a = ap.parse_args()
    from datasets import load_dataset
    ds = load_dataset("openai/gsm8k", "main", split="test").select(range(a.n))
    probs = [(r["question"], r["answer"].split("####")[-1].strip().replace(",", "")) for r in ds]
    client = ChatClient(a.url, a.model, profile=a.profile, max_tokens=768)
    tb = default_toolbox(python_timeout=10, allow=("read", "exec"))             # the python tool is the point of this evaluation
    suffix = "\n\nGive the final answer as a number at the end."

    def direct(p):
        m = client([{"role": "user", "content": p[0] + suffix}])
        return dict(ok=same(final_number(m.get("content") or ""), p[1]))

    def agent(p):
        task = p[0] + ("\n\n" + HINT if a.hint else suffix)   # r003 answers with a bare (often wrong) number when both are present
        prof = Profile("eval", system_role="system", send_schemas=not a.no_schemas, stop_token_ids=client.profile.stop_token_ids,
                       context_tokens=client.profile.context_tokens, max_tokens=768)
        r = Agent(client, tb, system=SYSTEMS[a.system], max_steps=6, profile=prof).run(task)
        calls = [m for m in r.messages if m["role"] == "tool"]
        bad = sum(m["content"].startswith(("error: the arguments", "error: unknown tool")) for m in calls)
        return dict(ok=same(final_number(r.answer), p[1]), calls=r.calls, bad=bad, limit=r.stopped == "step_limit")

    t0 = time.time()
    with cf.ThreadPoolExecutor(a.workers) as ex:
        d = list(ex.map(direct, probs))
        g = list(ex.map(agent, probs))
    n = len(probs)
    res = dict(n=n, system=a.system, schemas=not a.no_schemas, hint=a.hint,
               direct_accuracy=round(100 * sum(x["ok"] for x in d) / n, 2), agent_accuracy=round(100 * sum(x["ok"] for x in g) / n, 2),
               runs_with_a_tool_call=round(100 * sum(x["calls"] > 0 for x in g) / n, 2), calls_per_run=round(sum(x["calls"] for x in g) / n, 2),
               malformed_or_unknown_calls=sum(x["bad"] for x in g), step_limit_stops=sum(x["limit"] for x in g), seconds=round(time.time() - t0))
    print(json.dumps(res))
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
