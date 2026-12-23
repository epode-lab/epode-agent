"""Command line.

  epode-agent "TASK" [--workspace DIR] [--team] ...        run one task and print the answer (and the diff with --diff)
  epode-agent -i [--workspace DIR] ...                     interactive session; each message continues the conversation
  epode-agent bench [--families a,b] [--n 10] [--out DIR]  run the verifiable task suite

Tools are limited by --allow (default read,write,exec); --confirm write,exec asks before each such call.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

from .agent import Agent
from .client import PROFILES, ChatClient
from .multi import Team
from .tools import default_toolbox


def _printer(quiet):
    def show(agent, ev):
        if quiet:
            return
        who = "" if agent.name == "agent" else f"[{agent.name}] "
        if ev.type == "call":
            args = ev.data.get("arguments")
            brief = ", ".join(f"{k}={str(v)[:40]!r}" for k, v in (args.items() if isinstance(args, dict) else []))[:160]
            print(f"  {who}-> {ev.data['name']}({brief})", file=sys.stderr, flush=True)
        elif ev.type == "result":
            first = (ev.data.get("text") or "").strip().splitlines()[:1]
            print(f"  {who}{'ok' if ev.data['ok'] else 'ERR'} {first[0][:150] if first else ''}", file=sys.stderr, flush=True)
        elif ev.type == "fit":
            print(f"  {who}(context: {ev.data.get('how')})", file=sys.stderr, flush=True)
        elif ev.type == "error":
            print(f"  {who}run error: {ev.data.get('error')}", file=sys.stderr, flush=True)
    return show


def _ask(name, kind, args):
    brief = json.dumps(args, ensure_ascii=False)[:300]
    try:
        return input(f"allow {kind} tool {name} {brief}? [y/N] ").strip().lower() in ("y", "yes")
    except EOFError:
        return False


def _client(a):
    return ChatClient(a.url, a.model, profile=a.profile, temperature=a.temperature, api_key=os.environ.get(a.api_key_env))


def _common(ap):
    ap.add_argument("--url", default=os.environ.get("EPODE_AGENT_URL", "http://127.0.0.1:8000/v1"))
    ap.add_argument("--model", default=os.environ.get("EPODE_AGENT_MODEL", "odyssey-chat"))
    ap.add_argument("--profile", default=os.environ.get("EPODE_AGENT_PROFILE", "native"), choices=sorted(PROFILES))
    ap.add_argument("--api-key-env", default="OPENAI_API_KEY", help="environment variable holding the API key, if the server needs one")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--team", action="store_true", help="a lead agent that can delegate sub-tasks to parallel helper agents")


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "bench":
        return bench(argv[1:])
    ap = argparse.ArgumentParser(prog="epode-agent", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("task", nargs="?")
    ap.add_argument("-i", "--interactive", action="store_true")
    ap.add_argument("--workspace", default=None, help="folder the agent works in (file, document and shell tools)")
    ap.add_argument("--allow", default="read,write,exec", help="enabled tool kinds: read, write, exec, net")
    ap.add_argument("--confirm", default="", help="tool kinds that need a yes before each call, e.g. write,exec")
    ap.add_argument("--web", action="store_true", help="add the fetch_url tool (kind net; also add net to --allow)")
    ap.add_argument("--trace", default=None, help="append every event to this JSONL file")
    ap.add_argument("--diff", action="store_true", help="print the diff of all workspace changes at the end")
    ap.add_argument("--quiet", action="store_true")
    _common(ap)
    a = ap.parse_args(argv)
    if not a.task and not a.interactive:
        ap.error("give a task or use -i")
    allow = tuple(x for x in a.allow.split(",") if x)
    tb = default_toolbox(a.workspace, allow=allow, web=a.web, confirm=tuple(x for x in a.confirm.split(",") if x), ask=_ask)
    client = _client(a)
    show = _printer(a.quiet)

    def make():
        if a.team:
            return Team(client, tb, on_event=show, trace=a.trace, lead_steps=a.steps).lead()
        return Agent(client, tb, max_steps=a.steps, on_event=show, trace=a.trace)

    if not a.interactive:
        r = make().run(a.task)
        print(r.answer)
        if a.diff and tb.workspace:
            print(tb.workspace.diff() or "(no changes)")
        return 0 if r.stopped == "answer" else 1
    history = []
    agent = make()
    print("epode-agent interactive session. Empty line or Ctrl-D to quit; /diff shows changes, /undo reverts the last one.", file=sys.stderr)
    while True:
        try:
            msg = input("> ").strip()
        except EOFError:
            break
        if not msg:
            break
        if msg == "/diff":
            print(tb.workspace.diff() if tb.workspace else "(no workspace)")
            continue
        if msg == "/undo":
            print(tb.workspace.undo(1) if tb.workspace else "(no workspace)")
            continue
        r = agent.run(msg, history=history)
        print(r.answer)
        history = [m for m in r.messages if m["role"] != "system"]
    return 0


def bench(argv):
    from .envs import DEFAULT_FAMILIES, make_suite, run_bench
    ap = argparse.ArgumentParser(prog="epode-agent bench", description="Run the verifiable agent task suite.")
    ap.add_argument("--families", default=",".join(DEFAULT_FAMILIES), help="default: all but the long-context families")
    ap.add_argument("--n", type=int, default=10, help="tasks per family")
    ap.add_argument("--seed0", type=int, default=0)
    ap.add_argument("--workers", type=int, default=16, help="tasks run in parallel")
    ap.add_argument("--out", default=None)
    _common(ap)
    a = ap.parse_args(argv)
    client = _client(a)
    tasks = make_suite(a.families.split(","), a.n, a.seed0)

    def make(tb, task):
        if a.team:
            return Team(client, tb, lead_steps=a.steps).lead()
        return Agent(client, tb, max_steps=a.steps)

    rep = run_bench(tasks, make, workers=a.workers, out_dir=a.out)
    rep.pop("records", None)
    rep["client_usage"] = client.stats()
    print(json.dumps(rep, indent=1))
    return 0
