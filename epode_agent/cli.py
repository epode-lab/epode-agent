"""Command line.

  epode-agent "TASK" [--workspace DIR] [--team] ...        run one task and print the answer (and the diff with --diff)
  epode-agent -i [--workspace DIR] ...                     interactive session; each message continues the conversation
  epode-agent bench [--families a,b] [--n 10] [--out DIR]  run the verifiable task suite

Tools are limited by --allow. The default is read: the agent can list, read and search the workspace and calculate, and nothing else.
--allow read,write lets it change workspace files (journaled; --diff shows the changes); adding exec lets it run Python and shell
commands, which run with your own rights and are not sandboxed; net (with --web) lets it fetch URLs. --confirm write,exec asks
before each such call.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

from .agent import SYSTEM, Agent
from .client import PROFILES, ChatClient
from .multi import Team
from .tools import KINDS, default_toolbox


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
    ap.add_argument("--allow", default="read", help="enabled tool kinds, comma-separated: read (default), write, exec, net")
    ap.add_argument("--confirm", default="", help="tool kinds that need a yes before each call, e.g. write,exec")
    ap.add_argument("--tools", default=None, help="only these tools (comma-separated names, e.g. calculator), out of the enabled kinds")
    ap.add_argument("--system", default=None, help="system prompt instead of the default one (text, or @FILE)")
    ap.add_argument("--web", action="store_true", help="add the fetch_url tool (kind net; also add net to --allow)")
    ap.add_argument("--trace", default=None, help="append every event to this JSONL file")
    ap.add_argument("--diff", action="store_true", help="print the diff of all workspace changes at the end")
    ap.add_argument("--quiet", action="store_true")
    _common(ap)
    a = ap.parse_args(argv)
    if not a.task and not a.interactive:
        ap.error("give a task or use -i")
    allow = tuple(x.strip() for x in a.allow.split(",") if x.strip())
    confirm = tuple(x.strip() for x in a.confirm.split(",") if x.strip())
    bad = [k for k in allow + confirm if k not in KINDS]
    if bad:
        ap.error(f"unknown tool kind(s) {', '.join(bad)}; the kinds are {', '.join(KINDS)}")
    tb = default_toolbox(a.workspace, allow=allow, web=a.web, confirm=confirm, ask=_ask)
    if a.tools:
        names = [x.strip() for x in a.tools.split(",") if x.strip()]
        unknown = [n for n in names if n not in tb]
        if unknown:
            ap.error(f"tool(s) {', '.join(unknown)} not among the enabled tools ({', '.join(tb.names())})")
        tb = tb.subset(names=names)
    system = SYSTEM
    if a.system is not None:
        if a.system.startswith("@"):
            with open(a.system[1:], encoding="utf-8") as f:
                system = f.read()
        else:
            system = a.system
    if not a.quiet:
        off = [k for k in ("write", "exec") if k not in allow]
        note = f"; {' and '.join(off)} tools are off (enable with --allow {','.join(('read',) + tuple(off))})" if off else ""
        print(f"tool kinds enabled: {', '.join(allow) or 'none'}{note}", file=sys.stderr)
        if "exec" in allow:
            print("exec tools run commands with your own rights and are not sandboxed", file=sys.stderr)
    client = _client(a)
    show = _printer(a.quiet)

    def make():
        if a.team:
            return Team(client, tb, on_event=show, trace=a.trace, lead_steps=a.steps).lead()
        return Agent(client, tb, system=system, max_steps=a.steps, on_event=show, trace=a.trace)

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
    ap.add_argument("--allow-errors", action="store_true", help="exit with status 0 even if runs ended in a model or harness error")
    _common(ap)
    a = ap.parse_args(argv)
    client = _client(a)
    tasks = make_suite(a.families.split(","), a.n, a.seed0)

    def make(tb, task):
        if a.team:
            return Team(client, tb, lead_steps=a.steps).lead()
        return Agent(client, tb, max_steps=a.steps)

    rep = run_bench(tasks, make, workers=a.workers, out_dir=a.out, model=a.model)
    rep.pop("records", None)
    rep["client_usage"] = client.stats()
    print(json.dumps(rep, indent=1))
    if not rep["complete"]:      # runs lost to the server or to the harness are not failures of the model: the pass rate is not a result
        o = rep["overall"]
        print(f"NOT COMPLETE: {o.get('run_errors', 0)} run(s) ended in a model error, {o.get('harness_errors', 0)} in a harness error",
              file=sys.stderr)
        return 0 if a.allow_errors else 2
    return 0
