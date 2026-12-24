"""The agent loop, multi-agent delegation, export, and the CLI, with scripted models (no server)."""
import json
import threading
import time

import pytest

from epode_agent import (
    Agent,
    ContextOverflow,
    ScriptedModel,
    Team,
    Toolbox,
    calculator,
    default_toolbox,
    estimate_tokens,
    parse_calls,
    strip_calls,
    to_row,
    tool,
)
from epode_agent.client import PROFILES, Profile

FULL = ("read", "write", "exec")


def tc(name, args, cid="c1"):
    return {"id": cid, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}


def calls(*items):
    return {"role": "assistant", "content": "", "tool_calls": [tc(n, a, f"c{i}") for i, (n, a) in enumerate(items)]}


def test_tool_then_answer():
    m = ScriptedModel([calls(("calculator", {"expression": "17*23"})), "17*23 = 391."])
    r = Agent(m, Toolbox([calculator])).run("What is 17*23?")
    assert r.answer == "17*23 = 391." and r.calls == 1 and r.stopped == "answer" and r.tool_errors == 0
    assert [x["content"] for x in r.messages if x["role"] == "tool"] == ["391"]
    assert m.seen[0][1][0]["function"]["name"] == "calculator"
    assert m.seen[0][0][0]["role"] == "system"


def test_text_calls_fences_and_unclosed():
    msg = {"content": 'Let me compute.\n<tool_call>\n{"name": "calculator", "arguments": {"expression": "2**10"}}\n</tool_call>'}
    c, p = parse_calls(msg)
    assert len(c) == 1 and c[0][1] == "calculator" and c[0][2] == {"expression": "2**10"} and p is None
    assert strip_calls(msg["content"]) == "Let me compute."
    c, _ = parse_calls({"content": '<tool_call>```json\n{"name": "a", "arguments": {}}\n```</tool_call>'})
    assert c[0][1] == "a"
    c, _ = parse_calls({"content": 'x <tool_call>{"name": "a", "arguments": {"k": 1}}'})
    assert c[0][2] == {"k": 1}
    c, _ = parse_calls({"content": '<tool_call>{"name": "a", "arguments": {"k": 1},}</tool_call>'})
    assert c[0][2] == {"k": 1}
    assert strip_calls("<think>hmm</think>Answer") == "Answer"


def test_unreadable_call_gets_format_help():
    m = ScriptedModel(["<tool_call>{not json</tool_call>", calls(("calculator", {"expression": "1+1"})), "2"])
    r = Agent(m, Toolbox([calculator])).run("1+1?")
    assert r.answer == "2" and r.format_errors == 1
    assert "could not be read" in m.seen[1][0][-1]["content"]


def test_parallel_calls_run_concurrently():
    seen = []

    @tool("slow", x=("integer", "x"))
    def slow(x):
        seen.append(threading.get_ident())
        time.sleep(0.3)
        return str(x)
    m = ScriptedModel([calls(*[("slow", {"x": i}) for i in range(4)]), "done"])
    t0 = time.time()
    r = Agent(m, Toolbox([slow]), max_parallel=4).run("go")
    assert time.time() - t0 < 1.0 and len(set(seen)) > 1
    assert [x["content"] for x in r.messages if x["role"] == "tool"] == ["0", "1", "2", "3"]   # results keep the call order


def test_repeat_detection():
    m = ScriptedModel([calls(("calculator", {"expression": "1+1"}))] * 4 + ["2"])
    r = Agent(m, Toolbox([calculator]), max_repeat=3).run("1+1?")
    outs = [x["content"] for x in r.messages if x["role"] == "tool"]
    assert outs[:3] == ["2", "2", "2"] and "already made this exact call" in outs[3]


def test_step_limit_asks_for_final_answer():
    m = ScriptedModel([calls(("calculator", {"expression": "1+1"}))] * 3 + ["final: 2"])
    r = Agent(m, Toolbox([calculator]), max_steps=3, max_repeat=10).run("1+1?")
    assert r.stopped == "step_limit" and r.answer == "final: 2" and r.calls == 3
    assert m.seen[-1][1] is None


def test_length_cut_reply_is_continued():
    m = ScriptedModel([{"content": "partial", "finish_reason": "length"}, "complete"])
    r = Agent(m, Toolbox([calculator])).run("x")
    assert r.answer == "complete" and r.format_errors == 1


def test_code_blocks_and_profiles():
    m = ScriptedModel([{"content": "I will compute.\n```python\nprint(6 * 7)\n```"}, "The answer is 42."], profile="odyssey-r003")
    r = Agent(m, default_toolbox(allow=FULL)).run("6*7?")
    assert r.answer == "The answer is 42." and r.calls == 1
    assert m.seen[0][1] is None and m.seen[0][0][0]["role"] == "user" and "```python" in m.seen[0][0][0]["content"]
    m2 = ScriptedModel([{"content": "```python\nprint(1)\n```"}])
    r2 = Agent(m2, default_toolbox(allow=FULL), run_code_blocks=False).run("x")
    assert r2.calls == 0 and r2.stopped == "answer"


def test_system_in_user_profile():
    m = ScriptedModel(["ok"], profile=Profile("p", system_role="user"))
    Agent(m, Toolbox([calculator]), system="SYS").run("task")
    assert m.seen[0][0] == [{"role": "user", "content": "SYS\n\ntask"}]


def test_context_fitting_keeps_task_and_valid_order():
    @tool("blob", i=("integer", "i"))
    def blob(i):
        return "z" * 6000
    prof = Profile("small", context_tokens=6000, max_tokens=500)
    m = ScriptedModel([calls(("blob", {"i": i})) for i in range(12)] + ["done"], profile=prof)
    r = Agent(m, Toolbox([blob]), max_repeat=99, max_steps=20).run("THE TASK")
    assert r.answer == "done" and r.steps == 13
    last = m.seen[-1][0]
    assert last[1]["content"] == "THE TASK" and estimate_tokens(last) <= 6000
    for i, x in enumerate(last):                          # every tool message follows its assistant call
        if x["role"] == "tool":
            assert last[i - 1]["role"] in ("assistant", "tool")
    assert len(r.messages) > len(last)                    # the full record is kept


def test_server_overflow_retries_smaller():
    class Overflowing(ScriptedModel):
        n = 0

        def __call__(self, messages, tools=None, **k):
            self.n += 1
            if self.n == 1:
                raise ContextOverflow("too long")
            return super().__call__(messages, tools)
    r = Agent(Overflowing(["fine"]), Toolbox([calculator])).run("x")
    assert r.answer == "fine"


def test_model_errors_end_run_with_record():
    class Broken:
        profile = PROFILES["native"]

        def __call__(self, *a, **k):
            raise RuntimeError("server down")
    r = Agent(Broken(), Toolbox([calculator])).run("x")
    assert r.stopped == "error" and "server down" in r.error and r.messages[-1]["content"] == "x"


def test_events_and_trace(tmp_path):
    evs = []
    m = ScriptedModel([calls(("calculator", {"expression": "2+2"})), "4"])
    Agent(m, Toolbox([calculator]), on_event=lambda a, e: evs.append(e.type), trace=str(tmp_path / "t.jsonl")).run("2+2")
    assert evs == ["reply", "call", "result", "reply", "answer"]
    lines = [json.loads(x) for x in open(tmp_path / "t.jsonl")]
    assert [x["type"] for x in lines] == evs


def test_changed_files_and_export(tmp_path):
    tb = default_toolbox(str(tmp_path), allow=FULL)
    m = ScriptedModel([calls(("write_file", {"path": "a.txt", "content": "hi\n"})), "wrote it"])
    r = Agent(m, tb).run("write a.txt")
    assert r.changed_files == ["a.txt"]
    row = to_row(r, tb.schemas(), meta={"passed": True})
    roles = [x["role"] for x in row["messages"]]
    assert roles == ["system", "user", "assistant", "tool", "assistant"] and row["meta"]["passed"] and row["tools"]
    assert "finish_reason" not in json.dumps(row)


def test_team_delegates_in_parallel(tmp_path):
    tb = default_toolbox(str(tmp_path), allow=FULL)

    class Router:
        """Lead: two delegate calls, then an answer. Workers: write their file, then report."""
        profile = PROFILES["native"]
        lock = threading.Lock()
        lead_turns = 0

        def __call__(self, messages, tools=None, **k):
            sys = messages[0]["content"]
            if "You lead a team" in sys:
                with self.lock:
                    self.lead_turns += 1
                    t = self.lead_turns
                if t == 1:
                    assert any(s["function"]["name"] == "delegate" for s in tools)
                    return calls(("delegate", {"task": "write a.txt", "role": "w1"}), ("delegate", {"task": "write b.txt", "role": "w2"}))
                return {"content": "both done"}
            assert not any(s["function"]["name"] == "delegate" for s in tools)    # workers cannot delegate
            task = messages[1]["content"]
            if messages[-1]["role"] == "user":
                fn = "a.txt" if "a.txt" in task else "b.txt"
                time.sleep(0.2)
                return calls((("write_file"), {"path": fn, "content": fn + "\n"}))
            return {"content": f"wrote {task.split()[-1]}"}
    team = Team(Router(), tb)
    t0 = time.time()
    r = team.run("write both files")
    assert r.answer == "both done" and (tmp_path / "a.txt").exists() and (tmp_path / "b.txt").exists()
    reports = [x["content"] for x in r.messages if x["role"] == "tool"]
    assert all("files changed:" in x for x in reports) and time.time() - t0 < 1.5 and len(team.workers) == 2


def test_cli_one_shot(tmp_path, monkeypatch, capsys):
    from epode_agent import cli
    m = ScriptedModel([calls(("write_file", {"path": "n.txt", "content": "x\n"})), "done"])
    monkeypatch.setattr(cli, "_client", lambda a: m)
    rc = cli.main(["write n.txt", "--workspace", str(tmp_path), "--allow", "read,write", "--diff", "--quiet"])
    out = capsys.readouterr().out
    assert rc == 0 and "done" in out and "+x" in out and (tmp_path / "n.txt").read_text() == "x\n"


def test_epode_profile_offers_compact_core_tools(tmp_path):
    m = ScriptedModel(["ok"], profile="epode")
    Agent(m, default_toolbox(str(tmp_path), allow=FULL)).run("x")
    tools = m.seen[0][1]
    names = [t["function"]["name"] for t in tools]
    assert names == ["read_file", "list_files", "grep", "write_file", "edit_file", "run_command", "python"]
    assert len(json.dumps(tools)) < 3200 and all("default" not in json.dumps(t) for t in tools)
    full = default_toolbox(str(tmp_path), allow=FULL).schemas()
    assert len(json.dumps(full)) > 2 * len(json.dumps(tools))


def test_invented_tool_response_is_not_an_answer():
    m = ScriptedModel(['<tool_response>{"status": "success"}</tool_response>', calls(("calculator", {"expression": "3*3"})), "9"])
    r = Agent(m, Toolbox([calculator])).run("3*3?")
    assert r.answer == "9" and r.format_errors == 1 and "Do not write <tool_response>" in m.seen[1][0][-1]["content"]


# ------------------------------------------------------------------ permissions by default, version
def test_cli_is_read_only_unless_allowed(tmp_path, monkeypatch, capsys):
    """Without --allow the agent cannot write or run anything: the model is not even offered those tools, and a call is refused."""
    from epode_agent import cli
    (tmp_path / "keep.txt").write_text("original\n")
    script = [calls(("write_file", {"path": "n.txt", "content": "x\n"}), ("run_command", {"command": "touch made_by_shell"}),
                    ("python", {"code": "open('made_by_python', 'w').write('x')"})), "could not do it"]
    m = ScriptedModel(script)
    monkeypatch.setattr(cli, "_client", lambda a: m)
    rc = cli.main(["write n.txt", "--workspace", str(tmp_path)])
    err = capsys.readouterr().err
    assert rc == 0 and sorted(p.name for p in tmp_path.iterdir()) == ["keep.txt"]
    offered = {t["function"]["name"] for t in m.seen[0][1]}
    assert not offered & {"write_file", "edit_file", "delete_file", "run_command", "python"} and "read_file" in offered
    results = [x["content"] for x in m.seen[1][0] if x["role"] == "tool"]
    assert len(results) == 3 and all("permission denied" in r for r in results)
    assert "write and exec tools are off" in err and "--allow read,write,exec" in err
    # exec named explicitly: the commands run, and the user is told they are not sandboxed
    m2 = ScriptedModel([calls(("run_command", {"command": "touch made_by_shell"})), "done"])
    monkeypatch.setattr(cli, "_client", lambda a: m2)
    assert cli.main(["x", "--workspace", str(tmp_path), "--allow", "read,exec"]) == 0 and (tmp_path / "made_by_shell").exists()
    assert "not sandboxed" in capsys.readouterr().err


def test_cli_rejects_unknown_kinds(tmp_path):
    import pytest

    from epode_agent import cli
    with pytest.raises(SystemExit) as e:
        cli.main(["x", "--workspace", str(tmp_path), "--allow", "read,everything"])
    assert e.value.code == 2


def test_version_has_one_source():
    import os
    import re

    import epode_agent
    from epode_agent import _version
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    text = open(os.path.join(root, "pyproject.toml")).read()
    assert epode_agent.__version__ == _version.__version__ and re.fullmatch(r"\d+\.\d+\.\d+", epode_agent.__version__)
    assert 'dynamic = ["version"]' in text and "epode_agent._version.__version__" in text
    assert not re.search(r'(?m)^version\s*=\s*"', text)                 # no second copy of the number to forget
    try:
        from importlib.metadata import PackageNotFoundError, version
        assert version("epode-agent") == epode_agent.__version__         # the installed metadata agrees (when installed)
    except PackageNotFoundError:
        pass


def test_bench_reports_runs_lost_to_the_server(tmp_path):
    from epode_agent.client import ModelError
    from epode_agent.envs import make_suite, run_bench

    class Down:
        profile = PROFILES["native"]

        def __call__(self, messages, tools=None, **k):
            raise ModelError("HTTP 503: no server")
    tasks = make_suite(["no_tool"], 2, 0)
    rep = run_bench(tasks, lambda tb, task: Agent(Down(), tb), workers=2, progress=False)
    assert rep["complete"] is False and rep["overall"]["run_errors"] == 2 and rep["overall"]["passed"] == 0
    ok = run_bench(tasks, lambda tb, task: Agent(ScriptedModel(["(no answer)"]), tb), workers=2, progress=False)
    assert ok["complete"] is True and ok["overall"]["run_errors"] == 0


def test_cli_tools_subset_and_system_prompt(tmp_path, monkeypatch, capsys):
    """--tools keeps only the named tools (an unknown or disabled one is an error); --system replaces the system prompt, also
    from a file with @FILE."""
    from epode_agent import cli
    m = ScriptedModel([calls(("calculator", {"expression": "23*47"})), "1081"])
    monkeypatch.setattr(cli, "_client", lambda a: m)
    (tmp_path / "sys.txt").write_text("Use the calculator.")
    rc = cli.main(["What is 23*47?", "--tools", "calculator", "--system", "@" + str(tmp_path / "sys.txt"), "--quiet"])
    assert rc == 0 and "1081" in capsys.readouterr().out
    messages, tools = m.seen[0][0], m.seen[0][1]
    assert [t["function"]["name"] for t in tools] == ["calculator"]
    assert messages[0] == {"role": "system", "content": "Use the calculator."}
    with pytest.raises(SystemExit):
        cli.main(["x", "--tools", "write_file", "--quiet"])                # a write tool is not enabled without --allow write
