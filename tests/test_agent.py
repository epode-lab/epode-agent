"""CPU tests of the agent loop and the tools, with a scripted model (no server)."""
import json

import pytest

from epode_agent import Agent, Toolbox, calculator, default_toolbox, make_files, make_python, parse_calls, strip_calls


class Scripted:
    """Returns the given replies in order and records what it was sent."""

    def __init__(self, replies):
        self.replies, self.seen = list(replies), []

    def __call__(self, messages, tools=None):
        self.seen.append((json.loads(json.dumps(messages)), tools))
        return self.replies.pop(0)


def call(name, args):
    return {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}]}


def test_loop_runs_tool_then_answers():
    m = Scripted([call("calculator", {"expression": "17*23"}), {"role": "assistant", "content": "17*23 = 391."}])
    r = Agent(m, Toolbox([calculator])).run("What is 17*23?")
    assert r["answer"] == "17*23 = 391." and r["calls"] == 1 and r["stopped"] == "answer"
    tool_msgs = [x for x in r["messages"] if x["role"] == "tool"]
    assert tool_msgs[0]["content"] == "391"
    assert m.seen[0][1][0]["function"]["name"] == "calculator"     # the tool schema went to the model


def test_text_tool_calls_are_parsed():
    msg = {"role": "assistant", "content": 'Let me compute.\n<tool_call>\n{"name": "calculator", "arguments": {"expression": "2**10"}}\n</tool_call>'}
    calls = parse_calls(msg)
    assert len(calls) == 1 and calls[0][1] == "calculator" and calls[0][2] == {"expression": "2**10"}
    assert strip_calls(msg["content"]) == "Let me compute."


def test_step_limit_forces_final_answer():
    m = Scripted([call("calculator", {"expression": "1+1"})] * 3 + [{"role": "assistant", "content": "2"}])
    r = Agent(m, Toolbox([calculator]), max_steps=3).run("1+1?")
    assert r["stopped"] == "step_limit" and r["answer"] == "2" and r["calls"] == 3
    assert m.seen[-1][1] is None                                   # the last request has no tools


def test_tool_errors_go_back_as_text():
    tb = Toolbox([calculator])
    assert tb.call("nope", {}).startswith("error: unknown tool")
    assert tb.call("calculator", "{bad json").startswith("error: arguments are not valid JSON")
    assert tb.call("calculator", {}).startswith("error: missing argument")
    assert tb.call("calculator", {"expression": "__import__('os')"}).startswith("error:")


@pytest.mark.parametrize("expr,want", [("(17 * 23) / 4", "97.75"), ("2^10", "1024"), ("sqrt(16) + pi - pi", "4"), ("7 // 2", "3")])
def test_calculator(expr, want):
    assert Toolbox([calculator]).call("calculator", {"expression": expr}) == want


def test_python_tool_runs_and_times_out():
    tb = Toolbox([make_python(timeout=2)])
    assert tb.call("python", {"code": "print(sum(range(101)))"}) == "5050"
    assert "timed out" in tb.call("python", {"code": "while True: pass"})
    assert "exit code 1" in tb.call("python", {"code": "raise ValueError('x')"})


def test_file_tools_stay_inside_workspace(tmp_path):
    (tmp_path / "notes.txt").write_text("Odyssey has 80 routed experts per layer.\nOther line.\n")
    tb = Toolbox(make_files(str(tmp_path)))
    assert "notes.txt" in tb.call("list_files", {"folder": "."})
    assert "80 routed experts" in tb.call("read_file", {"path": "notes.txt"})
    assert "notes.txt" in tb.call("search_files", {"query": "routed experts"})
    assert "outside the workspace" in tb.call("read_file", {"path": "../../etc/passwd"})


def test_default_toolbox_names(tmp_path):
    names = [s["function"]["name"] for s in default_toolbox(str(tmp_path)).schemas()]
    assert names == ["python", "calculator", "list_files", "read_file", "search_files"]


def test_code_block_in_text_runs_once():
    code = {"role": "assistant", "content": "I will compute it.\n```python\nprint(6 * 7)\n```"}
    m = Scripted([code, {"role": "assistant", "content": "The answer is 42."}])
    r = Agent(m, default_toolbox()).run("6*7?")
    assert r["answer"] == "The answer is 42." and r["calls"] == 1
    assert [x["content"] for x in r["messages"] if x["role"] == "tool"] == ["42"]


def test_code_blocks_off():
    m = Scripted([{"role": "assistant", "content": "```python\nprint(1)\n```"}])
    r = Agent(m, default_toolbox(), run_code_blocks=False).run("x")
    assert r["calls"] == 0 and r["stopped"] == "answer"


def test_no_schemas_mode_sends_no_tools():
    m = Scripted([{"role": "assistant", "content": "```python\nprint(2 + 2)\n```"}, {"role": "assistant", "content": "4"}])
    r = Agent(m, default_toolbox(), send_schemas=False).run("2+2?")
    assert r["answer"] == "4" and all(tools is None for _, tools in m.seen)
