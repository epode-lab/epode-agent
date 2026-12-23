"""Task environments: every checker rejects the untouched workspace and accepts the reference solution; the bench runner works end to
end with a model that applies the reference solution through the tools."""
import json
import os

import pytest

from epode_agent import Agent, ScriptedModel
from epode_agent.envs import FAMILIES, make_suite, run_bench


@pytest.mark.parametrize("family", sorted(FAMILIES))
def test_checker_rejects_untouched_and_accepts_solution(family, tmp_path):
    for seed in range(8):
        t = FAMILIES[family](seed)
        root = tmp_path / f"s{seed}"
        root.mkdir()
        t.materialise(str(root))
        ok0, _ = t.check(str(root), "")
        if family != "no_tool":
            assert not ok0, f"{t.id}: untouched workspace passes"
        ans = t.solve(str(root))
        ok1, detail = t.check(str(root), ans)
        assert ok1, f"{t.id}: reference solution fails: {detail}"


def test_seeds_are_deterministic_and_varied():
    a, b = FAMILIES["config_edit"](3), FAMILIES["config_edit"](3)
    assert a.prompt == b.prompt and a.files == b.files
    assert len({FAMILIES["code_fix"](s).files[next(iter(FAMILIES["code_fix"](s).files))] for s in range(20)}) > 5
    assert len(make_suite(["doc_edit", "find_fact"], n=3)) == 6


def test_bench_with_reference_model(tmp_path):
    """A 'model' that snapshots the solved files and writes them with write_file passes every task through the real harness."""
    tasks = make_suite(n=2)

    def make(tb, task):
        import tempfile
        ref = tempfile.mkdtemp()
        task.materialise(ref)
        answer = task.solve(ref)
        writes = []
        for d, _, fs in os.walk(ref):
            for f in fs:
                p = os.path.relpath(os.path.join(d, f), ref)
                new = open(os.path.join(d, f)).read()
                if task.files.get(p) != new:
                    writes.append((p, new))
        replies = []
        for p, c in writes:
            if p in task.files:
                replies.append({"content": "", "tool_calls": [{"id": "r", "type": "function", "function": {"name": "read_file",
                                                                                                         "arguments": json.dumps({"path": p})}}]})
            replies.append({"content": "", "tool_calls": [{"id": "w", "type": "function", "function": {
                "name": "write_file", "arguments": json.dumps({"path": p, "content": c})}}]})
        replies.append(answer)
        return Agent(ScriptedModel(replies), tb, max_steps=50)
    rep = run_bench(tasks, make, workers=4, out_dir=str(tmp_path), progress=False)
    assert rep["overall"]["pass_rate"] == 100.0, [r for r in rep["records"] if not r["passed"]]
    assert rep["overall"]["harness_errors"] == 0
    rows = [json.loads(x) for x in open(tmp_path / "trajectories.jsonl")]
    assert len(rows) == len(tasks) and all(r["meta"]["passed"] for r in rows)
    assert json.load(open(tmp_path / "report.json"))["macro_pass_rate"] == 100.0


def test_reasoning_families_forbid_running_code_and_scale():
    from epode_agent.envs import FAMILIES, LONG_FAMILIES
    for fam in ("trace_exec", "logic_premises"):
        t = FAMILIES[fam](5)
        assert t.allow == ("read",)
        long_t = FAMILIES[fam + "_long"](5)
        assert sum(map(len, long_t.files.values())) > 5 * sum(map(len, t.files.values()))
        assert long_t.solve("") == t.solve("")                     # same puzzle, only more text around it
    assert FAMILIES["math_tool"](1).allow == ("read", "exec")
    assert set(LONG_FAMILIES) <= set(FAMILIES) and not set(LONG_FAMILIES) & {t.family for t in make_suite(n=1)}


def test_bench_respects_task_permissions(tmp_path):
    from epode_agent.envs import FAMILIES
    task = FAMILIES["trace_exec"](0)
    seen = {}

    def make(tb, t):
        seen["names"] = tb.names() and [s["function"]["name"] for s in tb.schemas()]
        return Agent(ScriptedModel([{"content": "", "tool_calls": [{"id": "x", "type": "function", "function": {
            "name": "run_command", "arguments": json.dumps({"command": "python main.py"})}}]}, t.solve("")]), tb)
    rep = run_bench([task], make, workers=1, progress=False)
    assert "run_command" not in seen["names"] and "python" not in seen["names"]
    assert rep["records"][0]["tool_errors"] == 1 and rep["records"][0]["passed"]


def test_logic_checker_reads_the_final_line():
    from epode_agent.envs import FAMILIES
    for seed in range(30):
        t = FAMILIES["logic_premises"](seed)
        right = t.solve("")
        people = t.meta["people"]
        reasoning = "Let me collect the facts.\n" + "\n".join(f"- note says something about {n}" for n in reversed(right.split(", "))) + "\n"
        assert t.check("", reasoning + "\n**" + right + "**")[0], t.id
        if t.meta["question"] == "order" and people > 2:
            wrong = ", ".join(reversed(right.split(", ")))
            assert not t.check("", reasoning + wrong)[0]


def test_bench_writes_an_evaluation_report(tmp_path):
    """The bench output folder holds scores.json in the evaluation-result format (one task per family), and samples.jsonl with the
    per-run marks, so that agent runs are read by the same tools as chat runs."""
    import json
    import os

    from epode_agent import Agent, ScriptedModel
    from epode_agent.client import ModelError
    from epode_agent.envs import make_suite, run_bench

    class Down:
        profile = None

        def __call__(self, messages, tools=None, **k):
            raise ModelError("HTTP 503: no server")
    tasks = make_suite(["no_tool", "config_edit"], 2, 0)
    make = lambda tb, task: Agent(Down() if task.family == "config_edit" else ScriptedModel(["(no answer)"]), tb, profile="native")  # noqa: E731
    run_bench(tasks, make, workers=2, out_dir=str(tmp_path), progress=False, model="scripted")
    rep = json.load(open(tmp_path / "scores.json"))
    assert rep["schema"] == "epode.eval.result/1" and rep["harness"]["name"] == "epode-agent" and rep["model"] == "scripted"
    assert set(rep["tasks"]) == {"agent_no_tool", "agent_config_edit"} and rep["incomplete"] == ["agent_config_edit"]
    assert rep["tasks"]["agent_config_edit"]["outcomes"]["server_error"] == 2 and rep["status"] == "incomplete"
    assert rep["result_class"] == "experimental" and sum(rep["outcomes"].values()) == 4
    rows = [json.loads(line) for line in open(tmp_path / "samples.jsonl")]
    assert len(rows) == 4 and {r["task"] for r in rows} == set(rep["tasks"]) and all(set(r) >= {"task", "i", "ok", "outcome"} for r in rows)
    specs = os.environ.get("EPODE_SPECS")
    if specs:
        import jsonschema
        schema = json.load(open(os.path.join(specs, "schemas", "eval-result-1.schema.json")))
        assert [e.message for e in jsonschema.Draft202012Validator(schema).iter_errors(rep)] == []
