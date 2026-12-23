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
