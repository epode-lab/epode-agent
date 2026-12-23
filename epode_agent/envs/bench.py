"""Run agent tasks and report.

Each task runs in its own temporary workspace (created from the task's files, deleted afterwards unless keep=True). The report has the
pass rate per family and overall, the mean steps, tool calls, tool errors, unreadable calls and seconds, and every task's record.
Runs that ended in a model error (server unreachable or request refused) or a harness error are counted apart (run_errors,
harness_errors); with any of them the report has complete = false and `epode-agent bench` exits with status 2.
With out_dir the runs are also written as an evaluation report (scores.json, epode.eval.result/1, one task per family) with
samples.jsonl, so that `epode-eval report` and `epode-eval compare` read agent runs like chat runs.
With out_dir, every trajectory is saved as a training row (export.to_row) with the checker's verdict, so passing runs of a strong
model become supervised data and the checker doubles as an RL reward.
"""
from __future__ import annotations

import concurrent.futures as cf
import json
import os
import shutil
import tempfile
import time
import traceback
from typing import Callable, List, Optional

from ..export import to_row
from ..tools import default_toolbox
from .tasks import Task


def run_task(task: Task, make_agent: Callable, keep: bool = False, base_dir: Optional[str] = None) -> dict:
    root = tempfile.mkdtemp(prefix=task.family + "_", dir=base_dir)
    t0 = time.time()
    rec = dict(id=task.id, family=task.family, passed=False)
    try:
        task.materialise(root)
        tb = default_toolbox(root, allow=task.allow)
        agent = make_agent(tb, task)
        r = agent.run(task.prompt)
        passed, detail = task.check(root, r.answer)
        rec.update(passed=bool(passed), detail=detail, stopped=r.stopped, steps=r.steps, calls=r.calls, tool_errors=r.tool_errors,
                   format_errors=r.format_errors, seconds=round(time.time() - t0, 1), usage=r.usage, error=r.error,
                   answer=(r.answer or "")[:500])
        rec["row"] = to_row(r, tb.schemas() if getattr(agent, "send_schemas", True) else None,
                            meta=dict(task=task.id, family=task.family, passed=bool(passed)))
    except Exception as e:
        rec.update(detail=f"harness error: {type(e).__name__}: {e}", error=traceback.format_exc()[-1500:], seconds=round(time.time() - t0, 1))
    finally:
        if keep:
            rec["workspace"] = root
        else:
            shutil.rmtree(root, ignore_errors=True)
    return rec


def summarise(recs: List[dict]) -> dict:
    def agg(rs):
        n = len(rs)
        if not n:
            return {}

        def mean(k):
            return round(sum(r.get(k) or 0 for r in rs) / n, 2)
        return dict(n=n, passed=sum(r["passed"] for r in rs), pass_rate=round(100 * sum(r["passed"] for r in rs) / n, 1),
                    steps=mean("steps"), calls=mean("calls"), tool_errors=mean("tool_errors"), format_errors=mean("format_errors"),
                    seconds=mean("seconds"), harness_errors=sum(1 for r in rs if str(r.get("detail", "")).startswith("harness error")),
                    run_errors=sum(1 for r in rs if r.get("stopped") == "error"),
                    stopped={s: sum(1 for r in rs if r.get("stopped") == s) for s in sorted({r.get("stopped") for r in rs if r.get("stopped")})})
    fams = sorted({r["family"] for r in recs})
    by = {f: agg([r for r in recs if r["family"] == f]) for f in fams}
    macro = round(sum(v["pass_rate"] for v in by.values()) / len(by), 1) if by else 0.0
    overall = agg(recs)
    # complete: every run ended by the model's own doing. A run that ended in a model error (the server could not be reached or refused
    # the request) or a harness error counts as not passed, but it says nothing about the model, so the report is marked incomplete.
    complete = bool(recs) and not overall.get("run_errors") and not overall.get("harness_errors")
    return dict(complete=complete, overall=overall, macro_pass_rate=macro, by_family=by)


OUTCOMES = ("correct", "wrong", "refused", "empty", "timeout", "server_error", "scorer_error", "unscored")


def outcome(rec: dict) -> str:
    """The evaluation-result outcome of one task run: passed -> correct; ended in a model error -> server_error (no answer to judge);
    a harness error -> scorer_error; anything else -> wrong (or empty when the agent gave no answer)."""
    if rec.get("passed"):
        return "correct"
    if str(rec.get("detail", "")).startswith("harness error"):
        return "scorer_error"
    if rec.get("stopped") == "error":
        return "timeout" if "timed out" in str(rec.get("error", "")).lower() else "server_error"
    return "wrong" if (rec.get("answer") or "").strip() else "empty"


def eval_result(rep: dict, recs: List[dict], model: Optional[str] = None, args: Optional[dict] = None) -> dict:
    """The bench as an evaluation report (epode.eval.result/1 of the Epode specifications): one task per family, so that agent and
    chat results share tables and tooling (epode-eval report / compare)."""
    from .._version import __version__
    stamp = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    tasks, flat = {}, {}
    for fam, agg in rep["by_family"].items():
        rs = [r for r in recs if r["family"] == fam]
        outs = [outcome(r) for r in rs]
        counts = {k: outs.count(k) for k in OUTCOMES}
        failed = sum(counts[k] for k in ("timeout", "server_error", "scorer_error"))
        metrics = {f"agent_{fam}": agg["pass_rate"], f"agent_{fam}_n": agg["n"], f"agent_{fam}_steps": agg["steps"], f"agent_{fam}_calls": agg["calls"],
                   f"agent_{fam}_tool_errors": agg["tool_errors"]}
        tasks[f"agent_{fam}"] = dict(status="incomplete" if failed else "complete", n=agg["n"], outcomes=counts, metrics=metrics, ci95=None,
                                     problems=[f"{counts[k]} of {agg['n']} runs: {k}" for k in ("timeout", "server_error", "scorer_error") if counts[k]],
                                     seconds=round(sum(r.get("seconds") or 0 for r in rs), 1))
        flat.update(metrics)
        flat[f"agent_{fam}_status"] = tasks[f"agent_{fam}"]["status"]
    names = list(tasks)
    incomplete = [n for n in names if tasks[n]["status"] != "complete"]
    a = dict(tasks=names, limit=0, full=False, strict=True, **(args or {}))
    status = "incomplete" if incomplete else "complete"
    return dict(schema="epode.eval.result/1", harness=dict(name="epode-agent", version=__version__), model=model, backend=dict(kind="agent"),
                created=stamp, finished=stamp, args=a, status=status, result_class="official" if status == "complete" and a["strict"] and not a["limit"]
                else "experimental", incomplete=incomplete, outcomes={k: sum(t["outcomes"][k] for t in tasks.values()) for k in OUTCOMES}, tasks=tasks, **flat)


def run_bench(tasks: List[Task], make_agent: Callable, workers: int = 8, out_dir: Optional[str] = None, keep: bool = False,
              progress: bool = True, model: Optional[str] = None) -> dict:
    recs = []
    t0 = time.time()
    with cf.ThreadPoolExecutor(workers) as ex:
        futs = {ex.submit(run_task, t, make_agent, keep): t for t in tasks}
        for i, f in enumerate(cf.as_completed(futs), 1):
            recs.append(f.result())
            if progress and (i % max(1, len(tasks) // 10) == 0 or i == len(tasks)):
                done = sum(r["passed"] for r in recs)
                print(f"[bench] {i}/{len(tasks)} done, {done} passed, {time.time() - t0:.0f} s", flush=True)
    recs.sort(key=lambda r: r["id"])
    rep = summarise(recs)
    rep["seconds"] = round(time.time() - t0, 1)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, "report.json"), "w") as f:
            json.dump(rep, f, indent=1)
        with open(os.path.join(out_dir, "scores.json"), "w") as f:              # the same runs as an evaluation report
            json.dump(eval_result(rep, recs, model), f, indent=1)
        with open(os.path.join(out_dir, "samples.jsonl"), "w") as f:            # per-run marks, for epode-eval compare
            idx = {}
            for r in recs:
                t = f"agent_{r['family']}"
                i = idx[t] = idx.get(t, -1) + 1
                f.write(json.dumps({"task": t, "i": i, "id": r["id"], "ok": bool(r["passed"]), "outcome": outcome(r)}) + "\n")
        with open(os.path.join(out_dir, "tasks.jsonl"), "w") as f:
            for r in recs:
                f.write(json.dumps({k: v for k, v in r.items() if k != "row"}, ensure_ascii=False, default=str) + "\n")
        with open(os.path.join(out_dir, "trajectories.jsonl"), "w") as f:
            for r in recs:
                if "row" in r:
                    f.write(json.dumps(r["row"], ensure_ascii=False, default=str) + "\n")
    rep["records"] = [{k: v for k, v in r.items() if k != "row"} for r in recs]
    return rep
