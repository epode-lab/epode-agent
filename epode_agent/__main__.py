"""python -m epode_agent "TASK" [--url URL] [--model NAME] [--workspace DIR] [--steps N] [--trace]"""
import argparse
import json

from .agent import Agent, ChatClient
from .tools import default_toolbox


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("task")
    ap.add_argument("--url", default="http://127.0.0.1:8401/v1")
    ap.add_argument("--model", default="odyssey-chat")
    ap.add_argument("--workspace", default=None, help="folder the file tools may read (read-only)")
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--trace", action="store_true", help="print every message")
    a = ap.parse_args()
    r = Agent(ChatClient(a.url, a.model), default_toolbox(a.workspace), max_steps=a.steps).run(a.task)
    if a.trace:
        for m in r["messages"]:
            print(json.dumps(m, ensure_ascii=False))
    print(r["answer"])


if __name__ == "__main__":
    main()
