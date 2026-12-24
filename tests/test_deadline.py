"""The agent's deadline bounds the run: a model request is cut to the time left (timeout and retries), no tool starts after the
deadline, and the run stops with stopped="deadline" after one short request for the answer."""
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
import requests

from epode_agent import Agent, ChatClient, Toolbox, calculator
from epode_agent.client import DeadlineExceeded


@pytest.fixture
def slow_server():
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_POST(self):
            time.sleep(3)                                             # longer than any deadline below
            self.send_response(500)
            self.end_headers()
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), H)
    httpd.daemon_threads = True
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}/v1"
    httpd.shutdown()
    httpd.server_close()


def test_client_request_and_retries_end_at_the_deadline(slow_server):
    c = ChatClient(slow_server, "m", timeout=600, retries=4)
    t0 = time.time()
    with pytest.raises((requests.RequestException, DeadlineExceeded)):
        c([{"role": "user", "content": "hi"}], deadline=time.time() + 0.5)
    assert time.time() - t0 < 2.5                                     # not 600 s x 5 attempts, not even one 3 s reply
    with pytest.raises(DeadlineExceeded):
        c([{"role": "user", "content": "hi"}], deadline=time.time() - 1)


class SlowModel:
    """Each call waits for its deadline (as a slow server would), then fails; without a deadline it answers at once."""

    def __init__(self):
        self.calls = []

    def __call__(self, messages, tools=None, deadline=None):
        self.calls.append(dict(tools=bool(tools), deadline=deadline))
        if deadline is not None and tools:
            time.sleep(max(0.0, deadline - time.time()))
            raise TimeoutError("read timed out")
        return {"content": "partial answer", "finish_reason": "stop"}


def test_agent_stops_at_the_deadline_and_asks_for_the_answer():
    m = SlowModel()
    t0 = time.time()
    r = Agent(m, Toolbox([calculator]), deadline_s=0.4).run("What is 2+2?")
    assert r.stopped == "deadline" and r.answer == "partial answer" and time.time() - t0 < 2
    assert m.calls[0]["deadline"] is not None and m.calls[-1]["tools"] is False      # the last request asks for the answer


class CallsAfterTheDeadline:
    """Returns a tool call, but only after the deadline has passed."""

    def __init__(self, delay):
        self.delay, self.n = delay, 0

    def __call__(self, messages, tools=None, deadline=None):
        self.n += 1
        if tools:
            time.sleep(self.delay)
            return {"content": "", "tool_calls": [{"id": "c", "type": "function", "function": {"name": "calculator",
                                                                                            "arguments": '{"expression": "2+2"}'}}]}
        return {"content": "stopped", "finish_reason": "stop"}


def test_no_tool_starts_after_the_deadline():
    ran = []
    tb = Toolbox([calculator])
    real = tb.call
    tb.call = lambda name, args: (ran.append(name), real(name, args))[1]
    r = Agent(CallsAfterTheDeadline(0.3), tb, deadline_s=0.1).run("What is 2+2?")
    assert r.stopped == "deadline" and ran == [] and r.calls == 0


class TwoSlowCalls:
    """One reply with two tool calls; the tools themselves take longer than the deadline."""

    def __call__(self, messages, tools=None, deadline=None):
        if tools and not any(m["role"] == "tool" for m in messages):
            return {"content": "", "tool_calls": [{"id": f"c{i}", "type": "function", "function": {"name": "slow", "arguments": "{}"}}
                                                  for i in range(2)]}
        return {"content": "done", "finish_reason": "stop"}


def test_a_tool_is_not_started_after_the_deadline_even_within_one_reply():
    from epode_agent.tools.base import Tool
    started = []

    def slow():
        started.append(time.time())
        time.sleep(0.25)
        return "ok"
    tb = Toolbox([Tool(fn=slow, name="slow", description="takes a while", params={}, kind="read")])
    t0 = time.time()
    r = Agent(TwoSlowCalls(), tb, deadline_s=0.1, max_parallel=1).run("go")
    assert len(started) == 1 and r.stopped == "deadline"                 # the second call was due after the deadline
    tool_msgs = [m for m in r.messages if m["role"] == "tool"]
    assert any("not run" in m["content"] for m in tool_msgs) and time.time() - t0 < 1.5


def test_a_reply_cut_by_the_token_limit_is_not_a_finished_answer():
    from epode_agent import ScriptedModel
    m = ScriptedModel([{"content": "partial", "finish_reason": "length"}])
    r = Agent(m, Toolbox([calculator]), max_steps=1).run("explain")
    assert r.stopped == "truncated" and not r.ok() and r.answer == "partial"
