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
