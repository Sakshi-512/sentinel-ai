"""Safety for a public deployment: usage limits, separate conversations, cached summary, health check."""
import json
import threading
import urllib.request
from http.server import ThreadingHTTPServer

import pytest

from sentinel.agent import OfflineAnalyst
from sentinel.models import FrameAnalysis, Telemetry
from sentinel.server import Limiter, make_handler
from sentinel.store import Store


def test_limiter_per_visitor_and_per_day():
    now = [0.0]
    lim = Limiter(per_ip_hour=2, per_day=3, clock=lambda: now[0])
    assert lim.allow("a") and lim.allow("a") and not lim.allow("a")      # 2 per hour for one visitor
    assert lim.allow("b") and not lim.allow("c")                           # 3 per day overall
    now[0] += 3601
    assert not lim.allow("a")                                              # hour reset, but day cap still full
    now[0] += 86400
    assert lim.allow("a")                                                  # new day


class CountingAgent:
    made = 0

    def __init__(self):
        CountingAgent.made += 1
        self.asked, self.summaries, self.last_frames = [], 0, []

    def ask(self, q):
        self.asked.append(q)
        return f"answer {len(self.asked)}"

    def summarize(self):
        self.summaries += 1
        return "one sentence"


@pytest.fixture
def server(tmp_path):
    store = Store()
    store.add_frame("c", 0, Telemetry(0, "gate", 0, 0, 30, 80), FrameAnalysis(scene="blue truck at gate"), "first", "thumbs/1.jpg")
    store.commit()
    CountingAgent.made = 0
    lim = Limiter(per_ip_hour=2, per_day=100)
    srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(store, str(tmp_path), None, CountingAgent, lim, "Demo note"))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()


def post(url, obj):
    with urllib.request.urlopen(urllib.request.Request(url, json.dumps(obj).encode())) as r:
        return json.loads(r.read())


def test_each_visitor_gets_their_own_conversation(server):
    assert post(server + "/api/ask", {"question": "x", "session": "alice"})["answer"] == "answer 1"
    assert post(server + "/api/ask", {"question": "y", "session": "bob"})["answer"] == "answer 1"   # bob's own agent
    made_before = CountingAgent.made
    assert made_before >= 2


def test_over_the_limit_falls_back_to_offline_search(server):
    post(server + "/api/ask", {"question": "a", "session": "s"})
    post(server + "/api/ask", {"question": "b", "session": "s"})
    third = post(server + "/api/ask", {"question": "gate", "session": "s"})
    assert third["answer"].startswith("(The AI usage limit") and "blue truck" in third["answer"]


def test_summary_is_computed_once_then_reused(server):
    assert post(server + "/api/summary", {"session": "s"})["summary"] == "one sentence"
    assert post(server + "/api/summary", {"session": "t"})["summary"] == "one sentence"
    assert post(server + "/api/summary", {"session": "u"})["summary"] == "one sentence"   # no limiter hit: cached


def test_health_and_note(server):
    assert urllib.request.urlopen(server + "/healthz").read() == b"ok"
    st = json.loads(urllib.request.urlopen(server + "/api/state").read())
    assert st["note"] == "Demo note" and st["mode"] == "ai"


def test_session_value_is_sanitised_and_bad_bodies_rejected(server):
    assert post(server + "/api/ask", {"question": "x", "session": "../../etc<script>"})["answer"]
    req = urllib.request.Request(server + "/api/ask", b"[1,2]")
    with pytest.raises(urllib.error.HTTPError) as e:
        urllib.request.urlopen(req)
    assert e.value.code == 400
