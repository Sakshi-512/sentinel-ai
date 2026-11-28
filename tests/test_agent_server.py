import json
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from types import SimpleNamespace

import pytest

from sentinel.agent import NativeAgent, OfflineAnalyst, Tools, claude_tool_specs, fallback_summary, timeline_text, make_agent
from sentinel.config import Config, Clip, Site, parse_hhmm
from sentinel.evaluate import score_frame, summarise
from sentinel.models import FrameAnalysis
from sentinel.pipeline import Pipeline
from sentinel.server import make_handler
from sentinel.store import Store
from tests.helpers import FakeClient, ScriptedAnalyzer, det, scripted_picker

T = parse_hhmm


@pytest.fixture
def populated(tmp_path):
    clip = Clip("c", "x", "driveway", start=T("12:00"), time_scale=30)
    cfg = Config(Site(), [clip])
    an = ScriptedAnalyzer(lambda t: FrameAnalysis("good", "driveway", [det("vehicle", "blue", "pickup", make="Ford", model="F-150", description="blue Ford F-150 pickup")]))
    p = Pipeline(cfg, an, Store(), str(tmp_path), picker=scripted_picker([0, 1, 2], an))
    p.run_clip(clip)
    return cfg, p.store, tmp_path


# ---------- tools ----------
def test_tools_return_json_and_find_the_truck(populated):
    _, store, _ = populated
    t = Tools(store)
    rows = json.loads(t.find_objects(kind="vehicle", color="blue", vehicle_type="truck", start="12:00", end="12:59"))
    assert len(rows) == 3 and rows[0]["time"] == "12:00"
    assert json.loads(t.find_objects(vehicle_type="van")) == []
    assert json.loads(t.list_entities("vehicle"))[0]["label"] == "Blue Ford F-150 Truck"
    assert "error" in json.loads(t.get_frame(9999)) and json.loads(t.get_frame(1))["objects"]
    assert json.loads(t.site_stats())["frames"] == 3


def test_bad_time_strings_do_not_crash_tools(populated):
    _, store, _ = populated
    Tools(store).find_objects(start="banana", end="25:99")


def test_tool_specs_are_valid_for_claude(populated):
    specs = claude_tool_specs(Tools(populated[1]))
    assert {s["name"] for s in specs} >= {"find_objects", "get_alerts", "search_frames", "get_frame"}
    assert all(s["description"] and s["input_schema"]["type"] == "object" for s in specs)
    assert specs[[s["name"] for s in specs].index("get_frame")]["input_schema"]["properties"]["frame_id"]["type"] == "integer"


# ---------- native agent with a scripted model ----------
def tool_use(name, args, id="t1"):
    return [SimpleNamespace(type="tool_use", id=id, name=name, input=args)]


def text(s):
    return [SimpleNamespace(type="text", text=s)]


def test_agent_calls_tool_then_answers_and_remembers(populated):
    _, store, _ = populated
    client = FakeClient([tool_use("find_objects", {"vehicle_type": "truck"}), text("A blue Ford F-150 was seen at 12:00."), text("Yes, same truck.")])
    ag = NativeAgent(store, "m", client=client)
    assert "F-150" in ag.ask("show all truck events")
    # the tool result was fed back to the model
    sent = client.calls[1]["messages"][-1]["content"][0]
    assert sent["type"] == "tool_result" and "blue" in sent["content"]
    ag.ask("was it the same one?")                                   # follow-up: history is carried
    assert len(client.calls[2]["messages"]) >= 4


def test_agent_survives_a_bad_tool_call(populated):
    _, store, _ = populated
    client = FakeClient([tool_use("find_objects", {"nonsense": 1}), text("I could not look that up.")])
    out = NativeAgent(store, "m", client=client).ask("x")
    assert out == "I could not look that up." and "error" in client.calls[1]["messages"][-1]["content"][0]["content"]


def test_agent_gives_up_after_max_steps(populated):
    _, store, _ = populated
    client = FakeClient([tool_use("site_stats", {})] * 3)
    assert "narrower" in NativeAgent(store, "m", client=client, max_steps=3).ask("x")


def test_summary_is_one_llm_sentence_with_safe_fallback(populated):
    _, store, _ = populated
    ok = NativeAgent(store, "m", client=FakeClient([text("A blue truck visited once.")]))
    assert ok.summarize() == "A blue truck visited once."
    bad = NativeAgent(store, "m", client=FakeClient([RuntimeError("down")]))
    bad.client.messages.create = lambda **k: (_ for _ in ()).throw(RuntimeError("down"))
    assert "3 frames reviewed" in bad.summarize()


def test_timeline_text_feeds_the_summary(populated):
    assert "spotted at driveway" in timeline_text(populated[1])


# ---------- offline analyst ----------
def test_offline_analyst_answers_sample_questions(populated):
    _, store, _ = populated
    a = OfflineAnalyst(store)
    assert "F-150" in a.ask("show all truck events")
    assert "No matching" in a.ask("show all van events")
    assert "Blue Ford F-150 Truck" in a.ask("what objects were in the video?")
    assert "3 frames" in a.ask("summary")
    assert a.ask("alerts?") == "No alerts."
    assert "nothing matching" in a.ask("zzzz qqqq")


def test_make_agent_falls_back_when_langchain_missing(populated, capsys, monkeypatch):
    import sys
    monkeypatch.setitem(sys.modules, "langchain_anthropic", None)   # pretend LangChain is not installed
    ag = make_agent(populated[1], "m", backend="langchain")
    assert isinstance(ag, NativeAgent) and "LangChain not installed" in capsys.readouterr().out


# ---------- eval scoring ----------
def test_score_frame_presence_count_colour():
    a = FrameAnalysis(objects=[det("vehicle", "blue", "pickup")])
    s = score_frame({"expect": {"people": 0, "vehicles": 1, "vehicle_color": "blue", "vehicle_type": "truck"}}, a)
    assert s == {"presence_ok": True, "count_ok": True, "color_ok": True, "type_ok": True}
    s = score_frame({"expect": {"people": 1}}, a)
    assert s["presence_ok"] is False
    s = score_frame({"expect": {"people": 0, "vehicles": 0}}, FrameAnalysis())
    assert s["presence_ok"] and s["count_ok"]
    s = score_frame({"expect": {"people": 1}}, FrameAnalysis(objects=[det("person"), det("person")]))
    assert s["presence_ok"] and s["count_ok"] is False


def test_summarise_counts():
    rows = [{"score": {"presence_ok": True, "count_ok": None, "color_ok": None, "type_ok": None}},
            {"score": {"presence_ok": False, "count_ok": None, "color_ok": None, "type_ok": None}}]
    assert summarise(rows)["presence_ok"] == {"correct": 1, "total": 2}


# ---------- HTTP server ----------
@pytest.fixture
def server(populated):
    cfg, store, out = populated
    srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(store, str(out), cfg, lambda: OfflineAnalyst(store)))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()


def get(url):
    with urllib.request.urlopen(url) as r:
        return r.status, r.read(), r.headers["Content-Type"]


def post(url, obj):
    req = urllib.request.Request(url, json.dumps(obj).encode(), {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def test_dashboard_and_state(server):
    code, body, ctype = get(server + "/")
    assert code == 200 and b"Sentinel" in body and "text/html" in ctype
    st = json.loads(get(server + "/api/state")[1])
    assert st["stats"]["frames"] == 3 and st["mode"] == "offline" and st["frames"][0]["objects"][0]["kind"] == "vehicle"


def test_ask_and_summary_endpoints(server):
    code, out = post(server + "/api/ask", {"question": "show all truck events"})
    assert code == 200 and "F-150" in out["answer"]
    assert post(server + "/api/summary", {})[0] == 200


def test_bad_requests_are_rejected_cleanly(server):
    assert post(server + "/api/ask", {"question": "   "})[0] == 400
    assert post(server + "/api/ask", {})[0] == 400
    for bad in ("/nope", "/thumbs/999.jpg", "/api/frame/999"):
        with pytest.raises(urllib.error.HTTPError) as e:
            get(server + bad)
        assert e.value.code == 404


def test_thumbnail_and_path_traversal(server):
    code, body, ctype = get(server + "/thumbs/1.jpg")
    assert code == 200 and ctype == "image/jpeg" and body[:2] == b"\xff\xd8"
    with pytest.raises(urllib.error.HTTPError):
        get(server + "/thumbs/..%2f..%2fetc%2fpasswd")
    with pytest.raises(urllib.error.HTTPError):
        get(server + "/thumbs/../../etc/passwd.jpg")


def test_search_endpoint(server):
    code, body, _ = get(server + "/api/search?q=driveway")
    assert code == 200 and len(json.loads(body)) >= 1
