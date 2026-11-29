"""The analyst agent: answers questions about what the drone saw, using ONLY the index.

Layers (bottom to top):
  Tools           plain Python functions over the Store. Fully unit-tested, no AI needed.
  NativeAgent     Claude's built-in tool-calling loop (no extra packages).
  LangChainAgent  the same tools wrapped for LangChain/LangGraph, with conversation memory (checkpointer).
  OfflineAnalyst  keyword fallback so the dashboard still answers without an API key.

Context management: (1) short-term = the conversation history (follow-up questions work);
(2) long-term = the SQLite index, queried through tools instead of stuffing every frame into the prompt.
"""
import json
import re
from typing import Callable, Dict, List, Optional

from .config import parse_hhmm
from .models import hhmm
from .store import Store

SYSTEM = """You are the analyst for a drone that watches one property. Answer questions about what it saw.
Rules:
- Use the tools. Answer ONLY from tool results. If the tools return nothing, say you found nothing; never invent events.
- Quote times as HH:MM (these are the simulated clock times in the data).
- Keep answers short and specific: what, where, when. Mention uncertainty if the data says confidence was low or visibility was poor.
- Do not guess anyone's intent. Describe behaviour, not motives.
- For follow-up questions, use the conversation so far."""


def _t(x) -> Optional[float]:
    """Accept 'HH:MM' strings (what the model sends) or numbers."""
    if x is None or x == "":
        return None
    if isinstance(x, (int, float)):
        return float(x)
    m = re.match(r"^\s*(\d{1,2}):(\d{2})", str(x))
    return float(parse_hhmm(f"{int(m.group(1))}:{m.group(2)}")) if m else None


def _obj(o: Dict) -> Dict:
    return {"time": hhmm(o["t_clock"]), "zone": o["zone"], "kind": o["kind"], "what": o["description"],
            "action": o["action"], "entity_id": o["entity_id"], "confidence": o["confidence"], "frame_id": o["frame_id"]}


class Tools:
    """Everything the agent is allowed to do. Each method returns a JSON string."""

    def __init__(self, store: Store):
        self.store = store
        self.frames_seen: List[int] = []     # frames the tools returned during the current question

    def _note(self, ids):
        for i in ids:
            if i not in self.frames_seen:
                self.frames_seen.append(int(i))

    def take_frames(self) -> List[int]:
        out, self.frames_seen = self.frames_seen, []
        return out

    def search_frames(self, query: str) -> str:
        """Full-text search over frame descriptions, e.g. 'hood gate' or 'blue truck'."""
        rows = self.store.search_frames(query, 15)
        self._note(r["id"] for r in rows)
        return json.dumps([{"frame_id": r["id"], "time": hhmm(r["t_clock"]), "zone": r["zone"], "scene": r["scene"]} for r in rows])

    def find_objects(self, kind: str = "", color: str = "", vehicle_type: str = "", zone: str = "",
                     start: str = "", end: str = "") -> str:
        """List sightings. kind: person|vehicle|animal. vehicle_type: truck|car|van|suv|scooter... start/end as HH:MM."""
        rows = self.store.find_objects(kind or None, color or None, vehicle_type or None, zone or None, _t(start), _t(end))
        self._note(r["frame_id"] for r in rows[:40])
        return json.dumps([_obj(r) for r in rows[:40]] if rows else [])

    def list_entities(self, kind: str = "") -> str:
        """Distinct people/vehicles seen, with how many separate visits each made."""
        return json.dumps([{"entity_id": e["id"], "kind": e["kind"], "label": e["label"], "zone": e["zone"],
                            "first_seen": hhmm(e["first_seen"]), "last_seen": hhmm(e["last_seen"]), "visits": e["visits"]}
                           for e in self.store.entities(kind or None)])

    def get_alerts(self, severity: str = "") -> str:
        """Alerts raised so far. severity: info|warning|critical (optional)."""
        return json.dumps([{"time": hhmm(a["t_clock"]), "severity": a["severity"], "rule": a["rule"], "message": a["message"]}
                           for a in self.store.alerts(severity or None)])

    def get_events(self) -> str:
        """The activity log (arrivals and departures), in time order."""
        return json.dumps([{"time": hhmm(e["t_clock"]), "message": e["message"]} for e in self.store.events(200)])

    def get_frame(self, frame_id: int) -> str:
        """Full details of one frame: scene, visibility, telemetry, objects, what the model was unsure about."""
        f = self.store.frame(int(frame_id))
        if not f:
            return json.dumps({"error": "no such frame"})
        self._note([f["id"]])
        return json.dumps({"frame_id": f["id"], "time": hhmm(f["t_clock"]), "zone": f["zone"], "scene": f["scene"],
                           "visibility": f["visibility"], "drone": {"altitude_m": f["altitude_m"], "battery_pct": f["battery_pct"]},
                           "objects": [_obj(o) for o in f["objects"]], "uncertainties": json.loads(f["uncertainties"] or "[]")})

    def site_stats(self) -> str:
        """Counts: frames analysed, objects, entities, alerts."""
        return json.dumps(self.store.stats())

    def registry(self) -> Dict[str, Callable]:
        return {n: getattr(self, n) for n in ("search_frames", "find_objects", "list_entities", "get_alerts",
                                              "get_events", "get_frame", "site_stats")}


def _schema(fn) -> Dict:
    import inspect
    props, req = {}, []
    for name, p in inspect.signature(fn).parameters.items():
        props[name] = {"type": "integer" if p.annotation is int else "string"}
        if p.default is inspect._empty:
            req.append(name)
    return {"type": "object", "properties": props, "required": req}


def claude_tool_specs(tools: Tools) -> List[Dict]:
    return [{"name": n, "description": (f.__doc__ or "").strip(), "input_schema": _schema(f)} for n, f in tools.registry().items()]


def timeline_text(store: Store) -> str:
    ev = [f"{hhmm(e['t_clock'])} {e['message']}" for e in store.events(60)]
    al = [f"{hhmm(a['t_clock'])} ALERT {a['severity']}: {a['message']}" for a in store.alerts()]
    return "\n".join(ev + al) or "No activity recorded."


def fallback_summary(store: Store) -> str:
    s = store.stats()
    ents = store.entities()
    p = sum(1 for e in ents if e["kind"] == "person")
    v = sum(1 for e in ents if e["kind"] == "vehicle")
    return (f"{s['frames']} frames reviewed: {p} person(s) and {v} vehicle(s) seen; "
            f"{s['alerts']} alert(s), {s['critical']} critical.")


def _text_of(content) -> str:
    if isinstance(content, str):
        return content
    return "".join(b.get("text", "") if isinstance(b, dict) else getattr(b, "text", "") for b in content
                   if (b.get("type") if isinstance(b, dict) else getattr(b, "type", "")) == "text")


class NativeAgent:
    def __init__(self, store: Store, model: str, client=None, max_steps: int = 6):
        self.store, self.model, self.client, self.max_steps = store, model, client, max_steps
        self.tools = Tools(store)
        self.history: List[Dict] = []        # short-term memory: the conversation so far

    def _client(self):
        if self.client is None:
            import anthropic
            self.client = anthropic.Anthropic()
        return self.client

    def ask(self, question: str) -> str:
        self.tools.take_frames()
        self.last_frames: List[int] = []
        answer = self._ask(question)
        self.last_frames = self.tools.take_frames()
        return answer

    def _ask(self, question: str) -> str:
        self.history.append({"role": "user", "content": question})
        specs, reg = claude_tool_specs(self.tools), self.tools.registry()
        for _ in range(self.max_steps):
            r = self._client().messages.create(model=self.model, max_tokens=2000, system=SYSTEM,
                                               tools=specs, messages=self.history)
            self.history.append({"role": "assistant", "content": r.content})
            calls = [b for b in r.content if getattr(b, "type", "") == "tool_use"]
            if not calls:
                return _text_of(r.content).strip() or "I could not produce an answer."
            results = []
            for c in calls:
                try:
                    out = reg[c.name](**c.input)
                except Exception as e:           # a bad tool call must not crash the conversation
                    out = json.dumps({"error": str(e)})
                results.append({"type": "tool_result", "tool_use_id": c.id, "content": out})
            self.history.append({"role": "user", "content": results})
        return "I could not finish looking that up; please try a narrower question."

    def summarize(self) -> str:
        return _summarize(self.store, lambda p: _text_of(self._client().messages.create(
            model=self.model, max_tokens=400, messages=[{"role": "user", "content": p}]).content))


def _summarize(store: Store, llm: Callable[[str], str]) -> str:
    prompt = ("Write ONE sentence (max 40 words) summarising this security log for the property owner. "
              "Use only facts below; do not speculate.\n\n" + timeline_text(store))
    try:
        s = llm(prompt).strip()
        return s or fallback_summary(store)
    except Exception:
        return fallback_summary(store)


class LangChainAgent:
    """Same tools, wrapped for LangChain/LangGraph. Memory = a checkpointer keyed by thread_id."""

    def __init__(self, store: Store, model: str, thread_id: str = "analyst"):
        from langchain_anthropic import ChatAnthropic
        from langchain_core.tools import StructuredTool
        try:
            from langgraph.checkpoint.memory import InMemorySaver
        except ImportError:                       # older langgraph
            from langgraph.checkpoint.memory import MemorySaver as InMemorySaver
        self.store, self.thread_id = store, thread_id
        self.llm = ChatAnthropic(model=model, max_tokens=2000)
        self.tools = Tools(store)
        self.last_frames: List[int] = []
        tools = [StructuredTool.from_function(f, name=n, description=(f.__doc__ or "").strip())
                 for n, f in self.tools.registry().items()]
        try:
            from langchain.agents import create_agent
            self.agent = create_agent(self.llm, tools, system_prompt=SYSTEM, checkpointer=InMemorySaver())
        except ImportError:
            from langgraph.prebuilt import create_react_agent
            self.agent = create_react_agent(self.llm, tools, prompt=SYSTEM, checkpointer=InMemorySaver())

    def ask(self, question: str) -> str:
        self.tools.take_frames()
        r = self.agent.invoke({"messages": [{"role": "user", "content": question}]},
                              config={"configurable": {"thread_id": self.thread_id}})
        self.last_frames = self.tools.take_frames()
        return _text_of(r["messages"][-1].content).strip() or "I could not produce an answer."

    def summarize(self) -> str:
        return _summarize(self.store, lambda p: _text_of(self.llm.invoke(p).content))


class OfflineAnalyst:
    """No AI, no key: keyword answers straight from the index. Used when the key is missing."""

    def __init__(self, store: Store):
        self.store, self.tools = store, Tools(store)
        self.last_frames: List[int] = []

    def summarize(self) -> str:
        return fallback_summary(self.store)

    def ask(self, question: str) -> str:
        self.last_frames = []
        return self._ask(question)

    def _ask(self, question: str) -> str:
        q = question.lower()
        if re.search(r"\b(summary|summari[sz]e|overview)\b", q):
            return self.summarize()
        if "alert" in q:
            rows = self.store.alerts()
            return "\n".join(f"[{a['severity'].upper()}] {hhmm(a['t_clock'])} {a['message']}" for a in rows) or "No alerts."
        if re.search(r"what objects|which objects|who|what was seen", q):
            ents = self.store.entities()
            return "; ".join(f"{e['label']} ({e['visits']} visit(s))" for e in ents) or "Nothing seen."
        kind = "vehicle" if re.search(r"truck|car|van|vehicle|suv", q) else "person" if re.search(r"person|people|man|woman|someone", q) else None
        vt = next((w for w in ("truck", "car", "van", "suv", "scooter") if w in q), None)
        color = next((w for w in ("blue", "red", "white", "black", "green", "orange", "silver", "gray") if w in q), None)
        times = re.findall(r"\b\d{1,2}:\d{2}\b", q)
        if kind or vt or color or times:
            rows = self.store.find_objects(kind, color, vt, None, _t(times[0]) if times else None, _t(times[1]) if len(times) > 1 else None)
            self.last_frames = list(dict.fromkeys(r["frame_id"] for r in rows[:30]))
            return "\n".join(f"{hhmm(o['t_clock'])} {o['description']} ({o['action']}) at {o['zone']}" for o in rows[:30]) or "No matching events."
        hits = self.store.search_frames(question)
        self.last_frames = [h["id"] for h in hits]
        return "\n".join(f"{hhmm(h['t_clock'])} [{h['zone']}] {h['scene']}" for h in hits) or "I found nothing matching that."


def make_agent(store: Store, model: str, backend: str = "langchain"):
    if backend == "langchain":
        try:
            return LangChainAgent(store, model)
        except ImportError as e:
            print(f"(LangChain not installed: {e}; using the native tool-calling agent)")
    return NativeAgent(store, model)
