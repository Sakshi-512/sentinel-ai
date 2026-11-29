"""Command line:  python -m sentinel run | ask "question" | summary | serve | eval | stats"""
import argparse
import os
import sys

from .config import load_config
from .models import hhmm
from .store import Store


def _need_key():
    if not os.environ.get("ANTHROPIC_API_KEY"):
        sys.exit("ANTHROPIC_API_KEY is not set. In Terminal:  export ANTHROPIC_API_KEY=\"your-key\"")


def cmd_run(a):
    from .analyzer import ClaudeAnalyzer
    from .pipeline import Pipeline
    _need_key()
    cfg = load_config(a.config)
    store = Store(a.db)
    if a.fresh:
        store.clear()
    an = ClaudeAnalyzer(cfg.site.model, cache_dir=os.path.join(a.out, "cache"))
    pipe = Pipeline(cfg, an, store, a.out, on_alert=lambda al: print("  ALERT ", al, flush=True),
                    on_log=lambda m: print("  log   ", m, flush=True), live=a.live)
    if a.live:
        print("Live mode: real-time playback / stream; the newest frame is always the one judged, stale frames are skipped.")
    print(f"Processing {len(cfg.clips)} clip(s)...")
    n = pipe.run_all()
    u = an.usage_summary()
    print(f"\nDone: {n} frames analysed. {store.stats()['alerts']} alert(s).")
    if a.live and pipe.live_stats:
        ls = pipe.live_stats
        print(f"Live: {ls.get('frames_read', 0)} frames arrived, {ls.get('frames_looked_at', 0)} looked at, {n} sent to the model.")
    print(f"Claude usage: {u['api_calls']} calls, {u['cache_hits']} cache hits, {u['input_tokens']} in / {u['output_tokens']} out tokens, {u['failures']} failed parses.")


def cmd_ask(a):
    from .agent import make_agent
    _need_key()
    cfg = load_config(a.config)
    agent = make_agent(Store(a.db), cfg.site.model, backend=a.backend)
    print(agent.ask(a.question))


def cmd_summary(a):
    from .agent import make_agent
    _need_key()
    cfg = load_config(a.config)
    print(make_agent(Store(a.db), cfg.site.model, backend=a.backend).summarize())


def cmd_serve(a):
    from .server import serve
    serve(a.db, a.out, a.config, a.port, a.backend, a.host)


def cmd_eval(a):
    from .evaluate import run_eval
    _need_key()
    run_eval(a.truth, a.config, a.out)


def cmd_prune(a):
    store = Store(a.db)
    n = store.prune(a.days * 86400, a.out)
    print(f"Deleted {n} frame(s) older than {a.days} day(s), with their thumbnails. Alerts and the activity log are kept.")


def cmd_stats(a):
    s = Store(a.db)
    print(s.stats())
    for al in s.alerts():
        print(f"[{al['severity'].upper():8}] {hhmm(al['t_clock'])} {al['message']}")


def main(argv=None):
    p = argparse.ArgumentParser(prog="sentinel")
    p.add_argument("--config", default="cameras.toml")
    p.add_argument("--out", default="out")
    p.add_argument("--db", default="out/sentinel.db")
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="analyse the clips in cameras.toml")
    r.add_argument("--fresh", action="store_true", help="clear the index first")
    r.add_argument("--live", action="store_true", help="play clips in real time like a live feed (stream URLs are always live)")
    r.set_defaults(fn=cmd_run)
    for name, fn in (("ask", cmd_ask), ("summary", cmd_summary)):
        s = sub.add_parser(name)
        s.add_argument("--backend", choices=["langchain", "native"], default="langchain")
        if name == "ask":
            s.add_argument("question")
        s.set_defaults(fn=fn)
    s = sub.add_parser("serve", help="open the dashboard")
    s.add_argument("--port", type=int, default=int(os.environ.get("PORT", 8000)))
    s.add_argument("--host", default="127.0.0.1", help="0.0.0.0 to accept outside connections (deployment); turns on AI usage limits")
    s.add_argument("--backend", choices=["langchain", "native"], default="langchain")
    s.set_defaults(fn=cmd_serve)
    e = sub.add_parser("eval", help="score the model against hand-labelled frames")
    e.add_argument("--truth", default="eval/ground_truth.json")
    e.set_defaults(fn=cmd_eval)
    pr = sub.add_parser("prune", help="retention: delete frames and thumbnails older than N days")
    pr.add_argument("--days", type=float, default=7)
    pr.set_defaults(fn=cmd_prune)
    sub.add_parser("stats").set_defaults(fn=cmd_stats)
    a = p.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    a.fn(a)


if __name__ == "__main__":
    main()
