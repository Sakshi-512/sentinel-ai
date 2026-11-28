"""Score the vision model against frames YOU labelled by eye.

eval/ground_truth.json lists, for each frame you checked: the clip, the second, and what is really there.
We run the same analyzer the product uses and compare. Results are written to out/eval_results.md for the report.
"""
import json
import os
from pathlib import Path
from typing import Dict, List

import cv2

from .analyzer import ClaudeAnalyzer


def frame_at(path: str, second: float):
    cap = cv2.VideoCapture(path)
    cap.set(cv2.CAP_PROP_POS_MSEC, second * 1000)
    ok, f = cap.read()
    cap.release()
    return f if ok else None


def score_frame(truth: Dict, analysis) -> Dict:
    """Pure function (unit-tested): compare one analysis to one label."""
    kinds = [o.kind for o in analysis.objects if o.kind != "other"]
    exp = truth.get("expect", {})
    res = {"presence_ok": None, "count_ok": None, "color_ok": None, "type_ok": None}
    want_people, want_veh = exp.get("people"), exp.get("vehicles")
    if want_people is not None or want_veh is not None:
        res["presence_ok"] = True
        if want_people is not None and (kinds.count("person") > 0) != (want_people > 0):
            res["presence_ok"] = False
        if want_veh is not None and (kinds.count("vehicle") > 0) != (want_veh > 0):
            res["presence_ok"] = False
        res["count_ok"] = (want_people is None or kinds.count("person") == want_people) and \
                          (want_veh is None or kinds.count("vehicle") == want_veh)
    veh = [o for o in analysis.objects if o.kind == "vehicle"]
    if exp.get("vehicle_color") and veh:
        res["color_ok"] = veh[0].color == exp["vehicle_color"]
    if exp.get("vehicle_type") and veh:
        res["type_ok"] = veh[0].vtype == exp["vehicle_type"]
    return res


def summarise(rows: List[Dict]) -> Dict:
    out = {}
    for k in ("presence_ok", "count_ok", "color_ok", "type_ok"):
        vals = [r["score"][k] for r in rows if r["score"][k] is not None]
        out[k] = {"correct": sum(vals), "total": len(vals)}
    return out


def run_eval(truth_path: str, config_path: str, out_dir: str, analyzer=None):
    from .config import load_config
    cfg = load_config(config_path)
    clips = {c.id: c for c in cfg.clips}
    truth = json.loads(Path(truth_path).read_text())
    an = analyzer or ClaudeAnalyzer(cfg.site.model, cache_dir=os.path.join(out_dir, "cache"))
    rows = []
    for item in truth["frames"]:
        clip = clips[item["clip"]]
        path = Path(clip.path) if Path(clip.path).is_absolute() else cfg.base / clip.path
        frame = frame_at(str(path), item["t"])
        if frame is None:
            print("could not read", item)
            continue
        a = an.analyze(frame)                       # no context: each frame judged on its own
        rows.append({"item": item, "score": score_frame(item, a), "objects": [o.description for o in a.objects],
                     "visibility": a.visibility, "tokens": a.input_tokens + a.output_tokens})
    summ = summarise(rows)
    lines = ["# Evaluation: model vs hand-labelled frames", "",
             "| Clip | t (s) | You labelled | Model saw | Visibility | Presence | Count |", "|---|---|---|---|---|---|---|"]
    for r in rows:
        i, s = r["item"], r["score"]
        lines.append(f"| {i['clip']} | {i['t']} | {i.get('label', '')} | {'; '.join(r['objects']) or 'nothing'} | {r['visibility']} | "
                     f"{'OK' if s['presence_ok'] else 'WRONG' if s['presence_ok'] is False else '-'} | "
                     f"{'OK' if s['count_ok'] else 'WRONG' if s['count_ok'] is False else '-'} |")
    lines += ["", "## Totals"] + [f"- {k.replace('_ok', '')}: {v['correct']}/{v['total']}" for k, v in summ.items() if v["total"]]
    toks = [r["tokens"] for r in rows if r["tokens"]]
    if toks:
        lines.append(f"- average tokens per frame (fresh calls): {sum(toks) // len(toks)}")
    text = "\n".join(lines)
    Path(out_dir, "eval_results.md").write_text(text)
    print(text)
    return summ
