# Sentinel: Drone Security Analyst Agent

A prototype for a docked drone that watches a fixed property. It reads **video frames and telemetry**, uses **Claude as the vision model** to describe what it sees, **logs objects**, raises **real-time alerts** from rules, keeps a **frame-by-frame searchable index**, and has a **LangChain agent** that answers questions about the day. A local web dashboard shows everything.

![architecture](docs/architecture.png)

Feature spec: [docs/FEATURE_SPEC.md](docs/FEATURE_SPEC.md)

## Quick start (macOS)
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
export ANTHROPIC_API_KEY="your-key"          # never commit this
mkdir -p videos                               # put gate_night.mp4, scooter_night.mp4, truck_day.mp4 here (see cameras.toml)

python -m pytest -q tests                     # 86 tests, no API key or video needed
python -m sentinel run --fresh                # analyse the clips (real Claude calls; results are cached)
python -m sentinel serve                      # dashboard at http://127.0.0.1:8000
python -m sentinel ask "show all truck events"
python -m sentinel summary                    # one-sentence summary of the day
python -m sentinel eval                       # score the model against frames you labelled
python scripts/scale_test.py 20000 1400       # throughput + 24h token projection
```
If LangChain misbehaves on your machine, add `--backend native` to `ask`, `summary` or `serve` to use the built-in tool-calling agent (same tools).
Large videos: `python scripts/shrink_video.py in.mp4 out.mp4 1280` (GitHub rejects files over 100 MB).

## What you get when you run it
`run` prints live alerts and the activity log, e.g. `Blue Ford F-150 Truck spotted at driveway, 12:00.` and `[CRITICAL] Person loitering at main gate for 3 min 0 s, 00:04`. `serve` opens the dashboard: alerts, activity log, people & vehicles, a thumbnail index of every analysed frame (click one for the model's raw reading and its uncertainties), search/chat box and a Summarise button.

## How it works
1. **Sampler** (`sampler.py`): looks at the video 4×/second with cheap pixel differencing and sends a frame to the model only when the picture changed enough, or a **heartbeat** passed (so a person standing still is not forgotten), with a **minimum gap**. Day and night profiles tune sensitivity.
2. **Analyzer** (`analyzer.py`): sends the frame to Claude and requires **strict JSON** (kind, colour, type, make/model, plate if legible, action, box, confidence, uncertainties). Replies are validated; one repair attempt; results cached on disk; transient errors retried. The previous frame's summary is passed in as context.
3. **Tracker** (`tracker.py`): code (not the model) decides *same vehicle?* (attribute score: colour, type, make, model, plate), groups sightings into **visits**, and measures **motion** from box movement, correcting the model's single-frame guess ("parked" while the truck is actually driving).
4. **Rules** (`rules.py`): loitering (staying, moving or not), roaming (returns 3×), after-hours arrivals, repeat vehicle ("arrived twice today"), restricted zone, drone battery/altitude, low visibility. Each fires once per episode.
5. **Index** (`store.py`): SQLite + FTS5 full-text search over every frame, plus objects, entities, alerts and the activity log. Queryable by time, object or text.
6. **Agent** (`agent.py`): LangChain agent (LangGraph, with a checkpointer for conversation memory) over plain-Python tools that query the index; answers only from tool results. Also a one-sentence **video summary** and **follow-up questions**. A native Claude tool-calling agent and a keyword offline analyst share the same tools.
7. **Dashboard** (`server.py`, `static/dashboard.html`): standard-library server, no extra packages.

## Design decisions
| Decision | Why |
|---|---|
| Change-triggered sampling + heartbeat + minimum gap | Cuts cost; heartbeat keeps standing-still loiterers; the gap stops a moving truck from triggering every quarter second. |
| Strict JSON with "unsure" values | Rules need fields, not paragraphs; confidence words (low/medium/high) instead of fake-precise numbers. |
| Motion and identity decided by code | One frame cannot show motion; our test showed the model calling a driving truck "parked". |
| Rules decide alerts, not the model | Predictable, testable, explainable. |
| Loitering = long stay *or* repeated returns | A rider circling a gate at midnight is as suspicious as someone standing still. |
| Agent answers only from the index | No invented events; says so when nothing matches. |
| Config in `cameras.toml` | Per-camera profiles, zones, thresholds and the simulated clock without touching code. |

## Testing
`python -m pytest -q tests`: **86 tests** covering parsing and validation, the API wrapper (cache, retry, repair, failure), sampler behaviour (change, cooldown, heartbeat, night sensitivity), vehicle matching, visits, motion, every alert rule (including boundary times), the index and its search-injection safety, the agent loop (scripted model), the offline analyst, evaluation scoring, the HTTP server (including bad requests and path traversal) and a scale check. As a sanity check we deliberately broke five behaviours and the suite failed each time.
The model itself is checked separately by `python -m sentinel eval` against frames labelled by hand (`eval/ground_truth.json`).

## Simulated parts (honest list)
- **Telemetry is simulated** (clock, zone, altitude, battery), as the brief allows. Clips are short, so `time_scale` stretches video seconds into simulated clock seconds (e.g. 8 s of video = 4 minutes) so durations like "3 minutes" can be shown.
- Two of the three sample clips are **AI-generated** (marked in the dashboard). One is real night footage.
- Zone names are our labels.

## Known limits
- Identity: two similar blue trucks would be merged; people are tracked per zone, not by face (deliberately).
- A fixed sampler profile fits one scene; very noisy scenes (falling particles) need the less sensitive profile. Adaptive thresholds are future work.
- The LangChain layer is a thin wrapper and depends on installed LangChain/LangGraph versions; fall back with `--backend native`.
- Boxes returned by the model are approximate, so motion is only reliable for clear movement.

## AI tools used and how I worked with them
**My role was the product and engineering decisions, the testing and the verification. Claude (Anthropic), working as a coding agent, wrote most of the code, the tests and the first drafts of the docs.**

**Decisions I made**
- **Rejected the first prototype.** The AI's first version used text descriptions in place of video. I rejected it and required real footage, a real vision model and production-level quality.
- **Chose the vision setup.** Claude's vision model through the API, run on my own machine, with no GPU needed.
- **Designed the test footage.** I picked or created a clip for each feature: real night footage of a rider circling a path (loitering and poor visibility), a person at a gate at midnight, and a truck arriving (vehicle logging). I generated the last two with Veo because I couldn't find suitable real footage.
- **Set the cost strategy.** Send a frame only when the scene changes, instead of every frame or a fixed rate.
- **Defined loitering.** Someone circling a gate casually is as suspicious as someone standing still, because a person trying not to look suspicious won't stand still.
- **Set the output contract.** Strict JSON with an explicit "unsure" option, so the rules can act on fields and the model is never forced to guess.
- **Chose the time reasoning.** Code measures motion between frames, and the model gets the previous frame's description. This came from seeing that a single frame can't show movement.
- **Defined vehicle identity.** A vehicle is recognised by its attributes: colour, type, make, model and plate.
- **Used LangChain for the agent**, to match the stack named in the brief.

**How I verified it**
I ran the full system on my Mac against the real Claude API. I checked the alerts against what actually happens in each clip, tested the agent's answers (it correctly refused to invent a second truck visit), wrote the evaluation labels and corrected one after checking the footage.

**What testing changed**
- A truck called "parked" while driving led to measured motion.
- Too many frames on a moving truck led to a minimum gap.
- A dark, small person was missed until a night profile was added.
- "Pickup" and "truck" broke search until labels were normalised.

**What I learned**
- **One frame can't tell you what's happening.** The model saw the truck clearly but called it "parked" while it was driving in. Understanding a video means comparing frames over time, and that's a job for code, not the model.
- **Cost is a design decision, not an afterthought.** Sending every frame would have been about 2 million frames a day. Sending only when the scene changes, plus a heartbeat so a still person isn't missed, cut that to a small fraction. Choosing the thresholds taught me that a dark, rainy scene and a sunny driveway need different settings.
- **An agent is only trustworthy if it can say "I don't know".** I gave it tools that query the stored data, instead of letting it answer from memory. When I asked whether the same truck came twice, it said it had found only one visit instead of inventing a second.
