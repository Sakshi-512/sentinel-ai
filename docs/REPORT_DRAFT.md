# Report outline (write the final PDF in your own words; weight equals the code)
Fill the [BRACKETS] after your first real run. Keep it honest: they reward effort, reasoning and what failed.

## 1. Problem and approach
Docked drone, fixed property. Build a prototype that turns video + telemetry into logs, alerts and a searchable index. (Summarise docs/FEATURE_SPEC.md and the architecture diagram.)

## 2. Assumptions
- Telemetry simulated; clips are short so a time_scale maps video seconds to simulated minutes.
- Clips: [1 real night clip; 2 AI-generated clips, labelled]. Zone names are ours.
- A person is tracked per zone, not by identity; vehicles by attributes.
- Claude is the vision model; frames downscaled to 1024 px.

## 3. Tool and design choices (justify each)
- VLM: Claude vs CLIP/BLIP. [your reasoning + cost/latency trade-off]
- Sampler: change + heartbeat + min gap; why each. Evidence: [frames picked vs total per clip, from the run].
- Strict JSON and "unsure" values; why.
- Tracker: attribute matching, visits, measured motion. Evidence: the truck was called "parked" while driving.
- Agent: LangChain + tools over an index + memory; why tools instead of stuffing frames into the prompt.
- Rules in code, not in the model.

## 4. Results (with video references)
- Frame descriptions: [3 examples with screenshots: day truck, night gate, dark scooter].
- Evaluation table from `python -m sentinel eval`: [paste out/eval_results.md and comment on every WRONG row].
- Alerts raised and why: [paste from the run].
- Agent examples: [3 questions with answers, including one follow-up and one "found nothing"].
- Cost: [tokens/frame from your run; projection from scale_test].

## 5. What failed and what we changed
1. Sampler sent 13 to 31 frames from an 8 s clip: added the minimum gap.
2. Sampler missed a small dim person at night: added a night profile (but it sends every frame on the particle-heavy clip: profiles must match the scene).
3. Model called a driving truck "parked": code now measures motion.
4. "pickup" vs "truck" broke search: added a normaliser.

## 6. What I would do with more time
Adaptive thresholds, stronger vehicle identity (plates/embeddings), a small local model as a first-pass filter, real telemetry and multi-camera tracking, live streaming, summarisation of long videos, alert acknowledgement and notification channels.

## 7. How AI tools helped
[Write this yourself, truthfully: what Claude generated (e.g. first draft of the pipeline, tests), what you changed, rejected or debugged, and what you learned about indexing, VLMs and agents.]

## 8. Novice disclosure
[If true: say you were new to VLMs/LangChain/FTS5 and how you learned them.]
