# Sentinel explained in simple terms (read this before recording)

## The one-minute story
A drone sits on a property and films. Nobody can watch all that video. **Sentinel is a night-shift security guard made of software.** It doesn't stare at every frame. It glances, and when something changes it asks an AI that can see pictures (Claude) "what is in this picture?". It writes the answer down, notices patterns ("this truck came twice", "that person has been at the gate for 3 minutes"), shouts when something looks wrong, and lets you ask questions afterwards.

## One frame's journey
1. **Sampler** looks at the video 4 times a second, comparing small grey versions of the picture. If it changed enough, or 5 seconds passed with nothing sent (heartbeat), that frame goes on. *Why: sending every frame is slow and costs money; the heartbeat makes sure a person standing still is not forgotten.*
2. **Analyzer** sends the frame to Claude with strict instructions to reply in JSON: kind (person/vehicle), colour, type, make, action, rough position, how sure, and what it cannot tell. If the reply is broken it asks once more; if the same frame was seen before it reuses the saved answer (free). *Why JSON: the program can only act on neat fields, not paragraphs.*
3. **Tracker** decides **is this the same vehicle as before?** (colour, type, make, model, plate: a score), groups sightings into **visits** (someone seen, gone for a while, back = visit 2) and works out **motion** from how the object's box moved between frames. *Why code decides: one picture can't show movement. In our test Claude called a driving truck "parked"; the code corrects it.*
4. **Rules** check the new facts: person staying too long = **loitering**; person who keeps coming back = **roaming**; anyone arriving at night = **after hours**; same vehicle second visit = **"arrived twice"**; someone in a restricted zone; drone battery or altitude; picture too dark to trust. Each fires **once per episode**. Night makes alerts more serious.
3b. **Telemetry** (time, zone, altitude, battery) is simulated, as the brief allows.
5. **Index** (SQLite database with full-text search) stores the frame, a thumbnail, every object, every entity, every alert and the activity log. *This is the "frame-by-frame index".*
6. **Agent** answers questions. It has **tools** (search frames, find objects, list entities, get alerts...) that read the index. It may only answer from what the tools return, and it **remembers the conversation**, so "was it the same one?" works.
7. **Dashboard** shows alerts, the log, vehicles/people, every analysed frame as a thumbnail, and a chat box.

## Words you need
- **VLM**: vision-language model, an AI that looks at an image and describes it. We use Claude.
- **Token**: the unit the AI is billed in (roughly a word piece). An image frame cost us about 1,000 in + 300 out.
- **Heartbeat**: send a frame at least every N seconds even if nothing changed.
- **Entity**: "this particular truck" across many frames. **Visit**: one continuous stay.
- **FTS5**: SQLite's built-in full-text search, like a tiny Google over the frame descriptions.
- **Agent**: an AI that decides which tool to call to answer a question, then answers from the results.
- **Memory**: short-term = the conversation so far (LangGraph "checkpointer"); long-term = the database.
- **Cache**: saved answers so re-running the same clip costs nothing.
- **time_scale**: the clips are 8 to 43 s, so we say "1 video second = 30 simulated seconds" to demonstrate minutes-long events.

## The files
| File | In plain words |
|---|---|
| `cameras.toml` | Settings: which clips, where, night hours, how long is "loitering" |
| `sampler.py` | Picks which frames are worth looking at; live mode keeps only the newest frame |
| `analyzer.py` | Asks Claude to describe a frame; checks and caches the answer |
| `tracker.py` | Same vehicle? visits? moving or parked? |
| `rules.py` | The alert rules |
| `telemetry.py` | Simulated drone clock, altitude, battery |
| `store.py` | The database, all the questions you can ask it, paging and cleanup (prune) |
| `pipeline.py` | Runs a frame through all of the above in order |
| `agent.py` | The question-answering agent (LangChain + tools + memory) |
| `server.py` + `static/dashboard.html` | The web dashboard |
| `evaluate.py` | Scores Claude against frames you labelled by hand |
| `tests/` | 74 automatic checks |

## Questions you may be asked (and honest answers)
1. **Why Claude and not CLIP or BLIP?** CLIP matches pictures to text but does not write structured descriptions; BLIP captions are short and generic. We needed colour, type, action, box and uncertainty in JSON, and a hosted model needs no GPU. Trade-off: cost per frame and sending frames to a third party.
2. **How do you cut cost?** Change-based sampling with heartbeat and minimum gap, image downscaling to 1024 px, caching, previous-frame context instead of re-sending frames. The scale script projects the token bill.
3. **How does it know the same truck came twice?** Attribute score (colour, type, make, model, plate). Plates are rarely legible, so it is "probably the same". Two similar trucks would be merged: a known limit.
4. **Why not let the model decide "parked or driving"?** A single frame can't show motion (the model said so itself). Code measures box movement between frames and overrides.
5. **What is loitering?** Staying past a time limit (moving or not) or returning 3+ times. Night = critical, day = warning. Limits are in `cameras.toml`.
6. **How do you avoid alert spam?** One alert per episode; re-arms when the condition clears.
7. **What if the model gives garbage?** The reply is validated, repaired once, then the frame is marked failed instead of crashing; unknown values are clamped.
8. **How does the agent avoid making things up?** It only has tools over the index, the instructions say answer only from results, and "found nothing" is an allowed answer.
9. **What context does the agent keep?** Conversation history (follow-ups) and the database for everything else, so we never stuff all frames into the prompt.
10. **How did you test it?** 74 automated tests, mutation sanity checks (we broke five behaviours on purpose and the tests caught each), and a hand-labelled evaluation of the model's descriptions.
11. **Did you use real video and real telemetry?** Three clips: one real night clip, two AI-generated (labelled). Telemetry is simulated, as the brief allows.
12. **What would you improve?** Adaptive thresholds per camera, a stronger identity model (embeddings or plates), real GPS/telemetry, multi-camera tracking, a smaller local model for the first-pass "anything here?" check, live streaming.
13. **Scalability?** The code path (tracker + rules + index) handled ~1,900 frames/s on a laptop-class machine in our test and queries take milliseconds; the model call is the bottleneck, which sampling controls.
14. **What did AI tools do vs you?** *(Answer this one yourself, truthfully.)*
15. **What failed along the way?** The sampler was too eager on a moving truck (fixed with a minimum gap), too blind to a small dark person at night (fixed with a night profile), and the model called a driving truck "parked" (fixed with measured motion). Say these: they show real engineering.
16. **How would it work live?** `run --live` or a stream URL in `cameras.toml`: a background reader keeps only the newest frame, so while Claude is busy older frames are dropped and the system never falls behind. Tested by playing a file in real time; not tested on a real drone stream.
17. **Do you store every frame?** Every *analysed* frame: a thumbnail, a database row with time, zone, telemetry and description, and a row per object. Skipped frames are near-duplicates; the heartbeat guarantees coverage.
18. **What about cost on a quiet night?** The heartbeat is 5 s only while something is in view, 60 s when empty: about 1,440 heartbeat frames a day instead of 17,000.
19. **Won't storage grow forever?** `prune --days 7` deletes old frames, thumbnails and search entries but keeps alerts and the log. The dashboard loads 200 frames at a time.
20. **Multiple cameras?** Not built: clips run one after another. Each camera would get its own worker and a server database; all database code is in one file, so the swap is contained.
