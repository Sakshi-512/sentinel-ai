# Demo video plan (your own voiceover is required)
Record each as a screen recording (QuickTime: File > New Screen Recording). Speak in your own words. Aim for 2 to 4 minutes each.

1. **Video processing and frame picking.** Show a clip playing, then `python -m sentinel run --fresh`. Say: why we don't send every frame, what change/heartbeat/min-gap mean, how many frames were picked out of how many.
2. **Frame descriptions.** In the dashboard open 2 to 3 frames (daytime truck, night gate, dark scooter). Read the JSON: colour, action, confidence, uncertainties. Point out the dark clip where it says visibility is very poor.
3. **Context and motion.** Open the truck frames in order: the model said "parked" at the start, the tracker corrected it to "driving" from the box movement. Explain previous-frame context.
4. **Alerts and agent recommendations.** Show the alerts panel (loitering at the gate, roaming/restricted at the path, low battery). Explain why each fired and the severity at night.
5. **Index, search, follow-ups, summary.** Ask "show all truck events", then a follow-up ("was it the same one?"), "who was at the gate after midnight?", press Summarise.
6. **Scalability and tests.** Run `python scripts/scale_test.py 20000` and `python -m pytest -q tests`. Explain the projections and the 74 tests; mention the mutation check.
7. **Innovation.** Say what is yours: heartbeat sampling, measured-motion override, roaming-as-loitering, honest uncertainty and low-visibility alert, evaluation against hand labels.

Before recording: set `ANTHROPIC_API_KEY`, run `python -m sentinel run --fresh` once (so it's cached), keep the terminal font large.
