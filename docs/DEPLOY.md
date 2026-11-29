# Deploying the live demo (Render)

The deployed app is the real dashboard and the live LangChain agent, running on the data from a real run
(`deploy/sentinel.db` + `deploy/thumbs/`). Video analysis itself runs locally (`python -m sentinel run`), because
uploading and analysing video on a free server is slow and would spend API credit on every visit.

## Protections in public mode (`--host 0.0.0.0`)
- AI questions are capped: 20 per visitor per hour and 150 per day overall (env `SENTINEL_ASKS_PER_IP_HOUR`,
  `SENTINEL_ASKS_PER_DAY`). Over the cap, answers come from the offline keyword search, clearly labelled.
- Each visitor gets their own conversation memory; one AI call runs at a time.
- The one-sentence summary is generated once and reused.
- Set a monthly spend limit on the Anthropic account as well.

## Render settings
| Setting | Value |
|---|---|
| Runtime | Python 3 (version from `.python-version`) |
| Build command | `pip install -r requirements.txt` |
| Start command | `python -m sentinel --db deploy/sentinel.db --out deploy serve --host 0.0.0.0` |
| Health check path | `/healthz` |
| Env: `ANTHROPIC_API_KEY` | your key (never committed) |
| Env: `SENTINEL_DEMO_NOTE` | e.g. "Live demo on data from a real run of 3 clips. Video analysis runs locally; see the README." |

The server reads the `PORT` variable Render provides.
