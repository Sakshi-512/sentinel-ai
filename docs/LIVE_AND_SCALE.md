# Live use and scale

## How video gets in
- **Recorded clips** (`python -m sentinel run`): each clip is read in order as fast as possible.
- **Live** (`python -m sentinel run --live`, or a clip whose `path` is a stream URL such as `rtsp://dock.local/stream` in `cameras.toml`): a background thread reads the stream and keeps **only the newest frame**. While Claude is busy with one frame, newer frames replace older ones; the next look judges the newest. Nothing queues up, so the system **cannot fall behind**: when the model is slow it skips stale frames instead of building a backlog. `--live` on a file plays it in real time, which is how this was tested (a test checks every judged frame is less than 0.5 s old even with a 0.6 s model call). A real RTSP dock stream has not been tested.

## What is stored
Per analysed frame: a 480 px thumbnail (`out/thumbs/`), one row in SQLite (`out/sentinel.db`) with time, zone, telemetry, description, visibility, uncertainties and tokens, plus one row per object. Claude's raw answers are cached in `out/cache/`. Skipped frames and the video itself are not stored. "Every frame" in the index means every frame that was analysed; skipped frames are near-copies of their neighbours, and a heartbeat guarantees regular coverage.

## Cost control
- Change detection, a 1 s minimum gap and per-camera day/night profiles.
- **Presence-aware heartbeat:** every 5 s while a person, vehicle or animal is in view (so someone standing still is not forgotten), every 60 s when the scene is empty. A quiet night drops from about 17,000 heartbeat frames a day to about 1,440.
- Frames are downscaled to 1024 px before sending; results are cached.

## Keeping storage bounded
`python -m sentinel prune --days 7` deletes frames older than 7 days: their rows, search-index entries, objects and thumbnails. Alerts, the activity log and the list of people and vehicles are kept.

## Dashboard at volume
The dashboard loads the newest 200 frames and the newest 200 alerts; "Load older frames" pages back. A chat answer shows the frames the analyst's tools returned.

## Not built (honest)
- **Several cameras in parallel.** Clips run one after another. Each camera would get its own worker; SQLite allows one writer at a time, so many cameras or sites would move to a server database. Every database call goes through `sentinel/store.py`, so that swap is contained in one file.
- **Parallel model calls within one camera.** Deliberately not done: each call uses the previous frame's description, so calls for one camera are sequential. The latest-frame rule keeps it real time instead.
- **A cheap local first-pass model** ("is anything there?") before Claude, to cut cost further.
