# Feature spec: Drone Security Analyst Agent

**Value to a property owner.** A docked drone films the property every day, but nobody can watch hours of video. Sentinel watches for them: it logs every person and vehicle with where and when, raises an alert the moment something looks wrong, and lets the owner ask questions in plain language ("show all truck events", "who was at the gate after midnight?") instead of scrubbing footage.

**Key requirements**
1. **Understand the video.** Turn video frames and the drone's own telemetry into a structured log (what, where, when, how sure), reading only the frames that matter so cost stays low.
2. **Alert in real time, without crying wolf.** Raise rule-based alerts (loitering, roaming, after-hours arrivals, repeat vehicles, restricted areas, drone battery/altitude, poor visibility). One alert per episode, with severity that depends on time of night.
3. **Remember and answer.** Index every analysed frame so it can be searched by time, object or free text, and let an agent answer follow-up questions using only what was recorded, never inventing events.

**Out of scope for this prototype.** Live drone control, reading licence plates reliably, recognising individual people, and multi-camera tracking.
