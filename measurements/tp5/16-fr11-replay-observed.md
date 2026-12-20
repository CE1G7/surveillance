# VT-11.2 (FR-11): Replay of a selected alert — observed

Executed 20 December 2026 against the local development build described in
`RUN-CONDITIONS.md`, over plain HTTP on localhost, with the Vite dev server on
port 5173 proxying `/api` to the API on port 8000. Expectations were fixed
beforehand in `15-fr11-replay-expected.md` and are not altered here.

Method as specified: Demonstration, system level. The system was operated
through the dashboard; nothing was measured with instrumentation.

## Test configuration beyond the seeded state

The frontend dev server was started for this case. It was not running for any
earlier TP-5 case, none of which needed it. No other configuration was changed,
and `ACCESS_TOKEN_MINUTES` remained at its default.

## Selected event

Chosen from the 12 events whose `clip_path` resolves to a file that exists, per
the precondition in the expected file.

| Field | Value |
|---|---|
| Event id | `84d62581-8483-4149-8e32-144d2567a851` |
| Camera | 2, "Drone", area 1 |
| `detected_at` (stored) | 2026-12-09 20:22:19.867123+00:00 |
| Shown in the dashboard | 12/9/2026, 9:22:19 PM, the browser's local time |
| Confidence | 90% |
| Clip file on disk | `api/media_data/clips/84d62581-….mp4`, 261 776 bytes, equal to the stored `clip_size_bytes` |

## Procedure as run

1. Signed in as an authorised user, the seeded administrator.
2. Set the search filters in the event list: camera "Drone", From 9 December
   2026, To 9 December 2026. The dashboard put these on its own URL as
   `?camera=2&from=2026-12-09&to=2026-12-09`.
3. Opened the first result from the filtered list. The event was reached by
   search, never by a typed identifier.
4. The segment played. It was then replayed from the start.

## Observed against the expected table

| # | Expected | Observed | Verdict |
|---|---|---|---|
| 1 | the event appears in a filtered result list | the list returned that day's camera-2 events with snapshot thumbnails; the first was opened | PASS |
| 2 | a `<video>` element with a signed `clip_url` | `<video>` present, `src` path `/api/v1/media/clips/84d62581-…` carrying a `token` query parameter | PASS |
| 3 | non-zero playback position and a readable duration | `duration` 1.8 s, `currentTime` 1.8 s, `ended` true, `readyState` 4, `error` null, frame 1280x720 | PASS |
| 4 | the clip's first frame corresponds to `detected_at` | consistent with the inference from source; see below | consistent, not measured |
| 5 | a person is visible with the painted detection box | three persons visible, each inside a painted box drawn by `paint_objs` | PASS |

Evidence still: `evidence/vt11-2-replay.jpg`, showing the filtered result list,
the event detail with its stored timestamp and confidence, the player at the end
of the segment, and the painted boxes.

## Observation 4, stated precisely

**This was not measured, and by this case it cannot be.** As recorded before the
run, no clip time base is stored: the `Event` row has `detected_at`,
`clip_path` and `clip_size_bytes` and no field giving the time of the clip's
first frame. The segment was judged to span the detection time on the strength
of the source inference — `get_clip` starts at `detections[0]` and
`EventManager` sets `detected_at` to that same frame's timestamp — which is
Inspection, not Demonstration.

The criterion as written is therefore **not falsifiable by this case**: no
playable clip this pipeline produces could fail it. That is a defect in the
verification design, not in the system, and it is carried as finding F-6.

## Incidental observations

- The segment is **1.8 s long**. It covers the detection frames only, with no
  pre-roll, so an operator sees the intrusion from the moment of detection and
  nothing of the approach before it. No requirement states otherwise, so this is
  recorded rather than raised as a failure. Whether it serves the operator's
  review need is a validation question, not a verification one.
- The `Zone` field in the detail panel reads "—", consistent with the edge
  sending `zone_id: None` and with FR-04 being unimplemented.
- Playing the clip wrote exactly one `clip_viewed` audit entry for this event
  and this user, and replaying it wrote none, because `media.py` records only
  the first range request of a playback. The entry carries actor, timestamp,
  action and area. This corroborates the SEC-09 evidence in `08-sec09-observed.md`.
- The end-date behaviour checked in VT-11.1 was also seen live here: From and To
  both set to 9 December returned that day's events, confirming through the UI
  that the dashboard's `dayAfter` compensation works.

## Verdict

**PASS**, on the reading that observation 4 is satisfied by inference from
source rather than by measurement. The verdict is stated that way deliberately:
read strictly as a Demonstration alone, the case does not decide observation 4
either way.
