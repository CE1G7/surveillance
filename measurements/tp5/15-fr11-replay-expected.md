# VT-11.2 (FR-11): Replay of a selected alert — expected outcome

Fixed before execution. Build and conditions as in `RUN-CONDITIONS.md`: a local
development build over plain HTTP on localhost. These results say nothing about
the deployed instance.

## The case as specified

Taken verbatim from `sections/testing.tex` at commit `18df194`, before the
chapter was restructured:

> **VT-11.2 (FR-11): Replay of a selected alert.** *Method:* Demonstration,
> system level. *Stimulus:* open a search result as an authorised user and play
> its recorded segment. *Pass criterion:* the segment plays and spans the
> detection time of the selected event. *Evidence:* screen recording.

Demonstration, not Test: the case asks for qualitative conformance under
operation, with no instrumented measurand. It is executed that way.

## Precondition that constrains which event may be selected

The FR-11 fixture written by `harness/seed_fr11.py` sets `clip_path` on 146 of
its 220 rows, but those are strings only and no file stands behind them. They
exercise the `has_clip` filter, which is a flag on the row, and they must not be
used here. A query of the table against the media directory finds **12 events
whose `clip_path` resolves to a file that exists**, all on camera 2 and all
detected on 9 December 2026. The selected event is one of those 12.

That the `has_clip` filter reports a flag rather than a readable file is noted
as an observation, not a defect: no requirement states otherwise.

## What the code says the clip contains, before the run

Derived from `edge/src/framebuffer.py` and `edge/src/EventManager.py`. This is
an inference from source, not a measurement:

- `get_clip` takes `clip_start = detections[0]` and `clip_end = detections[-1]`,
  so the segment runs from the first detected frame to the last.
- `EventManager` sets `detected_at` to `detections[0].ts`, the timestamp of that
  same first frame.

The clip therefore **begins at** the detection time and extends forward. There
is no pre-roll, and nothing before the detection is kept.

## Expected observations

| # | Observation | Expected |
|---|---|---|
| 1 | an authorised user reaches the event through search, not by a typed identifier | the event appears in a filtered result list |
| 2 | opening the result yields a player | a `<video>` element with a signed `clip_url` from `GET /events/{id}` |
| 3 | the segment plays | the video reaches a non-zero playback position and a readable duration |
| 4 | the segment spans the detection time | the clip's first frame corresponds to `detected_at`; judged qualitatively, see below |
| 5 | the detected person is visible in the segment | a person appears, with the painted detection box `paint_objs` draws |

## A limit in the criterion itself, recorded before the run

"Spans the detection time" cannot be checked against recorded data, because
**no clip time base is stored anywhere**. The `Event` row carries `detected_at`,
`clip_path` and `clip_size_bytes`, and no field giving the time of the clip's
first frame. Nothing in the API lets the clip's own timeline be aligned with
`detected_at`.

So observation 4 can be met in only two ways: by the inference from source above,
which is Inspection rather than Demonstration, or by watching the recording and
accepting the first frame as the detection moment because the code says it is.
Under either reading the criterion is **not falsifiable by this case as
written**: no playable clip produced by this pipeline could fail it.

This is reported as a finding against the case, not against the system. Making
it falsifiable would need either a stored clip start timestamp, or a burnt-in
frame timestamp the recording could be read against. That is a change to the
requirement's verification design and belongs to whoever owns FR-11.

## Verdict rule

Pass if observations 1, 2, 3 and 5 hold and observation 4 is consistent with the
inference. Observation 4 is reported as consistent or inconsistent, never as a
measurement, and the verdict text must say which of the two readings was used.
