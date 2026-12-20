# TP-5 findings

Numbered so the chapter can cite them. Each says what was observed, how it was
established, and which requirement it bears on.

## F-1: the media path uses a different authorisation model from the rest of the API

`GET /api/v1/media/clips/{clip_id}` and `GET /api/v1/media/snapshots/{snapshot_id}`
declare **no security scheme** in the `openapi.json` served by the build under test.
Both nevertheless answered **401** to the area-scoped operator presenting a valid
bearer token, for a clip belonging to another area and for an identifier that does
not exist alike. They are guarded by a signed media URL rather than by the session,
so holding a valid dashboard session is not by itself an entitlement to media.

For VT-S03.2 this is the required outcome and the statuses are indistinguishable, so
the case passes. The observation is separate: two endpoints that serve surveillance
footage sit outside the role and area machinery that every other protected endpoint
goes through, and the interface description does not advertise any guard on them at
all. A reader of `openapi.json` would conclude they are public.

The claim that the guard is a signed URL is read from the code and from the 401, and
was **not** verified by forging or replaying a URL. That test does not exist yet.

This belongs under **SEC-04**, protection of stored surveillance data, not under
SEC-03. SEC-04 has no case in the chapter that reaches the media path, so the gap is
in coverage rather than in the build. A case would need to establish at least: what
signs the URL, what the token covers, how long it lives, and whether a URL issued for
one area's clip can be replayed for another's.

## F-2: an access token outlives the logout that revoked its session

Recorded in full in `12-sec07-observed.md`. Logout returned 204 and the refresh token
was refused afterwards with 401, but the access token issued before the logout still
served a protected resource, returning 200. Predicted before the run from
`api/app/deps.py`, where `get_current_user` consults no revocation list. The window is
bounded by `ACCESS_TOKEN_MINUTES`. Bears on **SEC-07**.

## F-3: no audit record is written for a denied access

Recorded in full in `08-sec09-observed.md`. Neither the 403 from an admin-only
endpoint nor the 404 from a foreign area produced any audit entry, and the action
vocabulary the build serves holds no name for a denial. Every `audit.record` call in
`api/app` was located and none sits in an authorisation-failure path:
`require_admin`, `ensure_area_access` and `get_current_user` raise and write nothing.

VT-S09 names denied access as one of five classes that must be recorded, so this is
the single reason the case fails. The other four classes are recorded with actor,
time and action, and the sensitive-content scan returned zero on all six patterns.
Bears on **SEC-09**.

## F-4: the duplicate chapter heading in the report source

`sections/testing.tex` carries two `\chapter{Testing}` commands. The second opens a
further chapter, which is why the allocation table compiles as **Table 9.1** and why
the discussion and conclusion render as chapters 10 and 11. `implementation.tex` has
been enabled throughout and is chapter 7; the testing chapter proper is chapter 8.
This is a source defect, not a renumbering of the report.

## F-5: five cross-references in the report resolve to nothing

Found while verifying that the TP-5 addition compiles. Each renders as `??` in the
PDF. None is in text I wrote.

| Reference | File | Note |
|---|---|---|
| `\ref{themode}` | `sections/testing.tex`, TP-1 shared conditions | No label `themode` exists anywhere in the report. The passage it appears to mean, the description of normal and drone-priority mode in `sections/system-requirements.tex`, carries no label at all, so there is no correct target to point at. Someone has to decide what the sentence should cite and label it |
| `\ref{lst:backend-admin}` | `sections/implementation.tex` | |
| `\ref{lst:backend-insert}` | `sections/implementation.tex` | |
| `\ref{lst:backend-upload}` | `sections/implementation.tex` | |
| `\ref{lst:within-roi}` | `sections/implementation.tex` | The four listing labels do not exist. The report loads no `listings` package, so these code listings were never created |

Not corrected here. Guessing at what `themode` was meant to cite would put words in
the author's sentence, and the four listing labels need the listings themselves, which
is a decision about chapter 7 rather than a typo.

Checked at the same time and sound: every `\includegraphics` target resolves to a file
on disk, including the `figures/qr02_latency_fixed.png` introduced on 20 December,
there are no duplicate labels anywhere in the report, and `sections/testing.tex`
carries exactly one `\chapter`.

---

## F-6 — VT-11.2's pass criterion cannot be failed

Severity: low for the system, material for the chapter.

VT-11.2 requires that the replayed segment "spans the detection time of the selected
event". Nothing in the stored data lets that be checked. The `Event` row carries
`detected_at`, `clip_path` and `clip_size_bytes`, and no field recording the time of
the clip's first frame, so the clip's own timeline cannot be aligned with the
detection time through the API.

The code settles the question instead: `framebuffer.get_clip` starts the segment at
`detections[0]`, and `EventManager` sets `detected_at` to that same frame's timestamp.
The clip therefore begins at the detection time by construction. No playable clip this
pipeline produces could fail the criterion, so the case as written is not falsifiable
and the Demonstration adds nothing to what Inspection already establishes.

This is a defect in the verification design rather than in the system. Making it
falsifiable needs either a stored clip start timestamp or a burnt-in frame timestamp
the recording can be read against, which is a change to FR-11's verification design
and belongs to whoever owns the requirement.

Recorded while executing VT-11.2 on 20 December. See `15-fr11-replay-expected.md`,
where the objection was raised before the run, and `16-fr11-replay-observed.md`.

---

## F-7 — `has_clip` reports a flag, not a readable file

Severity: low; relevant to how FR-11's filter is described.

`EventRepository.list_page` implements `has_clip` as `clip_path is not null`. It does
not check that a file stands behind the path. In the database under test, 158 rows
carry a `clip_path` and only 12 resolve to a file, so `has_clip=true` returned 146 rows
whose clip cannot be played.

In this run that gap is an artefact of the FR-11 fixture, which writes path strings
without files, so it is not evidence of a production defect. It does mean the filter
answers "an event that was expected to have a clip" rather than "an event whose clip
can be replayed". No requirement states which of the two is meant, so this is recorded
as an observation for the requirement's author.

