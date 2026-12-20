# VT-11.1 expected-outcome table

**Written before execution.**

## Dataset

`measurements/tp5/harness/seed_fr11.py` wrote 220 events on top of the twelve
the demo fixture carries, so the table holds 232 and the precondition of at
least two hundred is met. Fixture rows use uuid5 over a fixed namespace, so the
seeder is idempotent and `--clean` removes exactly those rows. Every field is
recorded in `fr11-ground-truth.json` as it was written.

The fixture spans three cameras across two areas, six whole UTC days from
10 December 2026, eight confidence values drawn from a closed set, a starred
flag on every fifth row and a clip on two rows in three.

The live event stream is quiesced for the duration, which the case requires:
no edge device is running and nothing is ingesting.

## The oracle, and why it is independent

The expected set for each combination is computed in Python from the whole
table read once by a raw `SELECT`, not by calling the repository that the API
itself uses. Reusing `EventRepository.list_page` would compare the filter code
with itself and could only ever agree. The predicates are written here from the
requirement, and the comparison is therefore between two independent readings.

Filter semantics taken from `api/app/repositories/events.py`, so that the
expectation is explicit rather than discovered afterwards:

- `min_confidence` is inclusive, `confidence >= value`
- `from` is inclusive, `detected_at >= value`
- `to` is **exclusive**, `detected_at < value`
- `has_clip` tests `clip_path IS NOT NULL`
- ordering is `detected_at DESC, seq DESC`

## Combinations, 20 of them

Five dimensions individually (1--6), pairwise (7--13), boundaries (14--17) and
empty results (18--20).

| # | Filter | Expected |
|---|---|---|
| 1 | `area_id=1` | set equals the oracle's |
| 2 | `camera_id=2` | set equals the oracle's |
| 3 | `min_confidence=0.72` | set equals the oracle's |
| 4 | `starred=true` | set equals the oracle's |
| 5 | `from=2026-12-12T00:00:00Z` | set equals the oracle's, lower bound inclusive |
| 6 | `to=2026-12-13T00:00:00Z` | set equals the oracle's, upper bound exclusive |
| 7 | `area_id=1&starred=true` | set equals the oracle's |
| 8 | `camera_id=1&min_confidence=0.80` | set equals the oracle's |
| 9 | `area_id=2&has_clip=true` | set equals the oracle's |
| 10 | `starred=false&has_clip=false` | set equals the oracle's |
| 11 | `from=2026-12-11T00:00:00Z&to=2026-12-13T00:00:00Z` | set equals the oracle's |
| 12 | `camera_id=3&starred=true` | set equals the oracle's |
| 13 | `min_confidence=0.50&has_clip=true` | set equals the oracle's |
| 14 | `from` set exactly to a stored `detected_at` | that event is included |
| 15 | `to` set exactly to a stored `detected_at` | that event is **excluded**, the bound being exclusive |
| 16 | `to` set to the bare last date, `2026-12-15` | **predicted FAIL**, see below (prediction was wrong, see the correction) |
| 17 | `min_confidence=0.615`, equal to a stored value | those events are included |
| 18 | `min_confidence=1.0` | empty |
| 19 | `camera_id=999` | empty |
| 20 | `area_id=1&camera_id=3` | empty, camera 3 belonging to area 2 |

For every combination the run also checks that the reported total equals the
oracle's count, that the union of pages taken at `limit=7` equals the unpaged
set, and that no identifier appears on two pages.

## The predicted failure in combination 16

VT-11.1's pass criterion includes "a selected end date includes events
occurring throughout that day". The dashboard's own filter state holds `to` as
a bare `YYYY-MM-DD` date, validated as such in `OperatorPage.tsx`, and
`frontend/src/api/events.ts` puts it on the query string unchanged. The backend
then applies `detected_at < 2026-12-15T00:00:00Z`, so every event on
15 December is excluded.

`frontend/src/api/audit.ts` does the opposite for the audit log, advancing the
date by one day with the comment "Include the entire last local day, even
across daylight saving changes". The events path has no such step.

**This is therefore predicted to fail**, and the prediction is recorded here
before the run so that the result cannot afterwards be presented as expected
either way. If it fails, the defect is in the dashboard's query construction
rather than in the backend, which behaves exactly as its own filter states.

### Correction, made after execution

**The prediction above was wrong, and it was wrong because the code read behind
it was incomplete.** It is left in place unaltered because the point of fixing
expectations before a run is defeated if they are quietly rewritten afterwards.

`frontend/src/api/events.ts` is a thin pass-through and does indeed forward `to`
unchanged, which is what the prediction rests on. But it is not the caller.
`frontend/src/hooks/useEventSearch.ts` is, and it sends

    to: query.to ? dayAfter(query.to) : undefined

where `dayAfter` advances the picked date by one day. Its comment states the
reasoning: `to` is exclusive in the API, so a picked date is sent as the
following midnight and the window is exactly that UTC day. The compensation the
prediction said was missing is present, one layer further up than the file I
read. The audit log reaches the same end by the same means in a different place.

The run therefore drives both forms and reports them separately: the request the
dashboard actually forms, which decides the criterion, and the bare date sent
unchanged, which is recorded as backend bound behaviour and is not a defect.

## A scope question this raises

The case names five dimensions: camera, area, detection time, review status and
detection confidence. The endpoint exposes a sixth filter, `has_clip`, which the
case does not mention. It is exercised in combinations 9, 10 and 13 because
leaving a published filter untested would be a gap, but whether it belongs
inside FR-11's verification is a decision for the author of the requirement.
