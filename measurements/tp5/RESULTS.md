# TP-5 results

Build `b750845`, 20 December 2026, local development build reached over plain HTTP
on localhost. See `RUN-CONDITIONS.md` for the scope limit and the test configuration.
Findings are numbered in `FINDINGS.md`.

## Per case

| Case | Req. | Expected | Observed | Verdict |
|---|---|---|---|---|
| VT-S03.1 | SEC-03 | zero unauthorised successes over every token-guarded endpoint | 39 operations driven as anonymous, area-scoped operator and administrator. Anonymous successes **0**. Operator successes on area-1 objects **0**. Admin-only endpoints refuse the operator with 403, area-scoped ones with 404 | **PASS** |
| VT-S03.2 | SEC-03 | every foreign request refused, status must not distinguish existing from missing | 12 probes over 6 resource kinds. Foreign successes **0**. Kinds disclosing existence **0 of 6** | **PASS** |
| VT-S03.3 | SEC-03 | zero protected responses served while identity resolution is down | Postgres stopped with the API left running. Protected responses served **0 of 7**, all returning 500. Anonymous control still 401. API resumed 3 s after the container restarted, without being restarted itself | **PASS** |
| VT-S07.1 | SEC-07 | 401 anonymous, 2xx valid, 401 expired | anonymous **401**, valid session **200**, same call 75 s later **401** | **PASS** |
| VT-S07.2 | SEC-07 | logout revokes, rotated token refused, reuse ends all sessions | logout **204**, refresh after logout **401**, rotated token reused **401**, the new token from that rotation **401**, a sibling session of the same user **401** | **PASS** |
| VT-S09 | SEC-09 | five action classes with actor, time and action, zero sensitive occurrences | **4 of 5** classes recorded. Denied access produces no entry at all. Fields missing an actor **0**, a timestamp **0**, an action **0**. Sensitive occurrences **0** across six patterns over all 81 entries | **FAIL** |
| VT-11.1 | FR-11 | zero set differences over at least 18 filter combinations | not executed, left by instruction | **NOT EXECUTED** |
| VT-11.2 | FR-11 | segment plays and spans the detection time | not executed, left by instruction | **NOT EXECUTED** |

## Per requirement

| Req. | Status | Deciding number |
|---|---|---|
| **SEC-03** | **Verified against this build.** All three cases pass, which satisfies the composite security and fault-injection method the register names | 0 anonymous successes over 39 operations, 0 operator successes on foreign objects, 0 of 6 resource kinds disclosing existence, 0 of 7 protected responses served under dependency failure |
| **SEC-07** | **Verified against this build**, with finding F-2 recorded against it | expired session 401, logout 204 then refresh 401, rotated reuse 401, sibling session 401. F-2: an access token issued before logout still returned 200 |
| **SEC-09** | **Failed.** One of the five required action classes is not recorded at all | 4 of 5 classes. 0 sensitive occurrences. Finding F-3 |
| **FR-11** | **Not executed** | — |

## Defects in the system

One, and it is the reason SEC-09 fails.

**F-3: no audit record is written for a denied access.** The 403 from an admin-only
endpoint and the 404 from a foreign area both produced nothing, and the action
vocabulary carries no name for a denial. This is in the application, not in the test:
every `audit.record` call in `api/app` was located and none sits in an
authorisation-failure path.

Two further findings are recorded that no case fails on. **F-1**, the media path
guards clips and snapshots with a signed URL rather than the session and declares no
security scheme in the interface description, which belongs under SEC-04 and has no
case reaching it. **F-2**, an access token outlives the logout that revoked its
session, bounded by the token lifetime.

## Faults in the test setup, not in the system

Four, all mine, recorded because three of them cost time and one invalidated a
result.

1. **The first VT-S03.1 operator column was void** and was re-driven. The operator
   account creation had returned 422 and the script continued with no token, so that
   column repeated the anonymous identity. Two causes in turn: `UserCreate.password`
   carries `minLength: 8` and the seed password is shorter, then on the retry the
   area already existed from the first run and `area_ids: [None]` was sent.
   `04-sec03-1-matrix.md` keeps the anonymous and admin columns, which are sound;
   `05-sec03-1-operator.md` carries the corrected operator column.
2. **A verdict was recorded against a criterion I had tightened.** VT-S07.2 was first
   written up as PARTIAL by folding the access-token observation into its pass
   condition. The case names three measurands and that is not one of them. Corrected
   to PASS in place, with the observation carried as F-2. The correction is left
   visible in `12-sec07-observed.md` rather than edited away.
3. **The audit-log path in the brief was stale.** `/api/v1/areas/{area_id}/logs` is
   not in this build. The log is `GET /api/v1/admin/audit-logs`. Corrected in
   `CLAUDE.md` so it does not come back.
4. **`GET /api/v1/events/stream` reads as 0 in the matrix.** The harness used a
   blocking request against a server-sent-event endpoint. Not a server fault; that
   endpoint is unverified rather than failing, and needs a streaming client.

---

## FR-11, executed 20 December after the rest of TP-5

FR-11 was left unexecuted in the first two sessions. The reason was a precondition,
not only time: VT-11.1 requires at least two hundred events and the database held 12,
with no bulk-seed path in the codebase. Running it on 12 events would have produced a
result that looked like a pass while testing almost nothing.

`harness/seed_fr11.py` was written for this and inserted 220 deterministic events
across six days, three cameras and two areas, bringing the table to 232. Its ground
truth is in `fr11-ground-truth.json`. The fixture is still in place; `--clean` removes
it.

| Case | Method | Expected fixed in | Verdict | Deciding numbers |
|---|---|---|---|---|
| VT-11.1 | Test, system | `13-fr11-expected.md` | **PASS** | 20 filter combinations, 0 set differences against an independent oracle; every reported total equal to the oracle count; page union at `limit=7` equal to the wide read in all 20, 0 duplicate identifiers; 28 events at a confidence equal to the threshold, all returned; 36 of 36 events on the selected end date returned |
| VT-11.2 | Demonstration, system | `15-fr11-replay-expected.md` | **PASS**, with a qualification | segment played to completion, 1.8 s, `ended` true, no media error, three persons visible inside painted detection boxes; the "spans the detection time" criterion is satisfied by inference from source, not by measurement, see F-6 |

The oracle for VT-11.1 reads the whole table with one raw `SELECT` and applies the
filter predicates in Python. It deliberately does not call `EventRepository`, which is
the code under test; comparing that with itself could only agree.

**FR-11 is verified** at the level these two cases reach, subject to F-6.

### A wrong prediction, recorded

`13-fr11-expected.md` predicted that combination 16 would fail, on the reasoning that
the dashboard sends the end date unchanged and the backend's `to` bound is exclusive,
so the selected day would be dropped. **The prediction was wrong.** It rested on
`frontend/src/api/events.ts`, which is a thin pass-through, while the actual caller
`frontend/src/hooks/useEventSearch.ts` advances the date by one day before sending it.
The compensation was present one layer above the file that was read.

The prediction is left in place in the expected file with a correction beneath it,
because fixing expectations before a run is pointless if they are rewritten
afterwards. The run drives both forms and reports them separately: the request the
dashboard forms, which decides the criterion, and the bare date, which is recorded as
backend bound behaviour and is not a defect.

