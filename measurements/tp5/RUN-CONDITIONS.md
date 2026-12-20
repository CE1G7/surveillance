# TP-5 run conditions

Written before execution. Any field that execution changes is corrected in place,
with the correction noted.

| Field | Value |
|---|---|
| Date | 2026-12-20 |
| Build under test | `b7508454293f023aae1ca2cd1a639aafb04c1731` (branch `aleksander_dev`) |
| Working tree | clean except untracked `test-client/clips/` and this directory |
| API | `api/app`, uvicorn on `127.0.0.1:8000`, plain HTTP |
| Frontend | Vite dev server on `127.0.0.1:5173`, plain HTTP |
| Database | Postgres 18 in the container defined by `api/docker-compose.yaml` |
| Transport | **plain HTTP on localhost, no TLS anywhere in the path** |
| Cameras / edge device | none, and none required by any TP-5 case |

## Scope limit

These results characterise a local development build reached over plain HTTP on
localhost. They say nothing about the deployed instance, whose TLS termination,
reverse proxy, CORS policy and session configuration are not inspectable from
this machine. No TP-5 result may be read as evidence about deployment. SEC-01
is verified separately and is not part of TP-5.

## Test configuration applied

Two deliberate departures from the seeded state. Both are test configuration,
not findings, and both are recorded because they change the system under test.

### TC-1: second area, second camera, area-scoped operator (for SEC-03)

The seeded database carries a single area, so cross-area isolation has nothing
to test. Created through the API as administrator:

- a second area
- a camera belonging to that second area
- an operator account assigned **only** to the second area

VT-S03.2 is then driven as the operator of area 2 against resources of area 1.
Identifiers of the created objects are recorded in `02-sec03-transcript.md`.

### TC-2: shortened access-token lifetime (for SEC-07)

`ACCESS_TOKEN_MINUTES` set to `1` in `api/.env`, API restarted. The default
makes each expiry case cost fifteen minutes of waiting, which does not fit the
session. This changes only how long a token stays valid, not how expiry is
decided, so VT-S07.1's expired-session case is unaffected in kind.

Reverted after the run. `api/.env` is untracked and holds secrets, so no part
of it appears in this directory or in any commit.

## Case list

TP-5 covers FR-11, SEC-03, SEC-07 and SEC-09, confirmed against the allocation
table in `report/sections/testing.tex`. Cases as specified in that file:

| Case | Req. | Method |
|---|---|---|
| VT-S07.1 | SEC-07 | Test |
| VT-S07.2 | SEC-07 | Test |
| VT-S03.1 | SEC-03 | Test |
| VT-S03.2 | SEC-03 | Test |
| VT-S03.3 | SEC-03 | Test, fault injection |
| VT-S09 | SEC-09 | Test + Inspection |
| VT-11.1 | FR-11 | Test |
| VT-11.2 | FR-11 | Demonstration |

Execution order: SEC-07, SEC-03, SEC-09, FR-11. FR-11 is dropped first if time
runs out. SEC-03 is never dropped.
