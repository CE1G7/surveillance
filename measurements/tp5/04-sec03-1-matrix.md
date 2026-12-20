# VT-S03.1 observed response matrix

Endpoint list from `openapi.json` of the build under test. Path parameters were
bound to real identifiers where one exists and to a non-existent identifier
otherwise. Mutating verbs behind a token guard were **not driven as admin**,
because a successful DELETE or POST would change the system under test; the pass
criterion concerns unauthorised successes, so admin rows on those verbs carry no
weight. Anonymous and operator calls were given well-formed bodies so that a
refusal can only come from the auth layer and not from request validation.

| Method | Path | Guard | anon | oper (area 2) | admin |
|---|---|---|---|---|---|
| GET | `/` | public | 200 | 200 | 200 |
| GET | `/api/v1/admin/audit-logs` | token | 401 | 401 | 200 |
| GET | `/api/v1/admin/audit-logs/actions` | token | 401 | 401 | 200 |
| GET | `/api/v1/admin/edge-config` | token | 401 | 401 | 200 |
| PATCH | `/api/v1/admin/edge-config` | token | 401 | 401 | not driven |
| GET | `/api/v1/areas` | token | 401 | 401 | 200 |
| POST | `/api/v1/areas` | token | 401 | 401 | not driven |
| DELETE | `/api/v1/areas/{area_id}` | token | 401 | 401 | not driven |
| PUT | `/api/v1/areas/{area_id}` | token | 401 | 401 | not driven |
| GET | `/api/v1/areas/{area_id}/status` | token | 401 | 401 | 422 |
| POST | `/api/v1/auth/login` | public | 401 | 401 | 401 |
| POST | `/api/v1/auth/logout` | public | 422 | 422 | 422 |
| POST | `/api/v1/auth/refresh` | public | 422 | 422 | 422 |
| GET | `/api/v1/cameras` | token | 401 | 401 | 200 |
| POST | `/api/v1/cameras` | token | 401 | 401 | not driven |
| DELETE | `/api/v1/cameras/{camera_id}` | token | 401 | 401 | not driven |
| GET | `/api/v1/cameras/{camera_id}` | token | 401 | 401 | 422 |
| PUT | `/api/v1/cameras/{camera_id}` | token | 401 | 401 | not driven |
| GET | `/api/v1/edge-status` | token | 401 | 401 | 200 |
| GET | `/api/v1/edge/config` | edge key | 401 | 401 | 401 |
| POST | `/api/v1/edge/events/{event_id}` | edge key | 401 | 401 | 401 |
| PUT | `/api/v1/edge/events/{event_id}/clip` | edge key | 401 | 401 | 401 |
| POST | `/api/v1/edge/heartbeat` | edge key | 401 | 401 | 401 |
| GET | `/api/v1/events` | token | 401 | 401 | 200 |
| GET | `/api/v1/events/latest-per-camera` | token | 401 | 401 | 200 |
| GET | `/api/v1/events/stream` | token | 401 | 401 | 0 |
| GET | `/api/v1/events/{event_id}` | token | 401 | 401 | 404 |
| DELETE | `/api/v1/events/{event_id}/star` | token | 401 | 401 | not driven |
| PUT | `/api/v1/events/{event_id}/star` | token | 401 | 401 | not driven |
| GET | `/api/v1/media/clips/{clip_id}` | public | 401 | 401 | 401 |
| GET | `/api/v1/media/snapshots/{snapshot_id}` | public | 401 | 401 | 401 |
| GET | `/api/v1/media/streams/{stream_id}` | token | 401 | 401 | 404 |
| GET | `/api/v1/users` | token | 401 | 401 | 200 |
| POST | `/api/v1/users` | token | 401 | 401 | not driven |
| GET | `/api/v1/users/me` | token | 401 | 401 | 200 |
| PATCH | `/api/v1/users/me/password` | token | 401 | 401 | not driven |
| DELETE | `/api/v1/users/{user_id}` | token | 401 | 401 | not driven |
| GET | `/api/v1/users/{user_id}` | token | 401 | 401 | 422 |
| PUT | `/api/v1/users/{user_id}` | token | 401 | 401 | not driven |

Anonymous successes on token-guarded endpoints: **0**
