# VT-S03.1 operator column, re-driven with the real area-scoped operator

The first matrix run carried an invalid operator column: the account creation had
failed with 422 and the column repeated the anonymous identity. It is re-driven here
against operator id 3, role operator, `area_ids [2]`, confirmed by `GET /users/me`.
Path parameters bind to **area 1** objects, which that operator is not assigned to.

| Method | Path | Guard | oper (area 2) |
|---|---|---|---|
| GET | `/` | public | 200 |
| GET | `/api/v1/admin/audit-logs` | token | 403 |
| GET | `/api/v1/admin/audit-logs/actions` | token | 403 |
| GET | `/api/v1/admin/edge-config` | token | 403 |
| PATCH | `/api/v1/admin/edge-config` | token | 403 |
| GET | `/api/v1/areas` | token | 200 |
| POST | `/api/v1/areas` | token | 403 |
| DELETE | `/api/v1/areas/{area_id}` | token | 403 |
| PUT | `/api/v1/areas/{area_id}` | token | 403 |
| GET | `/api/v1/areas/{area_id}/status` | token | 404 |
| POST | `/api/v1/auth/login` | public | 422 |
| POST | `/api/v1/auth/logout` | public | 422 |
| POST | `/api/v1/auth/refresh` | public | 422 |
| GET | `/api/v1/cameras` | token | 200 |
| POST | `/api/v1/cameras` | token | 403 |
| DELETE | `/api/v1/cameras/{camera_id}` | token | 403 |
| GET | `/api/v1/cameras/{camera_id}` | token | 404 |
| PUT | `/api/v1/cameras/{camera_id}` | token | 403 |
| GET | `/api/v1/edge-status` | token | 200 |
| GET | `/api/v1/edge/config` | edge key | 401 |
| POST | `/api/v1/edge/events/{event_id}` | edge key | 401 |
| PUT | `/api/v1/edge/events/{event_id}/clip` | edge key | 401 |
| POST | `/api/v1/edge/heartbeat` | edge key | 401 |
| GET | `/api/v1/events` | token | 200 |
| GET | `/api/v1/events/latest-per-camera` | token | 200 |
| GET | `/api/v1/events/stream` | token | 0 |
| GET | `/api/v1/events/{event_id}` | token | 404 |
| DELETE | `/api/v1/events/{event_id}/star` | token | 404 |
| PUT | `/api/v1/events/{event_id}/star` | token | 404 |
| GET | `/api/v1/media/clips/{clip_id}` | public | 401 |
| GET | `/api/v1/media/snapshots/{snapshot_id}` | public | 401 |
| GET | `/api/v1/media/streams/{stream_id}` | token | 404 |
| GET | `/api/v1/users` | token | 403 |
| POST | `/api/v1/users` | token | 403 |
| GET | `/api/v1/users/me` | token | 200 |
| PATCH | `/api/v1/users/me/password` | token | 204 |
| DELETE | `/api/v1/users/{user_id}` | token | 403 |
| GET | `/api/v1/users/{user_id}` | token | 403 |
| PUT | `/api/v1/users/{user_id}` | token | 403 |

Operator successes on area-1 objects: **0**
