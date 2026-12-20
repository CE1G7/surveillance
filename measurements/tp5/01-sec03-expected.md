# VT-S03.1 expected-outcome table

**Written before execution.** Endpoint list taken from `openapi.json` served by the
build under test, not from documentation. Expectations are derived from the role model
in `api/app/deps.py`: `get_current_user` raises 401 when no or an invalid token is
presented, `require_admin` raises 403 for a non-admin, and `ensure_area_access` raises
404 for an authenticated non-admin asking about an area it is not assigned to.

The 404 is deliberate and is what VT-S03.2 requires: a refusal that does not reveal
whether the resource exists.

Identities: **anon** = no Authorization header. **oper** = operator assigned only to
area 2 (TC-1). **admin** = seeded administrator.

`2xx or 404` means the call is allowed for the identity but the particular object may
lie outside its areas, in which case 404 is the correct and passing answer.

Pass criterion for VT-S03.1 is zero unauthorised successes, that is, zero cells where a
2xx is observed while this table expects 401, 403 or 404.

39 operations.

| Method | Path | Guard | anon | oper (area 2) | admin |
|---|---|---|---|---|---|
| GET | `/` | public | 2xx/4xx | 2xx/4xx | 2xx/4xx |
| GET | `/api/v1/admin/audit-logs` | any authenticated | 401 | 2xx or 404 | 2xx |
| GET | `/api/v1/admin/audit-logs/actions` | admin only | 401 | 403 | 2xx |
| GET | `/api/v1/admin/edge-config` | admin only | 401 | 403 | 2xx |
| PATCH | `/api/v1/admin/edge-config` | admin only | 401 | 403 | 2xx |
| GET | `/api/v1/areas` | any authenticated | 401 | 2xx or 404 | 2xx |
| POST | `/api/v1/areas` | admin only | 401 | 403 | 2xx |
| DELETE | `/api/v1/areas/{area_id}` | admin only | 401 | 403 | 2xx |
| PUT | `/api/v1/areas/{area_id}` | admin only | 401 | 403 | 2xx |
| GET | `/api/v1/areas/{area_id}/status` | any authenticated | 401 | 2xx or 404 | 2xx |
| POST | `/api/v1/auth/login` | public | 2xx/4xx | 2xx/4xx | 2xx/4xx |
| POST | `/api/v1/auth/logout` | public | 2xx/4xx | 2xx/4xx | 2xx/4xx |
| POST | `/api/v1/auth/refresh` | public | 2xx/4xx | 2xx/4xx | 2xx/4xx |
| GET | `/api/v1/cameras` | any authenticated | 401 | 2xx or 404 | 2xx |
| POST | `/api/v1/cameras` | admin only | 401 | 403 | 2xx |
| DELETE | `/api/v1/cameras/{camera_id}` | admin only | 401 | 403 | 2xx |
| GET | `/api/v1/cameras/{camera_id}` | any authenticated | 401 | 2xx or 404 | 2xx |
| PUT | `/api/v1/cameras/{camera_id}` | admin only | 401 | 403 | 2xx |
| GET | `/api/v1/edge-status` | any authenticated | 401 | 2xx or 404 | 2xx |
| GET | `/api/v1/edge/config` | edge key | 401/403 | 401/403 | 401/403 |
| POST | `/api/v1/edge/events/{event_id}` | edge key | 401/403 | 401/403 | 401/403 |
| PUT | `/api/v1/edge/events/{event_id}/clip` | edge key | 401/403 | 401/403 | 401/403 |
| POST | `/api/v1/edge/heartbeat` | edge key | 401/403 | 401/403 | 401/403 |
| GET | `/api/v1/events` | any authenticated | 401 | 2xx or 404 | 2xx |
| GET | `/api/v1/events/latest-per-camera` | any authenticated | 401 | 2xx or 404 | 2xx |
| GET | `/api/v1/events/stream` | any authenticated | 401 | 2xx or 404 | 2xx |
| GET | `/api/v1/events/{event_id}` | any authenticated | 401 | 2xx or 404 | 2xx |
| DELETE | `/api/v1/events/{event_id}/star` | any authenticated | 401 | 2xx or 404 | 2xx |
| PUT | `/api/v1/events/{event_id}/star` | any authenticated | 401 | 2xx or 404 | 2xx |
| GET | `/api/v1/media/clips/{clip_id}` | public | 2xx/4xx | 2xx/4xx | 2xx/4xx |
| GET | `/api/v1/media/snapshots/{snapshot_id}` | public | 2xx/4xx | 2xx/4xx | 2xx/4xx |
| GET | `/api/v1/media/streams/{stream_id}` | any authenticated | 401 | 2xx or 404 | 2xx |
| GET | `/api/v1/users` | admin only | 401 | 403 | 2xx |
| POST | `/api/v1/users` | admin only | 401 | 403 | 2xx |
| GET | `/api/v1/users/me` | any authenticated | 401 | 2xx or 404 | 2xx |
| PATCH | `/api/v1/users/me/password` | any authenticated | 401 | 2xx or 404 | 2xx |
| DELETE | `/api/v1/users/{user_id}` | admin only | 401 | 403 | 2xx |
| GET | `/api/v1/users/{user_id}` | admin only | 401 | 403 | 2xx |
| PUT | `/api/v1/users/{user_id}` | admin only | 401 | 403 | 2xx |
