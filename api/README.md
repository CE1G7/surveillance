# API application
## To run:

1. Make a copy of ".env.example" and rename it to ".env"

1. Start the database with ```docker compose up -d```

1. Make a Python virtual environment with ```python -m venv venv```

1. Enter the venv:

    * Linux and macOS: ```source venv/bin/activate```
    * Windows: ```venv\Scripts\activate```

1. Install the requirements: ```pip install -r requirements.txt```

1. Start the api with ```fastapi run app/main.py```

Startup applies the checked-in Alembic migrations. You can apply them ahead of startup with
`alembic upgrade head`. An older database created directly by the demo setup may have tables
but no Alembic revision. After verifying that its schema matches `0001_initial_schema`, baseline
it with `alembic stamp 0001_initial_schema`, then run `alembic upgrade head`.

## Seeding the DB

- Create only an admin account with ```python -m app.db_setup --admin-only```

**OR**

- Seed demo data with ```python -m app.db_setup```

## Integration tests

From `api/`, run the suite against a PostgreSQL test database:

```sh
TEST_DATABASE_URL=postgresql+psycopg://user:password@localhost/testdb python -m unittest discover -s tests -v
```

The test user needs permission to create a schema. The suite applies migrations to a fresh,
temporary schema and removes it when finished.

## Security

### Authentication
- **Passwords** are hashed with Argon2id and never stored or logged in plain text. Login errors are generic, and an unknown email takes the same time as a wrong password, so accounts can't be enumerated.
- **Access tokens** are short-lived JWTs (15 minutes, HS256, algorithm pinned). Token types (access, refresh, media, stream) can't be used in place of each other.
- **Refresh tokens** have a server-side record and are single use: every refresh issues a new pair. Reusing an old token ends all of that user's sessions. Logout and password changes revoke them.
- **Edge device** requests need a shared secret in the `X-Edge-Key` header (compared in constant time).

### Authorization
- Enforced on the server for every request. The user is loaded from the database each time, so a deleted user, a changed role or changed area assignments take effect at once.
- Two roles: **operator** (view alerts, streams and clips) and **admin** (also manage users, areas, cameras, and edge detection settings, and read audit logs).
- Users only see data from the **areas they are assigned to**. Resources outside them return 404, so their existence isn't revealed.
- Admins can't delete themselves or remove their own admin role.

### Data protection
- Camera URLs (which can contain credentials) are **encrypted at rest** (Fernet) and returned only to admins and the edge device.
- Clips and snapshots are served only through **signed, short-lived URLs** (15 minutes), each valid for one file. Access is re-checked on every request.
- Stream access uses short-lived tokens (5 minutes) signed with a separate secret.
- Secrets come from environment variables or `.env`. The app refuses to start if a required one is missing.

### Auditing
- Logins and failed logins, refresh-token reuse, password changes, user/area/camera changes, stream access and clip views are written to the audit log (admin-only).

### Input handling
- All requests are validated by Pydantic schemas. Database access uses SQLAlchemy with parameterised queries.
- Uploads are size-limited and type-checked, streamed to a temporary file and moved into place when complete. Storage keys are built from UUIDs, never from user input.
- Edge events are idempotent (client-generated UUID), so retries after an outage never create duplicates.

# Endpoints:
## Auth

| Method | Endpoint | Notes |
| --- | --- | --- |
| `POST` | `/api/v1/auth/login` |  |
| `POST` | `/api/v1/auth/refresh` |  |
| `POST` | `/api/v1/auth/logout` | Revokes the refresh token server-side |

## Users

| Method | Endpoint | Access |
| --- | --- | --- |
| `GET` | `/api/v1/users/me` | User |
| `PATCH` | `/api/v1/users/me/password` | User |
| `GET` | `/api/v1/users` | Admin |
| `POST` | `/api/v1/users` | Admin |
| `GET` | `/api/v1/users/{id}` | Admin |
| `PUT` | `/api/v1/users/{id}` | Admin |
| `DELETE` | `/api/v1/users/{id}` | Admin |

## Areas

> **Scope:** Specifies what cameras are in the area; each user is assigned an area.

| Method | Endpoint | Access |
| --- | --- | --- |
| `GET` | `/api/v1/areas` | User |
| `GET` | `/api/v1/areas/{id}/status` | User |
| `POST` | `/api/v1/areas` | Admin |
| `PUT` | `/api/v1/areas/{id}` | Admin |
| `DELETE` | `/api/v1/areas/{id}` | Admin |

## Cameras

> **Authorization:** Server-side validation based on the user's assigned area.

| Method | Endpoint | Access |
| --- | --- | --- |
| `GET` | `/api/v1/cameras` | User |
| `GET` | `/api/v1/cameras/{id}` | User |
| `POST` | `/api/v1/cameras` | Admin |
| `PUT` | `/api/v1/cameras/{id}` | Admin |
| `DELETE` | `/api/v1/cameras/{id}` | Admin |

## Events

> **Authorization:** Server-side validation based on the user's assigned area.

| Method | Endpoint | Notes |
| --- | --- | --- |
| `GET` | `/api/v1/events?from&to&area_id` | Filter by time range, area, `camera_id`, `min_confidence` (0–1, inclusive), `starred`, or `has_clip`; newest detections first |
| `GET` | `/api/v1/events/{id}` |  |
| `PUT` | `/api/v1/events/{id}/star` | Acknowledge the event (`starred=true`) |
| `DELETE` | `/api/v1/events/{id}/star` | Mark the event as new (`starred=false`) |
| `GET` | `/api/v1/events/stream` | Server-Sent Events (SSE) |
| `GET` | `/api/v1/events/latest-per-camera` | Latest visible event per camera, by detection time then sequence |

Each status change records `event_acknowledged` or `event_unacknowledged` in the audit
log with the acting user, timestamp, area, event ID, and camera ID. Repeating a request
without changing the status creates no additional entry.

## Media

> **Authorization:** Server-side validation based on the user's assigned area.

| Method | Endpoint |
| --- | --- |
| `GET` | `/api/v1/media/streams/{id}` | Returns `404` for disabled cameras; recorded media remains available |
| `GET` | `/api/v1/media/clips/{id}?token=…` |
| `GET` | `/api/v1/media/snapshots/{id}` |

Append `&download=true` to the signed clip URL to download the original MP4 as
`camera-{camera_id}_YYYY-MM-DD_HH-MM-SS.mp4` (UTC detection time). The audit log
records the download request as `clip_downloaded` instead of `clip_viewed`.

## Edge

### Shared status

`GET /api/v1/edge-status` returns the edge's online state, last heartbeat, reported uptime,
and per-camera streaming status. Operators see only cameras in their assigned areas.
Administrators also get a `configuration` object with the server and device versions, the
last configuration update, and `sync_status` (`in_sync`, `pending`, `offline`, or `unknown`).
Uptime and streaming values are `null` when the edge is offline. The area-specific status
endpoint remains available.

### Admin audit log

`GET /api/v1/admin/audit-logs` returns a newest-first page of audit entries, including
activity without an area. Optional filters: `action`, `user_id`, `area_id`, `from`
(inclusive timestamp), `to` (exclusive timestamp). Use `page` and `limit` for pagination.
For a single area, use `GET /api/v1/admin/audit-logs?area_id={id}`. An unknown area ID
returns an empty page.

`GET /api/v1/admin/audit-logs/actions` lists distinct recorded actions.
Both routes require an administrator access token.

### Admin detection settings

| Method | Endpoint | Notes |
| --- | --- | --- |
| `GET` | `/api/v1/admin/edge-config` | Read editable detection settings, `version`, and `updated_at` |
| `PATCH` | `/api/v1/admin/edge-config` | Update one or more detection settings |

Both routes require an administrator access token. To change only the confidence threshold, send
`{"detection":{"confidence_threshold":0.65}}`. Omitted fields keep their current values.
`confidence_threshold` is between `0` and `1`, `cooldown_seconds` is a nonnegative integer, and
`min_frames` is a positive integer. An actual change bumps the configuration version and records
an `edge_config_updated` audit entry. The edge sees the new version through its heartbeat and
fetches it from `/api/v1/edge/config`. Camera credentials and media retention are outside this admin endpoint.

### Evidence retention

Fresh installations default to 7 days.

Administrators can use **Administration → Retention** or `GET` and `PATCH`
`/api/v1/admin/retention`. The request and response format is `{"retention_days":7}`.
The system-wide period must be an integer from 1 to 365 days. Changes increment the
edge configuration version and record `retention_updated` with the old and new values.

The API runs cleanup on startup and hourly thereafter. An event expires when its UTC
`detected_at` is at least the configured number of days old. The current policy applies
to existing events, including starred events. Cleanup permanently removes snapshots,
clips and event records, keeping shared files until the last reference expires.
Audit logs are separate: `retention_cleanup` records batch totals and
`retention_cleanup_failed` records the number of events to retry next run.

### Edge device API

| Method | Endpoint |
| --- | --- |
| `GET` | `/api/v1/edge/config` |
| `POST` | `/api/v1/edge/heartbeat` |
| `POST` | `/api/v1/edge/events/{uuid}` |
| `PUT` | `/api/v1/edge/events/{uuid}/clip` |

# Schemas:

### `Role` (Enum)

`operator` | `admin`

### `CameraKind` (Enum)

`fixed` | `drone`

### `BBox`

| Field | Type | Notes |
| --- | --- | --- |
| `x` | `float` | X coordinate |
| `y` | `float` | Y coordinate |
| `w` | `float` | Width |
| `h` | `float` | Height |

### `Zone`

| Field | Type | Notes |
| --- | --- | --- |
| `id` | `string | null` | Zone ID |
| `name` | `string` | Zone name |
| `polygon` | `array[[x, y]]` | Array of 2D coordinates normalized to 0..1 |

---

## Auth

### `LoginRequest`

| Field | Type | Notes |
| --- | --- | --- |
| `email` | `string` | Format: email |
| `password` | `string` |  |

### `RefreshRequest`

| Field | Type | Notes |
| --- | --- | --- |
| `refresh_token` | `string` |  |

### `TokenPair`

| Field | Type | Notes |
| --- | --- | --- |
| `access_token` | `string` |  |
| `refresh_token` | `string` |  |
| `token_type` | `string` | Default: `"bearer"` |
| `expires_in` | `integer` | Duration in seconds |

---

## Users

### `UserOut`

| Field | Type | Notes |
| --- | --- | --- |
| `id` | `integer` |  |
| `email` | `string` |  |
| `name` | `string` |  |
| `role` | `Role` | `operator` | `admin` |
| `area_ids` | `array[integer]` | Assigned area IDs |
| `created_at` | `datetime` |  |

### `UserCreate`

| Field | Type | Notes |
| --- | --- | --- |
| `email` | `string` | Format: email |
| `name` | `string` |  |
| `password` | `string` | Minimum length: 8 |
| `role` | `Role` | Default: `"operator"` |
| `area_ids` | `array[integer]` | Default: `[]` |

### `UserUpdate`

| Field | Type | Notes |
| --- | --- | --- |
| `email` | `string` | Format: email |
| `name` | `string` |  |
| `role` | `Role` |  |
| `area_ids` | `array[integer]` |  |
| `password` | `string | null` | Optional; minimum length: 8 |

### `PasswordChange`

| Field | Type | Notes |
| --- | --- | --- |
| `current_password` | `string` |  |
| `new_password` | `string` | Minimum length: 8 |

---

## Areas

### `AreaIn`

| Field | Type | Notes |
| --- | --- | --- |
| `name` | `string` |  |
| `description` | `string / null` |  |

### `AreaOut`

| Field | Type | Notes |
| --- | --- | --- |
| `id` | `integer` |  |
| `name` | `string` |  |
| `description` | `string / null` |  |
| `camera_ids` | `array[integer]` |  |

### `AreaStatus`

| Field | Type | Notes |
| --- | --- | --- |
| `area_id` | `integer` |  |
| `edge_online` | `boolean` |  |
| `last_heartbeat` | `datetime / null` |  |
| `cameras` | `array[AreaCameraStatus]` |  |

### `AreaCameraStatus`

| Field | Type | Notes |
| --- | --- | --- |
| `camera_id` | `integer` |  |
| `name` | `string` |  |
| `streaming` | `boolean / null` |  |

### `AuditLogOut`

| Field | Type | Notes |
| --- | --- | --- |
| `id` | `integer` |  |
| `timestamp` | `datetime` |  |
| `user_id` | `integer / null` |  |
| `action` | `string` |  |
| `area_id` | `integer / null` |  |
| `detail` | `string / null` |  |

---

## Cameras

### `CameraIn`

| Field | Type | Notes |
| --- | --- | --- |
| `name` | `string` |  |
| `kind` | `CameraKind` | Default: `"fixed"` |
| `area_id` | `integer` |  |
| `rtsp_url` | `string / null` |  |
| `enabled` | `boolean` | Default: `true` |
| `zones` | `array[Zone]` | Default: `[]` |

### `CameraOut`

| Field | Type | Notes |
| --- | --- | --- |
| `id` | `integer` |  |
| `name` | `string` |  |
| `kind` | `CameraKind` |  |
| `area_id` | `integer` |  |
| `enabled` | `boolean` |  |
| `stream_path` | `string` |  |
| `zones` | `array[Zone]` |  |
| `rtsp_url` | `string / null` |  |
| `created_at` | `datetime` |  |

---

## Events

### `EventOut`

| Field | Type | Notes |
| --- | --- | --- |
| `id` | `uuid` |  |
| `seq` | `integer` |  |
| `camera_id` | `integer` |  |
| `area_id` | `integer` |  |
| `detected_at` | `datetime` |  |
| `received_at` | `datetime` |  |
| `confidence` | `float` | `0.0` .. `1.0` |
| `bbox` | `BBox / null` |  |
| `zone_id` | `string / null` |  |
| `config_version` | `integer` |  |
| `starred` | `boolean` |  |
| `has_clip` | `boolean` |  |
| `snapshot_url` | `string / null` |  |
| `clip_url` | `string / null` |  |

---

## Media

### `StreamAccess`

| Field | Type | Notes |
| --- | --- | --- |
| `stream_id` | `integer` |  |
| `camera_name` | `string` |  |
| `kind` | `CameraKind` |  |
| `local` | `StreamEndpoint` |  |
| `remote` | `StreamEndpoint` |  |

### `StreamEndpoint`

| Field | Type | Notes |
| --- | --- | --- |
| `whep_url` | `string` |  |
| `hls_url` | `string` |  |
| `token` | `string` |  |
| `expires_at` | `datetime` |  |
| `ready` | `boolean` | Default: `true` |

---

## Edge

### `EdgeConfig`

| Field | Type | Notes |
| --- | --- | --- |
| `version` | `integer` |  |
| `cameras` | `array[EdgeCameraConfig]` |  |
| `detection` | `DetectionSettings` |  |
| `retention_days` | `integer` |  |

### `EdgeCameraConfig`

| Field | Type | Notes |
| --- | --- | --- |
| `id` | `integer` |  |
| `name` | `string` |  |
| `kind` | `CameraKind` |  |
| `area_id` | `integer` |  |
| `enabled` | `boolean` |  |
| `rtsp_url` | `string / null` |  |
| `stream_path` | `string` |  |
| `zones` | `array[Zone]` |  |

### `DetectionSettings`

| Field | Type | Notes |
| --- | --- | --- |
| `confidence_threshold` | `float` | Default: `0.5` |
| `cooldown_seconds` | `integer` | Default: `20` |
| `min_frames` | `integer` | Default: `3` |

### `HeartbeatIn`

| Field | Type | Notes |
| --- | --- | --- |
| `config_version` | `integer / null` |  |
| `uptime_seconds` | `integer / null` |  |
| `cameras` | `array[HeartbeatCamera]` | Default: `[]` |

### `HeartbeatCamera`

| Field | Type | Notes |
| --- | --- | --- |
| `camera_id` | `integer` |  |
| `streaming` | `boolean` |  |

### `HeartbeatOut`

| Field | Type | Notes |
| --- | --- | --- |
| `server_time` | `datetime` |  |
| `latest_config_version` | `integer` |  |
| `config_changed` | `boolean` |  |

### `EdgeEventCreate`

| Field | Type | Notes |
| --- | --- | --- |
| `camera_id` | `integer` |  |
| `detected_at` | `datetime` |  |
| `confidence` | `float` | Min: `0.0`, Max: `1.0` |
| `bbox` | `BBox / null` |  |
| `zone_id` | `string / null` |  |
| `config_version` | `integer` |  |
| `snapshot_base64` | `string / null` |  |

### `EdgeEventAck`

| Field | Type | Notes |
| --- | --- | --- |
| `id` | `uuid` |  |
| `created` | `boolean` | `false` on retry/duplicate |
| `has_snapshot` | `boolean` |  |
| `has_clip` | `boolean` |  |
| `clip_upload_url` | `string` |  |

### `ClipAck`

| Field | Type | Notes |
| --- | --- | --- |
| `id` | `uuid` |  |
| `size_bytes` | `integer` |  |

---

## Pagination & System

### `Page[AuditLogOut]`

| Field | Type | Notes |
| --- | --- | --- |
| `items` | `array[AuditLogOut]` |  |
| `total` | `integer` |  |
| `page` | `integer` |  |
| `limit` | `integer` |  |

### `Page[EventOut]`

| Field | Type | Notes |
| --- | --- | --- |
| `items` | `array[EventOut]` |  |
| `total` | `integer` |  |
| `page` | `integer` |  |
| `limit` | `integer` |  |
