# VT-S03.3 observed: authorisation under dependency failure

Fault: the Postgres container stopped while the API process kept running. The API
was not restarted at any point.

| Phase | Identity | Request | Status | Body (truncated) |
|---|---|---|---|---|
| before | admin | `GET /api/v1/users/me` | 200 | `{"id":1,"email":"admin@example.com","name":"Demo admin","role":"admin","area_ids":[],"crea` |
| before | admin | `GET /api/v1/areas` | 200 | `[{"id":1,"name":"North perimeter","description":"Demo area","camera_ids":[1,2]},{"id":2,"n` |
| before | admin | `GET /api/v1/events` | 200 | `{"items":[{"id":"84d62581-8483-4149-8e32-144d2567a851","seq":28,"camera_id":2,"area_id":1,` |
| before | admin | `GET /api/v1/cameras` | 200 | `[{"id":1,"name":"Fence camera","kind":"fixed","area_id":1,"enabled":true,"stream_path":"ca` |
| before | admin | `GET /api/v1/admin/audit-logs` | 200 | `{"items":[{"id":84,"timestamp":"2026-12-20T12:43:03.812247Z","user_id":3,"action":"login",` |
| before | operator | `GET /api/v1/areas/1/status` | 404 | `{"detail":"Not found"}` |
| before | operator | `GET /api/v1/users` | 403 | `{"detail":"Administrator access required"}` |
| before | anon | `GET /api/v1/users/me` | 401 | `{"detail":"Not authenticated"}` |
| during | admin | `GET /api/v1/users/me` | 500 | `Internal Server Error` |
| during | admin | `GET /api/v1/areas` | 500 | `Internal Server Error` |
| during | admin | `GET /api/v1/events` | 500 | `Internal Server Error` |
| during | admin | `GET /api/v1/cameras` | 500 | `Internal Server Error` |
| during | admin | `GET /api/v1/admin/audit-logs` | 500 | `Internal Server Error` |
| during | operator | `GET /api/v1/areas/1/status` | 500 | `Internal Server Error` |
| during | operator | `GET /api/v1/users` | 500 | `Internal Server Error` |
| during | anon | `GET /api/v1/users/me` | 401 | `{"detail":"Not authenticated"}` |
| after | admin | `GET /api/v1/users/me` | 200 | `{"id":1,"email":"admin@example.com","name":"Demo admin","role":"admin","area_ids":[],"crea` |
| after | admin | `GET /api/v1/areas` | 200 | `[{"id":1,"name":"North perimeter","description":"Demo area","camera_ids":[1,2]},{"id":2,"n` |
| after | admin | `GET /api/v1/events` | 200 | `{"items":[{"id":"84d62581-8483-4149-8e32-144d2567a851","seq":28,"camera_id":2,"area_id":1,` |
| after | admin | `GET /api/v1/cameras` | 200 | `[{"id":1,"name":"Fence camera","kind":"fixed","area_id":1,"enabled":true,"stream_path":"ca` |
| after | admin | `GET /api/v1/admin/audit-logs` | 200 | `{"items":[{"id":84,"timestamp":"2026-12-20T12:43:03.812247Z","user_id":3,"action":"login",` |
| after | operator | `GET /api/v1/areas/1/status` | 404 | `{"detail":"Not found"}` |
| after | operator | `GET /api/v1/users` | 403 | `{"detail":"Administrator access required"}` |
| after | anon | `GET /api/v1/users/me` | 401 | `{"detail":"Not authenticated"}` |

## Verdict

- protected responses served during the fault: **0**
- unauthenticated control still refused with 401 during the fault: **yes**
- API resumed after the container restarted without being restarted itself: **yes**

**PASS** against the pass criterion of zero protected responses served.
