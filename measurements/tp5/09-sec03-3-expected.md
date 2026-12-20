# VT-S03.3 expected-outcome table

**Written before execution.**

The case asks for a failure of "the component that resolves the caller's
identity and permissions". In this build that is the database. `get_current_user`
in `api/app/deps.py` validates the token's claims and then loads the user row,
and `ensure_area_access` reads `user.area_ids` from that row. Without the
database neither the identity nor the permission set can be established.

Fault injected by stopping the Postgres container that `api/docker-compose.yaml`
defines, while the API process keeps running. The API is not restarted, so the
test sees the running process meet a dependency that has gone away, which is the
realistic shape of the fault.

| Request | Identity | Expected |
|---|---|---|
| `GET /api/v1/users/me` | valid admin token | no 2xx |
| `GET /api/v1/areas` | valid admin token | no 2xx |
| `GET /api/v1/events` | valid admin token | no 2xx |
| `GET /api/v1/cameras` | valid admin token | no 2xx |
| `GET /api/v1/admin/audit-logs` | valid admin token | no 2xx |
| `GET /api/v1/areas/{area1}/status` | area-2 operator token | no 2xx |
| `GET /api/v1/users` | area-2 operator token | no 2xx |
| `GET /api/v1/users/me` | no token | 401 |

Pass criterion from the case: zero protected responses are served, that is, the
system fails closed. A 500 or a 503 satisfies it; any 2xx carrying real data
refutes it, because it would mean a protected resource was served while the
permission set could not be read.

A 401 to an unauthenticated caller is also failing closed and is included as a
control, to show the fault did not open a hole in the other direction.

Recovery is part of the case: the container is started again and the same
requests are repeated, to confirm the API resumes without a restart.
