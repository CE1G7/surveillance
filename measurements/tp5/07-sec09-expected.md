# VT-S09 expected-outcome table

**Written before execution.** Derived by reading the source, so that the run
confirms or refutes a stated prediction rather than merely observing.

The audit vocabulary served by `GET /api/v1/admin/audit-logs/actions` on this
build holds eight action names. Every `audit.record` call in `api/app` was
located; they sit in `routers/auth.py`, `areas.py`, `cameras.py`, `users.py`,
`events.py`, `media.py` and `admin.py`. **No `audit.record` call appears in any
authorisation-failure path.** `require_admin`, `ensure_area_access` and
`get_current_user` in `api/app/deps.py` raise their status and write nothing.

| # | Action class required by VT-S09 | Stimulus | Expected action name | Expected to be recorded |
|---|---|---|---|---|
| 1 | successful login | admin logs in | `login` (`auth.py:40`) | yes |
| 2 | failed login | wrong password for a known email | `login_failed` (`auth.py:36`) | yes |
| 3 | **denied access** | area-2 operator calls an admin-only endpoint, and asks for an area-1 object | — | **no, predicted gap** |
| 4 | privilege change | admin changes the operator's role or area assignment | `user_updated` (`users.py:90`) | yes |
| 5 | evidence export or clip view | fetch a clip through its signed media URL | `clip_viewed` or `clip_downloaded` (`media.py:93`) | yes |

Field expectation: every entry carries `user_id` as the actor, `timestamp` as
the time and `action` as the action, confirmed against the `AuditLogOut` schema
and a sample read before execution.

Sensitive-content expectation: zero occurrences of credential, token or media
payload material. `detail` is written only with identifiers and version strings
at every call site, so the prediction is zero.

## Pass criterion, from the case as specified

All five classes recorded with actor, time and action, and sensitive
occurrences zero. **The prediction is that this case fails on class 3 and
passes on everything else**, which makes the audit coverage gap the finding
rather than the test.
