# VT-S07.1 sub-case c and VT-S07.2, expected-outcome table

**Written before execution.** Test configuration TC-2 reapplied:
`ACCESS_TOKEN_MINUTES=1` in `api/.env`, API restarted. Recorded again because
the setting was reverted after the first session and has now been set a second
time. It shortens how long an access token stays valid and does not change how
expiry is decided.

## VT-S07.1 sub-case c, expired session

| Step | Expected |
|---|---|
| login, then call a protected endpoint at once | 2xx |
| wait past the access-token lifetime, then repeat | 401, no protected body |

## VT-S07.2, server-side logout and session reuse

The case has three measurands: the outcome of the continued session, the
outcome of the reuse attempt, and the state of that user's remaining sessions.

| Step | Expected | Basis |
|---|---|---|
| A1 log out with the session's refresh token | 2xx | `POST /api/v1/auth/logout` takes `refresh_token` |
| A2 present the same refresh token to `/auth/refresh` | 401, the server-side session is gone | logout is specified to revoke on the server |
| A3 present the still-unexpired **access** token to a protected endpoint | **open question**, see below | a bearer JWT is self-contained and the build shows no deny-list |
| B1 refresh session B, obtaining a rotated pair | 2xx | |
| B2 present the **old**, now rotated refresh token | 401 | |
| B3 present the **new** refresh token from B1 after the reuse in B2 | 401, because reuse must end all of that user's sessions | the vocabulary carries `refresh_token_reuse`, so detection exists |
| B4 present session C's refresh token, a different session of the same user | 401, same reason | |

### The open question in A3, stated before the run

`get_current_user` validates the token's claims and loads the user row. Nothing
in `api/app/deps.py` consults a revocation list, so an access token issued
before logout is expected to keep working until it expires. If that is what the
run shows, it is a real property of the build and not a test artefact, and the
pass criterion of VT-S07.2 is only partly met: logout would revoke the refresh
family but not the access token already in the caller's hands. The window is
bounded by `ACCESS_TOKEN_MINUTES`, which is 1 under TC-2 and longer by default,
so the size of the exposure is a configuration choice.

This prediction is written down before execution precisely so that the result
cannot be presented afterwards as if it had been expected either way.
