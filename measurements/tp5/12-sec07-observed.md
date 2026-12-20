# VT-S07.1c and VT-S07.2 observed

## VT-S07.1 sub-case c

login -> 200
- protected call immediately after login: **200**
- the same call after 75s: **401**
- verdict: **PASS** (expected 401)

## VT-S07.2

- A1 logout with the session's refresh token: **204**
- A2 the same refresh token presented to /auth/refresh after logout: **401** (expected 401)
- A3 the still-unexpired access token on a protected endpoint after logout: **200**
- B1 refresh session B, obtaining a rotated pair: **200**
- B2 the old, rotated refresh token reused: **401** (expected 401)
- B3 the new refresh token from B1, after the reuse in B2: **401** (expected 401 if reuse ends all sessions)
- B4 session C's refresh token, a different session of the same user: **401** (expected 401)

### Verdict

- logout revokes the server-side session: **yes** (A2 = 401)
- a rotated refresh token is refused on reuse: **yes** (B2 = 401)
- reuse ends that user's remaining sessions: **yes** (B3 = 401, B4 = 401)
- an access token issued before logout still served a protected resource: **yes** (A3 = 200)

**PASS** against the pass criterion as specified, which asks for three things and
gets all three: logout revokes the server-side session, the reuse attempt is refused,
and reuse ends that user's remaining sessions.

### Correction to an earlier verdict in this file

A first pass recorded this case as PARTIAL by adding the A3 result to the pass
condition. That was wrong. VT-S07.2 as written in `sections/testing.tex` names three
measurands and A3 is not among them, so failing the case on A3 would be failing it
against a criterion invented after the fact. The case passes. A3 is carried as a
separate finding below, which is where a result outside the specified criterion
belongs.

### Finding F-2: an access token outlives the logout that revoked its session

A3 returned **200**. The access token issued before logout still served a protected
resource afterwards. This was predicted in `11-sec07-expected.md` before the run from
reading `api/app/deps.py`, where `get_current_user` validates the token's claims and
loads the user row without consulting any revocation list.

The exposure is bounded by `ACCESS_TOKEN_MINUTES`, which TC-2 set to 1 for this run
and which is longer by default, so the size of the window is a configuration choice
rather than a defect in the session design. SEC-07 requires dashboard access to be
restricted to "authenticated users with valid sessions", and for the length of that
window a caller whose session has been revoked still holds access. Whether that
satisfies SEC-07 is a judgement for the group; the measurement is recorded here and
the default value of the setting decides the size of it.
