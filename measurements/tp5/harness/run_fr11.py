"""Execute VT-11.1 (FR-11 search and filter correctness).

The oracle reads the whole events table with one raw SELECT and applies the
filter predicates in Python. It deliberately does not call EventRepository,
which is the code under test; comparing that with itself could only agree.
"""
import json, os, sys, urllib.request, urllib.error
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "api"))
from sqlalchemy import text                      # noqa: E402
from app.config import database_url              # noqa: E402
from app.db import SessionLocal, init_engine     # noqa: E402

API = "http://127.0.0.1:8000"
OUT = Path(__file__).resolve().parents[1]
# Same default as api/app/db_setup.py, so no credential is written into this file.
PW = os.environ.get("SEED_PASSWORD", "string")


def call(method, path, token=None, body=None):
    req = urllib.request.Request(API + path, data=(json.dumps(body).encode() if body else None), method=method)
    if body: req.add_header("Content-Type", "application/json")
    if token: req.add_header("Authorization", "Bearer " + token)
    try:
        with urllib.request.urlopen(req, timeout=20) as r:
            return r.status, json.loads(r.read().decode())
    except urllib.error.HTTPError as e:
        raise SystemExit(f"{method} {path} -> HTTP {e.code}: {e.read().decode()[:300]}")


# LimitQ in api/app/deps.py is Query(ge=1, le=200), so there is no single-request
# "unpaged" read. A wide read is therefore pages of 200, which is still a
# different pagination from the 7-row read it is compared against.
WIDE = 200


def fetch_wide(qs, token):
    items, pg = [], 1
    while True:
        _, p = call("GET", f"/api/v1/events?limit={WIDE}&page={pg}&{qs}", token)
        items += p["items"]
        if not p["items"] or len(items) >= p["total"] or pg > 20:
            return items, p["total"]
        pg += 1


def iso(d):
    return d.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


# ---- oracle source: one raw read of the whole table ----
init_engine(database_url())
with SessionLocal() as s:
    rowsdb = s.execute(text(
        "select id, camera_id, area_id, detected_at, confidence, starred, clip_path from events"
    )).all()
TABLE = [dict(id=str(r[0]), camera_id=r[1], area_id=r[2],
              detected_at=r[3].astimezone(timezone.utc), confidence=float(r[4]),
              starred=bool(r[5]), clip_path=r[6]) for r in rowsdb]
print(f"oracle read {len(TABLE)} rows straight from the table")

# a stored timestamp to put the inclusive and exclusive bounds exactly on
anchor = sorted(TABLE, key=lambda e: e["detected_at"])[len(TABLE) // 2]["detected_at"]

D = lambda y, m, d: datetime(y, m, d, tzinfo=timezone.utc)
COMBOS = [
    (1,  {"area_id": 1}),
    (2,  {"camera_id": 2}),
    (3,  {"min_confidence": 0.72}),
    (4,  {"starred": "true"}),
    (5,  {"from": iso(D(2026, 12, 12))}),
    (6,  {"to": iso(D(2026, 12, 13))}),
    (7,  {"area_id": 1, "starred": "true"}),
    (8,  {"camera_id": 1, "min_confidence": 0.80}),
    (9,  {"area_id": 2, "has_clip": "true"}),
    (10, {"starred": "false", "has_clip": "false"}),
    (11, {"from": iso(D(2026, 12, 11)), "to": iso(D(2026, 12, 13))}),
    (12, {"camera_id": 3, "starred": "true"}),
    (13, {"min_confidence": 0.50, "has_clip": "true"}),
    (14, {"from": iso(anchor)}),
    (15, {"to": iso(anchor)}),
    (16, {"to": "2026-12-15"}),
    (17, {"min_confidence": 0.615}),
    (18, {"min_confidence": 1.0}),
    (19, {"camera_id": 999}),
    (20, {"area_id": 1, "camera_id": 3}),
]


def parse(v):
    # accept both a full timestamp and a bare date, exactly as the API's own parser does
    return datetime.fromisoformat(v.replace("Z", "+00:00")).replace(
        tzinfo=timezone.utc) if "T" in v else D(*[int(x) for x in v.split("-")])


def oracle(f):
    out = []
    for e in TABLE:
        if "area_id" in f and e["area_id"] != f["area_id"]: continue
        if "camera_id" in f and e["camera_id"] != f["camera_id"]: continue
        if "min_confidence" in f and not (e["confidence"] >= f["min_confidence"]): continue
        if "starred" in f and e["starred"] != (f["starred"] == "true"): continue
        if "has_clip" in f:
            if (e["clip_path"] is not None) != (f["has_clip"] == "true"): continue
        if "from" in f and not (e["detected_at"] >= parse(f["from"])): continue
        if "to" in f and not (e["detected_at"] < parse(f["to"])): continue
        out.append(e["id"])
    return set(out)


st, bd = call("POST", "/api/v1/auth/login", body={"email": "admin@example.com", "password": PW})
TOK = bd["access_token"]

T = ["# VT-11.1 observed", "",
     f"Oracle read {len(TABLE)} rows from the table with one raw SELECT and applied the",
     "filter predicates in Python, independently of the repository under test.", "",
     "| # | Filter | API total | oracle count | set diff | pages==unpaged | dupes across pages | verdict |",
     "|---|---|---|---|---|---|---|---|"]
fails = []
for n, f in COMBOS:
    qs = "&".join(f"{k}={v}" for k, v in f.items())
    exp = oracle(f)
    # wide read
    wide, total = fetch_wide(qs, TOK)
    got_unpaged = {i["id"] for i in wide}
    # paged at 7
    seen, order, pg = set(), [], 1
    while True:
        stp, pp = call("GET", f"/api/v1/events?limit=7&page={pg}&{qs}", TOK)
        ids = [i["id"] for i in pp["items"]]
        order += ids
        seen |= set(ids)
        if not ids or len(seen) >= pp["total"] or pg > 60: break
        pg += 1
    dupes = len(order) - len(set(order))
    diff = exp ^ got_unpaged
    ok = (not diff) and total == len(exp) and seen == got_unpaged and dupes == 0
    if not ok: fails.append((n, qs, len(exp), total, len(diff), dupes))
    T.append(f"| {n} | `{qs}` | {total} | {len(exp)} | {len(diff)} | "
             f"{'yes' if seen == got_unpaged else '**no**'} | {dupes} | {'PASS' if ok else '**FAIL**'} |")
    print(f"  {n:2} {qs[:52]:52} api={total:4} oracle={len(exp):4} diff={len(diff):3} {'PASS' if ok else 'FAIL'}")

# the three named criteria, called out separately
anchor_id = next(e["id"] for e in TABLE if e["detected_at"] == anchor)
w2, _ = fetch_wide(f"from={iso(anchor)}", TOK)
incl = anchor_id in {i["id"] for i in w2}
w3, _ = fetch_wide(f"to={iso(anchor)}", TOK)
excl = anchor_id not in {i["id"] for i in w3}
w4, _ = fetch_wide("min_confidence=0.615", TOK)
at_thresh = [e for e in TABLE if abs(e["confidence"] - 0.615) < 1e-9]
thr_ok = all(e["id"] in {i["id"] for i in w4} for e in at_thresh)
last_day = [e for e in TABLE if D(2026, 12, 15) <= e["detected_at"] < D(2026, 12, 16)]
w5, _ = fetch_wide("to=2026-12-15", TOK)
day_ids = {i["id"] for i in w5}
raw_day_ok = all(e["id"] in day_ids for e in last_day)

# The dashboard does not send the selected end date unchanged. useEventSearch.ts
# advances it by one day (dayAfter) and sends it without an offset, which is the
# request actually formed when an operator picks 15 December. The criterion is
# about a selected date, so this is the request that decides it.
dash_to = "2026-12-16T00:00:00"
w6, dash_total = fetch_wide(f"to={dash_to}", TOK)
dash_ids = {i["id"] for i in w6}
day_ok = all(e["id"] in dash_ids for e in last_day)
# and the same window bounded on both sides, as the UI sends it
w7, _ = fetch_wide(f"from=2026-12-15&to={dash_to}", TOK)
window_ids = {i["id"] for i in w7}
window_ok = window_ids == {e["id"] for e in last_day}
T += ["", "## The criteria the case names, checked one by one", "",
      "| Criterion | Observed | Verdict |", "|---|---|---|",
      f"| zero set differences across all combinations | {len(fails)} combinations differ | "
      f"{'PASS' if not fails else '**FAIL**'} |",
      f"| reported totals equal true counts | checked per combination above | "
      f"{'PASS' if not any(x[2] != x[3] for x in fails) else '**FAIL**'} |",
      f"| page union equals the unpaged set, no duplicates | checked per combination above | "
      f"{'PASS' if not any(x[5] for x in fails) else '**FAIL**'} |",
      f"| a threshold equal to a stored confidence includes that event | "
      f"{len(at_thresh)} events at 0.615, all present: {thr_ok} | {'PASS' if thr_ok else '**FAIL**'} |",
      f"| a selected end date includes events occurring throughout that day, "
      f"for the request the dashboard forms | {len(last_day)} events on 15 December, "
      f"{len([e for e in last_day if e['id'] in dash_ids])} returned for `to={dash_to}` | "
      f"{'PASS' if day_ok else '**FAIL**'} |",
      f"| the same day bounded on both sides returns that day and nothing else | "
      f"{len(window_ids)} returned against {len(last_day)} stored | "
      f"{'PASS' if window_ok else '**FAIL**'} |",
      f"| (recorded, not a criterion) the raw end date sent unchanged | "
      f"{len([e for e in last_day if e['id'] in day_ids])} of {len(last_day)} returned for `to=2026-12-15` | "
      f"{'excludes the day, as the exclusive bound specifies' if not raw_day_ok else 'includes the day'} |",
      "", f"Bound behaviour, recorded for completeness: `from` equal to a stored timestamp "
      f"includes it ({incl}); `to` equal to a stored timestamp excludes it ({excl}), the bound being exclusive."]
verdict = "PASS" if (not fails and thr_ok and day_ok and window_ok) else "FAIL"
T += ["", "## Verdict", "", f"**{verdict}**", ""]
if fails:
    T.append("Combinations that differ:")
    for n, qs, e, t_, d, du in fails:
        T.append(f"- {n} `{qs}`: oracle {e}, API total {t_}, symmetric difference {d}, duplicates {du}")
(OUT / "14-fr11-observed.md").write_text("\n".join(T) + "\n", encoding="utf-8")
print("\n".join(T[-14:]))
