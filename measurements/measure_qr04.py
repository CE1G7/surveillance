"""QR-04: edge -> API event delivery latency (received_at - detected_at).

Logs in as a dashboard user, pages through GET /api/v1/events, and writes one
row per event to a CSV. Seeded demo events have made-up timestamps, so pass
--since (the time the edge run started) to measure only real events.

    python measure_qr04.py --email user@example.com --password string --since 2026-12-09T16:23:00Z
"""
import argparse
import csv
import json
import math
import statistics
import sys
import urllib.parse
import urllib.request
from datetime import datetime


def call(method: str, url: str, token: str | None = None, body: dict | None = None) -> dict:
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, method=method)
    req.add_header("Content-Type", "application/json")
    if token:
        req.add_header("Authorization", f"Bearer {token}")
    with urllib.request.urlopen(req, timeout=10) as resp:
        return json.load(resp)


def parse_ts(s: str) -> datetime:
    return datetime.fromisoformat(s.replace("Z", "+00:00"))


def p95(values: list[float]) -> float:
    ordered = sorted(values)
    return ordered[max(0, math.ceil(0.95 * len(ordered)) - 1)]  # nearest-rank


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--api", default="http://localhost:8000")
    ap.add_argument("--email", required=True)
    ap.add_argument("--password", required=True)
    ap.add_argument("--since", help="only events detected at/after this ISO time (excludes seeded events)")
    ap.add_argument("--budget", type=float, default=5.0, help="latency budget in seconds (QR-04: 5)")
    ap.add_argument("--out", default="qr04.csv")
    args = ap.parse_args()

    base = args.api.rstrip("/") + "/api/v1"
    token = call("POST", f"{base}/auth/login", body={"email": args.email, "password": args.password})["access_token"]

    events, page = [], 1
    while True:
        query = {"page": page, "limit": 100}
        if args.since:
            query["from"] = args.since
        body = call("GET", f"{base}/events?{urllib.parse.urlencode(query)}", token)
        events += body["items"]
        if page * body["limit"] >= body["total"]:
            break
        page += 1

    rows = []
    for e in sorted(events, key=lambda e: e["detected_at"]):
        latency = (parse_ts(e["received_at"]) - parse_ts(e["detected_at"])).total_seconds()
        rows.append({"event_id": e["id"], "camera_id": e["camera_id"], "detected_at": e["detected_at"],
                     "received_at": e["received_at"], "latency_s": f"{latency:.3f}",
                     "within_budget": latency <= args.budget})

    with open(args.out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["event_id", "camera_id", "detected_at", "received_at",
                                               "latency_s", "within_budget"])
        writer.writeheader()
        writer.writerows(rows)

    if not rows:
        sys.exit(f"no events found{' since ' + args.since if args.since else ''}; wrote empty {args.out}")

    latencies = [float(r["latency_s"]) for r in rows]
    within = sum(r["within_budget"] for r in rows)
    print(f"events:        {len(latencies)}")
    print(f"median:        {statistics.median(latencies):.3f} s")
    print(f"p95:           {p95(latencies):.3f} s")
    print(f"min / max:     {min(latencies):.3f} / {max(latencies):.3f} s")
    print(f"within {args.budget:g} s:  {within}/{len(latencies)} ({100 * within / len(latencies):.1f}%)")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
