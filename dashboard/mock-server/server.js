// ---------------------------------------------------------------------------
// Mock edge node — operator console, Project 9 (Group 7).
//
// Replays REAL detections. The boxes this server emits were produced by
// YOLOv8n + ByteTrack run offline over the two sample videos (see
// tools/extract.py); they are not generated here and not animated. What the
// dashboard draws is genuine model output, aligned to the frame on screen.
//
// What is still simulated, deliberately, because the requirements are about it:
//   FR-10  uplink drops -> events queue on the edge -> burst delivery on
//          reconnect, including one redelivery the client must swallow
//   D5     priority mode: drone airborne, fixed cameras drop to the QR-02 floor
//   FR-04  only persons whose ground-contact point is inside a zone raise events
//
// There is no drone telemetry here because the real system has none.
// ---------------------------------------------------------------------------
const http = require("http");
const fs = require("fs");
const path = require("path");
const crypto = require("crypto");
const { WebSocketServer } = require("ws");

const PORT = process.env.PORT || 8080;
const FIXED = ["cam-plaza-west", "cam-plaza-east"];

// Two cameras on the same plaza, mounted in different positions. Each has its
// own restricted zone, and their fields of view overlap along a shared strip.
//
// `shared` is that strip IN EACH CAMERA'S OWN COORDINATES. The west camera
// looks at the plaza from the approach side, so its right-hand edge is the
// shared ground; the east camera sits by the building, so its left-hand edge
// is the same ground seen from the other side.
const ZONES = {
  "cam-plaza-west": { id: "plaza-west", x: [0.50, 0.90], shared: [0.60, 1.00], label: "West approach" },
  "cam-plaza-east": { id: "plaza-east", x: [0.15, 0.55], shared: [0.00, 0.40], label: "East side / building" },
};

/** How close in time two sightings must be to be called the same person. */
const CORRELATION_WINDOW_S = 0.5;

// --- load the precomputed detections --------------------------------------
const tracks = {};
for (const cam of FIXED) {
  const p = path.join(__dirname, "data", `${cam}.json`);
  tracks[cam] = JSON.parse(fs.readFileSync(p, "utf8"));
  console.log(`${cam}: ${tracks[cam].detection_count} detections, ` +
              `${tracks[cam].duration}s, model ${tracks[cam].model}`);
}
const MODEL_VERSION = tracks[FIXED[0]].model;

const startedAt = Date.now();
/** Current playback position for a camera, looping. */
function playbackT(cam) {
  return ((Date.now() - startedAt) / 1000) % tracks[cam].duration;
}
function loopIndex(cam) {
  return Math.floor((Date.now() - startedAt) / 1000 / tracks[cam].duration);
}
function frameAt(cam, t) {
  const d = tracks[cam];
  const i = Math.min(d.frames.length - 1, Math.round(t * d.fps));
  return d.frames[i];
}

function footOf(bbox) {
  // Ground-contact point: bottom-centre of the box, not the centroid. A
  // person's centroid sits at chest height and reads as further away.
  return bbox[0] + bbox[2] / 2;
}
function inZone(cam, bbox) {
  const z = ZONES[cam];
  const f = footOf(bbox);
  return !!z && f > z.x[0] && f < z.x[1];
}
function inShared(cam, bbox) {
  const z = ZONES[cam];
  const f = footOf(bbox);
  return !!z && f >= z.shared[0] && f <= z.shared[1];
}
function otherCam(cam) {
  return FIXED.find((c) => c !== cam);
}

// --- edge node state -------------------------------------------------------
let uplink = "online";
let priorityMode = false;
const queue = [];
const delivered = [];
const raised = new Set();   // `${cam}|${trackId}|${loop}` -- one event per pass

function analysedFps() {
  return priorityMode
    ? { "cam-fixed-1": 1.0, "cam-fixed-2": 1.0, "cam-drone": 12.0 }
    : { "cam-fixed-1": 6.0, "cam-fixed-2": 6.0, "cam-drone": 0 };
}

function nodeStatus() {
  return {
    type: "node_status",
    ts: Date.now() / 1000,
    node_id: "edge-site-01",
    uplink,
    uplink_ms: uplink === "offline" ? null
      : uplink === "degraded" ? 180 + Math.round(Math.random() * 400)
      : 40 + Math.round(Math.random() * 50),
    queued_events: queue.length,
    priority_mode: priorityMode,
    analysed_fps: analysedFps(),
    recording: priorityMode ? [...FIXED, "cam-drone"] : FIXED,
    model_version: MODEL_VERSION,
  };
}

function detectionFrame(cam) {
  const t = playbackT(cam);
  const f = frameAt(cam, t);
  return {
    type: "detections",
    ts: Date.now() / 1000,
    camera_id: cam,
    frame_id: f.frame,
    playback_t: Number(t.toFixed(3)),
    detections: f.dets.map((d) => ({
      cls: "person",
      conf: d.conf,
      bbox: d.bbox,
      track_id: d.track_id,
      zone_id: inZone(cam, d.bbox) ? ZONES[cam].id : undefined,
      in_zone: inZone(cam, d.bbox),
      in_shared_strip: inShared(cam, d.bbox),
    })),
  };
}

// --- events ----------------------------------------------------------------
let seq = 1;
function maybeRaise(cam, frame) {
  const loop = loopIndex(cam);
  for (const d of frame.detections) {
    if (!d.in_zone || d.track_id == null || d.conf < 0.5) continue;
    const key = `${cam}|${d.track_id}|${loop}`;
    if (raised.has(key)) continue;
    raised.add(key);
    raiseEvent(cam, d);
  }
  if (raised.size > 500) raised.clear();
}

// --- cross-camera association ---------------------------------------------
// Sightings inside a shared strip, kept briefly so the second camera to see
// the same person can be matched to the first.
const recentShared = [];   // { cam, t, event_id, correlation_id }

function findCorrelation(cam, nowS) {
  const other = otherCam(cam);
  for (let i = recentShared.length - 1; i >= 0; i--) {
    const r = recentShared[i];
    if (r.cam !== other) continue;
    if (nowS - r.t > CORRELATION_WINDOW_S) break;
    return r;
  }
  return null;
}

function raiseEvent(cam, d) {
  const nowS = Date.now() / 1000;

  // If this person is in the strip both cameras cover, and the other camera
  // just reported someone in its own copy of that strip, treat it as ONE
  // person. The operator gets a single alert that names both cameras instead
  // of two alerts for one intruder.
  if (inShared(cam, d.bbox)) {
    const match = findCorrelation(cam, nowS);
    if (match) {
      const prior = delivered.find((e) => e.event_id === match.event_id)
                 || queue.find((e) => e.event_id === match.event_id);
      if (prior) {
        prior.also_seen_by = Array.from(new Set([...(prior.also_seen_by || []), cam]))
          .filter((c) => c !== prior.camera_id);   // never list its own camera
        prior.correlation_id = match.correlation_id;
        if (uplink !== "offline") broadcast({ type: "event", event: prior });
        recentShared.push({ cam, t: nowS, event_id: prior.event_id,
                            correlation_id: match.correlation_id });
        return;   // deliberately NOT a second alert
      }
    }
  }

  const id = `evt-${String(seq++).padStart(5, "0")}`;
  const ev = {
    event_id: id,
    // FR-10: derived from what identifies the sighting, not from send time,
    // so a retry produces the same key.
    idempotency_key: crypto.createHash("sha256")
      .update(`${cam}|${d.track_id}|${ZONES[cam].id}|${loopIndex(cam)}`)
      .digest("hex").slice(0, 24),
    ts: Date.now() / 1000,
    camera_id: cam,
    zone_id: ZONES[cam].id,
    conf: d.conf,
    bbox: d.bbox,
    track_id: d.track_id,
    model_version: MODEL_VERSION,
    snapshot_ref: `/api/media/${id}/snapshot.jpg`,
    clip_ref: `/api/media/${id}/clip.mp4`,
    status: "new",
  };

  if (inShared(cam, d.bbox)) {
    ev.correlation_id = `cor-${crypto.randomBytes(4).toString("hex")}`;
    recentShared.push({ cam, t: nowS, event_id: id, correlation_id: ev.correlation_id });
    if (recentShared.length > 200) recentShared.splice(0, 100);
  }

  if (uplink === "offline") queue.push(ev);
  else { accept(ev); broadcast({ type: "event", event: ev }); }
}

function accept(ev) {
  if (delivered.some((d) => d.idempotency_key === ev.idempotency_key)) return false;
  delivered.unshift(ev);
  if (delivered.length > 300) delivered.pop();
  return true;
}

function flushQueue() {
  const held = queue.splice(0, queue.length);
  for (const ev of held) {
    ev.delivered_late = true;
    accept(ev);
    broadcast({ type: "event", event: ev });
  }
  // An at-least-once uplink really does redeliver. The UI must swallow it.
  if (held.length) broadcast({ type: "event", event: { ...held[held.length - 1] } });
}

setInterval(() => {
  if (uplink === "online" && Math.random() < 0.2) uplink = "degraded";
  else if (uplink === "degraded") uplink = Math.random() < 0.5 ? "offline" : "online";
  else if (uplink === "offline") { uplink = "online"; flushQueue(); }
}, 30000);

// --- HTTP ------------------------------------------------------------------
const SESSIONS = {
  "operator-token": { user: "a.szota", role: "operator" },
  "admin-token": { user: "m.skovgaard", role: "admin" },
};

const server = http.createServer((req, res) => {
  const url = new URL(req.url, `http://${req.headers.host}`);
  res.setHeader("Access-Control-Allow-Origin", "*");
  res.setHeader("Access-Control-Allow-Headers", "*");
  res.setHeader("Access-Control-Allow-Methods", "GET,POST,PATCH,OPTIONS");
  if (req.method === "OPTIONS") return res.writeHead(204).end();

  const session = SESSIONS[(req.headers.authorization || "").replace("Bearer ", "")] || null;

  if (url.pathname === "/api/session")
    return session ? json(res, session) : json(res, { error: "unauthenticated" }, 401);

  if (url.pathname === "/api/health")
    return json(res, { ok: true, uplink, queued: queue.length, priority_mode: priorityMode,
                       model: MODEL_VERSION });

  // Zone geometry, so the overlay draws the same zone the edge tests against
  // instead of a second copy that can drift out of step.
  if (url.pathname === "/api/zones") return json(res, ZONES);

  // What each camera covers, and how the edge associates sightings across
  // them. The UI shows this rather than hard-coding a second copy.
  if (url.pathname === "/api/cameras") {
    return json(res, FIXED.map((cam) => ({
      id: cam,
      label: ZONES[cam].label,
      zone: ZONES[cam],
      overlaps_with: otherCam(cam),
      association: {
        method: "spatio-temporal, shared strip only",
        window_s: CORRELATION_WINDOW_S,
        limitation: "no appearance features; ambiguous when two people are in the strip at once",
      },
    })));
  }

  if (url.pathname === "/api/events" && req.method === "GET") {
    if (!session) return json(res, { error: "unauthenticated" }, 401);
    return json(res, delivered.slice(0, 100));
  }

  // FR-19/20: authorisation is enforced HERE. The UI hiding the panel is a
  // courtesy to the operator, never the control.
  if (url.pathname === "/api/config" && req.method === "GET") {
    if (!session) return json(res, { error: "unauthenticated" }, 401);
    if (session.role !== "admin") return json(res, { error: "forbidden", need: "admin" }, 403);
    return json(res, { zones: ZONES, model_version: MODEL_VERSION, retention_days: null });
  }

  const m = url.pathname.match(/^\/api\/events\/([^/]+)\/status$/);
  if (m && req.method === "PATCH") {
    if (!session) return json(res, { error: "unauthenticated" }, 401);
    let body = "";
    req.on("data", (c) => (body += c));
    req.on("end", () => {
      const ev = delivered.find((e) => e.event_id === m[1]);
      if (!ev) return json(res, { error: "not found" }, 404);
      try { ev.status = JSON.parse(body).status; } catch { return json(res, { error: "bad json" }, 400); }
      broadcast({ type: "event", event: ev });
      json(res, ev);
    });
    return;
  }

  // --- demo controls, dev only; delete with the mock ------------------------
  if (url.pathname === "/api/_sim/uplink") {
    const want = url.searchParams.get("state");
    if (!["online", "degraded", "offline"].includes(want))
      return json(res, { error: "state must be online|degraded|offline" }, 400);
    const was = uplink;
    uplink = want;
    if (was === "offline" && want !== "offline") flushQueue();
    return json(res, { uplink, queued: queue.length });
  }
  if (url.pathname === "/api/_sim/priority") {
    priorityMode = url.searchParams.get("on") === "true";
    return json(res, { priority_mode: priorityMode });
  }

  json(res, { error: "not found" }, 404);
});

function json(res, body, code = 200) {
  const s = JSON.stringify(body);
  res.writeHead(code, { "Content-Type": "application/json", "Content-Length": Buffer.byteLength(s) });
  res.end(s);
}

const wss = new WebSocketServer({ server, path: "/ws" });
wss.on("connection", (ws) => { ws.send(JSON.stringify(nodeStatus())); ws.on("error", () => {}); });
function broadcast(obj) {
  const msg = JSON.stringify(obj);
  for (const c of wss.clients) if (c.readyState === 1) c.send(msg);
}

// Detections at ~12.5 Hz. Events are raised from the real tracks regardless of
// uplink state -- that is the point of FR-10: the edge keeps working, the
// delivery is what fails.
setInterval(() => {
  for (const cam of FIXED) {
    const f = detectionFrame(cam);
    maybeRaise(cam, f);
    if (uplink !== "offline") broadcast(f);
  }
}, 80);

setInterval(() => { if (uplink !== "offline") broadcast(nodeStatus()); }, 1000);

server.listen(PORT, () => console.log(`mock edge node on http://localhost:${PORT}`));
