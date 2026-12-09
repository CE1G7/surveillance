import { useEffect, useRef, useState } from "react";
import { useDetectionStream } from "./lib/useDetectionStream";
import { CameraPane } from "./components/CameraPane";
import type { CameraId, DetectionFrame, Role, Session } from "./types";

const WS_URL = import.meta.env.VITE_WS_URL ?? "ws://localhost:8080/ws";
const API_URL = import.meta.env.VITE_API_URL ?? "http://localhost:8080";

/** QR-04: 95 % of alerts shown within 5 s of a person entering the zone. */
const QR04_BUDGET_S = 5;
const FIXED: CameraId[] = ["cam-plaza-west", "cam-plaza-east"];

type Zones = Record<string, {
  id: string;
  x: [number, number];
  shared: [number, number];
  label: string;
}>;

export default function App() {
  const { node, uplink, connected, staleMs, events, framesFor } = useDetectionStream(WS_URL);
  const [minConf, setMinConf] = useState(0.4);
  const [overlay, setOverlay] = useState(true);
  const [session, setSession] = useState<Session | null>(null);
  const [zones, setZones] = useState<Zones>({});
  const [frames, setFrames] = useState<Record<string, DetectionFrame | null>>({});
  const [now, setNow] = useState(Date.now() / 1000);

  useEffect(() => {
    const t = setInterval(() => setNow(Date.now() / 1000), 500);
    return () => clearInterval(t);
  }, []);

  useEffect(() => {
    fetch(`${API_URL}/api/zones`).then((r) => r.json()).then(setZones).catch(() => {});
  }, []);

  const signIn = (role: Role) =>
    fetch(`${API_URL}/api/session`, { headers: { Authorization: `Bearer ${role}-token` } })
      .then((r) => (r.ok ? r.json() : null)).then(setSession).catch(() => setSession(null));
  useEffect(() => { signIn("operator"); }, []);

  const raf = useRef<number>();
  useEffect(() => {
    const loop = () => {
      setFrames({
        "cam-plaza-west": framesFor("cam-plaza-west", 0),
        "cam-plaza-east": framesFor("cam-plaza-east", 0),
      });
      raf.current = requestAnimationFrame(loop);
    };
    raf.current = requestAnimationFrame(loop);
    return () => cancelAnimationFrame(raf.current!);
  }, [framesFor]);

  const offline = uplink === "offline";
  const newCount = events.filter((e) => e.status === "new").length;
  const breaching = events.filter((e) => e.status === "new" && now - e.ts > QR04_BUDGET_S).length;

  const ack = (id: string) =>
    fetch(`${API_URL}/api/events/${id}/status`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json", Authorization: `Bearer ${session?.role ?? "operator"}-token` },
      body: JSON.stringify({ status: "acknowledged" }),
    }).catch(() => {});

  return (
    <div style={{ height: "100vh", display: "flex", flexDirection: "column", overflow: "hidden",
                  background: "#0E1116", color: "#E6EAEF", fontFamily: "Inter, system-ui, sans-serif" }}>
      <header style={{ display: "flex", alignItems: "center", gap: 14, padding: "10px 18px", flex: "0 0 auto",
                       borderBottom: "1px solid #262E38", background: "#11161D" }}>
        <strong style={{ fontSize: 14 }}>Operator console</strong>
        <span style={{ fontSize: 10, color: "#6B7683", fontFamily: "ui-monospace, monospace" }}>
          {node?.node_id ?? "edge-site-—"} · {node?.model_version ?? "—"}
        </span>
        <div style={{ flex: 1 }} />
        <label style={{ fontSize: 11, color: "#A8B3BF", display: "flex", alignItems: "center", gap: 6 }}>
          conf ≥ {minConf.toFixed(2)}
          <input type="range" min={0.3} max={0.95} step={0.05} value={minConf}
                 onChange={(e) => setMinConf(Number(e.target.value))} style={{ width: 90 }} />
        </label>
        <button onClick={() => setOverlay((o) => !o)} style={btn(overlay)}>overlay {overlay ? "on" : "off"}</button>
        <select value={session?.role ?? "operator"} onChange={(e) => signIn(e.target.value as Role)} style={btn(false)}>
          <option value="operator">operator</option>
          <option value="admin">admin</option>
        </select>
        <Pill uplink={uplink} connected={connected} />
      </header>

      {uplink !== "online" && (
        <div style={{ padding: "7px 18px", fontSize: 12, flex: "0 0 auto", borderBottom: "1px solid #3A2A2A",
                      background: offline ? "#2A1416" : "#2A2314", color: offline ? "#FF9B9B" : "#E7C66B" }}>
          {offline
            ? `Uplink down — no data for ${staleMs < 0 ? "—" : (staleMs / 1000).toFixed(1)}s. Cameras keep recording on site; events queue and arrive when the link returns.`
            : "Uplink degraded — alerts may exceed the 5 s budget."}
        </div>
      )}

      {node?.priority_mode && (
        <div style={{ padding: "7px 18px", fontSize: 12, flex: "0 0 auto", background: "#15202B",
                      borderBottom: "1px solid #24313F", color: "#9FC6E8" }}>
          Priority mode — drone stream prioritised. Fixed cameras analysed at{" "}
          {node.analysed_fps["cam-plaza-west"]?.toFixed(1)} fps (QR-02 floor 1.0), still recording.
        </div>
      )}

      <main style={{ flex: 1, minHeight: 0, display: "grid", gridTemplateColumns: "1fr 300px",
                     gap: 12, padding: 12 }}>
        <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 12, alignContent: "start", minWidth: 0 }}>
          {FIXED.map((cam) => (
            <CameraPane key={cam} cam={cam} frame={frames[cam] ?? null} minConf={minConf} overlay={overlay}
                        zoneX={zones[cam]?.x} sharedX={zones[cam]?.shared}
                        zoneId={zones[cam]?.id} label={zones[cam]?.label}
                        analysedFps={node?.analysed_fps[cam]} offline={offline} />
          ))}
        </div>

        <aside style={{ display: "grid", gridTemplateRows: "auto auto 1fr", gap: 12, minHeight: 0 }}>
          <Panel title="Edge node">
            {node ? (
              <dl style={{ display: "grid", gridTemplateColumns: "1fr auto", gap: "5px 10px", margin: 0, fontSize: 11 }}>
                <Row k="UPLINK" v={uplink} warn={uplink !== "online"} />
                <Row k="ROUND TRIP" v={node.uplink_ms == null ? "—" : `${node.uplink_ms} ms`} />
                <Row k="QUEUED" v={String(node.queued_events)} warn={node.queued_events > 0} />
                <Row k="PRIORITY" v={node.priority_mode ? "active" : "off"} />
                <Row k="RECORDING" v={`${node.recording.length} cams`} />
              </dl>
            ) : <p style={{ margin: 0, fontSize: 11, color: "#6B7683" }}>awaiting node status…</p>}
          </Panel>

          <Panel title="Coverage">
            <p style={{ margin: 0, fontSize: 10, color: "#8A94A0", lineHeight: 1.5 }}>
              Two fixed cameras, partly overlapping. The hatched strip is ground
              both see. A person crossing it gets a different track id from each
              tracker, so the edge associates them by position and time and
              raises <strong style={{ color: "#C7D0DA" }}>one</strong> alert.
              Outside the strip each camera is the only witness.
            </p>
          </Panel>

          <Panel title={`Events · ${newCount} new`} scroll>
            {breaching > 0 && (
              <p style={{ margin: "0 0 7px", fontSize: 10, color: "#E7C66B" }}>
                {breaching} past the {QR04_BUDGET_S}s budget
              </p>
            )}
            <ul style={{ listStyle: "none", margin: 0, padding: 0, display: "grid", gap: 6 }}>
              {events.slice(0, 40).map((e) => {
                const age = now - e.ts;
                const stale = e.status === "new" && age > QR04_BUDGET_S;
                return (
                  <li key={e.event_id} onClick={() => e.status === "new" && ack(e.event_id)}
                      style={{ fontSize: 11, padding: 7, borderRadius: 5, background: "#141A22",
                               cursor: e.status === "new" ? "pointer" : "default",
                               opacity: e.status === "new" ? 1 : 0.5,
                               borderLeft: `3px solid ${e.status !== "new" ? "#3B4654" : stale ? "#E7C66B" : "#E24B4A"}` }}>
                    <div style={{ fontWeight: 600, display: "flex", alignItems: "center", gap: 5 }}>
                      <span>{e.zone_id} · {(e.conf * 100).toFixed(0)}%</span>
                      {e.track_id != null && <span style={{ fontWeight: 400, color: "#8A94A0" }}>#{e.track_id}</span>}
                      {!!e.also_seen_by?.length && (
                        <span title="Same person seen by both cameras — one alert, not two"
                              style={{ fontWeight: 600, fontSize: 9, padding: "1px 5px", borderRadius: 3,
                                       background: "#15202B", border: "1px solid #24313F", color: "#9FC6E8" }}>
                          2 CAMS
                        </span>
                      )}
                      {e.delivered_late && <span style={{ color: "#9FC6E8", fontWeight: 400 }}>late</span>}
                    </div>
                    <div style={{ color: "#8A94A0", marginTop: 1 }}>
                      {e.camera_id.replace("cam-", "")}
                      {!!e.also_seen_by?.length && ` + ${e.also_seen_by.map((c) => c.replace("cam-", "")).join(", ")}`}
                      {" · "}{age < 90 ? `${age.toFixed(0)}s ago` : "—"} · {e.status}
                    </div>
                  </li>
                );
              })}
              {!events.length && <li style={{ fontSize: 11, color: "#6B7683" }}>no events</li>}
            </ul>
          </Panel>
        </aside>
      </main>
    </div>
  );
}

const btn = (on: boolean): React.CSSProperties => ({
  padding: "5px 10px", fontSize: 11, borderRadius: 5, border: "1px solid #2E3845",
  background: on ? "#1C2530" : "transparent", color: on ? "#fff" : "#A8B3BF", cursor: "pointer",
  fontFamily: "inherit",
});

function Panel({ title, children, scroll }: { title: string; children: React.ReactNode; scroll?: boolean }) {
  return (
    <section style={{ border: "1px solid #1C232C", borderRadius: 8, background: "#11161D",
                      display: "flex", flexDirection: "column", minHeight: 0 }}>
      <h2 style={{ margin: 0, padding: "8px 10px", fontSize: 10, letterSpacing: ".06em", textTransform: "uppercase",
                   color: "#8A94A0", borderBottom: "1px solid #1C232C", flex: "0 0 auto" }}>{title}</h2>
      <div style={{ padding: 10, overflowY: scroll ? "auto" : "visible", minHeight: 0 }}>{children}</div>
    </section>
  );
}

function Row({ k, v, warn }: { k: string; v: string; warn?: boolean }) {
  return (
    <>
      <dt style={{ color: "#8A94A0", fontFamily: "ui-monospace, monospace", fontSize: 9 }}>{k}</dt>
      <dd style={{ margin: 0, fontWeight: 600, textAlign: "right", color: warn ? "#E7C66B" : undefined }}>{v}</dd>
    </>
  );
}

function Pill({ uplink, connected }: { uplink: string; connected: boolean }) {
  const color = uplink === "online" ? "#4FC3C7" : uplink === "degraded" ? "#E7C66B" : "#FF6B6B";
  return (
    <span style={{ display: "inline-flex", alignItems: "center", gap: 6, padding: "5px 10px", borderRadius: 999,
                   background: "#10161C", border: `1px solid ${color}44`, fontSize: 11, fontWeight: 600, color }}>
      <span style={{ width: 6, height: 6, borderRadius: 999, background: color }} />
      {connected ? uplink.toUpperCase() : "RECONNECTING"}
    </span>
  );
}
