import { useEffect, useMemo, useState } from "react";
import { getJson, logout, mediaUrl, restoreSession, useAuth, type ApiEvent, type Camera, type User } from "./api";
import { useEvents } from "./lib/useEvents";
import { useAreaStatus } from "./lib/useAreaStatus";
import { CameraPane } from "./components/CameraPane";
import { EventDetail } from "./components/EventDetail";
import { Login } from "./components/Login";
import { ago, btn, colors, deliverySeconds, mono, Panel, Pill, QR04_BUDGET_S, Row } from "./components/ui";

export default function App() {
  const auth = useAuth();
  useEffect(() => { restoreSession(); }, []);

  if (auth.status === "loading") {
    return <div style={{ height: "100vh", background: colors.bg }} />;
  }
  if (auth.status === "signed-out") return <Login />;
  return <Console user={auth.user} />;
}

function Console({ user }: { user: User }) {
  const [cameras, setCameras] = useState<Camera[] | null>(null);
  const [camerasError, setCamerasError] = useState<string | null>(null);
  const { events, stream, setAcknowledged, reload } = useEvents();
  const [minConf, setMinConf] = useState(0.4);
  const [showZones, setShowZones] = useState(true);
  const [openId, setOpenId] = useState<string | null>(null);
  const [nowMs, setNowMs] = useState(Date.now());

  useEffect(() => {
    const t = setInterval(() => setNowMs(Date.now()), 1000);
    return () => clearInterval(t);
  }, []);

  useEffect(() => {
    getJson<Camera[]>("/cameras")
      .then(setCameras)
      .catch((e) => setCamerasError(e instanceof Error ? e.message : "failed"));
  }, []);

  const areaIds = useMemo(() => [...new Set((cameras ?? []).map((c) => c.area_id))], [cameras]);
  const { status: areas, error: areasError } = useAreaStatus(areaIds);

  const cameraName = (id: number) => cameras?.find((c) => c.id === id)?.name ?? `camera ${id}`;
  const streamingOf = (cameraId: number, areaId: number) =>
    areas[areaId]?.cameras.find((c) => c.camera_id === cameraId)?.streaming;

  const visible = events.filter((e) => e.confidence >= minConf);
  const unacked = visible.filter((e) => !e.starred).length;
  const latestByCamera = useMemo(() => {
    const latest = new Map<number, ApiEvent>();
    for (const e of events) if (!latest.has(e.camera_id)) latest.set(e.camera_id, e); // events are newest first
    return latest;
  }, [events]);

  const areaList = Object.values(areas);
  const offlineAreas = areaList.filter((a) => !a.edge_online);
  const edge = !areaList.length ? (areasError ? ["EDGE ?", colors.faint] : ["EDGE …", colors.faint])
    : offlineAreas.length ? ["EDGE OFFLINE", "#FF6B6B"] : ["EDGE ONLINE", colors.ok];
  const live = stream === "live" ? ["LIVE", colors.ok] : stream === "connecting" ? ["CONNECTING", colors.faint] : ["RECONNECTING", colors.warn];

  const opened = openId ? events.find((e) => e.id === openId) : undefined;

  return (
    <div style={{ height: "100vh", display: "flex", flexDirection: "column", overflow: "hidden",
                  background: colors.bg, color: colors.text, fontFamily: "Inter, system-ui, sans-serif" }}>
      <header style={{ display: "flex", alignItems: "center", gap: 14, padding: "10px 18px", flex: "0 0 auto",
                       borderBottom: "1px solid #262E38", background: colors.panel }}>
        <strong style={{ fontSize: 14 }}>Operator console</strong>
        <span style={{ fontSize: 10, color: colors.faint, fontFamily: mono }}>{user.name} · {user.role}</span>
        <div style={{ flex: 1 }} />
        <label style={{ fontSize: 11, color: "#A8B3BF", display: "flex", alignItems: "center", gap: 6 }}>
          conf ≥ {minConf.toFixed(2)}
          <input type="range" min={0} max={0.95} step={0.05} value={minConf}
                 onChange={(e) => setMinConf(Number(e.target.value))} style={{ width: 90 }} />
        </label>
        <button onClick={() => setShowZones((z) => !z)} style={btn(showZones)}>zones {showZones ? "on" : "off"}</button>
        <Pill label={edge[0]} color={edge[1]} />
        <Pill label={live[0]} color={live[1]} />
        <button onClick={() => logout()} style={btn()}>Sign out</button>
      </header>

      {offlineAreas.length > 0 && (
        <div style={{ padding: "7px 18px", fontSize: 12, flex: "0 0 auto", borderBottom: "1px solid #3A2A2A",
                      background: "#2A1416", color: "#FF9B9B" }}>
          No heartbeat from the edge device
          {offlineAreas[0].last_heartbeat ? ` since ${ago(offlineAreas[0].last_heartbeat, nowMs)}` : " yet"}.
          {" "}New detections will not reach this console until it is back.
        </div>
      )}

      <main style={{ flex: 1, minHeight: 0, display: "grid", gridTemplateColumns: "1fr 320px", gap: 12, padding: 12 }}>
        <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fill, minmax(360px, 1fr))", gap: 12,
                      alignContent: "start", minWidth: 0, overflowY: "auto" }}>
          {camerasError && <p style={{ fontSize: 12, color: "#FF9B9B" }}>Cameras could not be loaded: {camerasError}</p>}
          {cameras?.length === 0 && <p style={{ fontSize: 12, color: colors.muted }}>No cameras in your areas.</p>}
          {cameras?.map((c) => (
            <CameraPane key={c.id} camera={c} latest={latestByCamera.get(c.id)} showZones={showZones}
                        streaming={streamingOf(c.id, c.area_id)} nowMs={nowMs} onOpen={(e) => setOpenId(e.id)} />
          ))}
        </div>

        <aside style={{ display: "grid", gridTemplateRows: "auto 1fr", gap: 12, minHeight: 0 }}>
          <Panel title="Edge">
            {areaList.length ? (
              <dl style={{ display: "grid", gridTemplateColumns: "1fr auto", gap: "5px 10px", margin: 0, fontSize: 11 }}>
                {areaList.map((a) => (
                  <Row key={a.area_id} k={`AREA ${a.area_id}`}
                       v={a.edge_online ? `online · ${a.cameras.filter((c) => c.streaming).length}/${a.cameras.length} streaming`
                                        : `offline${a.last_heartbeat ? ` · ${ago(a.last_heartbeat, nowMs)}` : ""}`}
                       warn={!a.edge_online} />
                ))}
              </dl>
            ) : <p style={{ margin: 0, fontSize: 11, color: colors.faint }}>
                  {areasError ? "status unavailable" : "awaiting status…"}
                </p>}
          </Panel>

          <Panel title={`Events · ${unacked} unacknowledged`} scroll>
            <ul style={{ listStyle: "none", margin: 0, padding: 0, display: "grid", gap: 6 }}>
              {visible.slice(0, 100).map((e) => {
                const slow = deliverySeconds(e) > QR04_BUDGET_S;
                return (
                  <li key={e.id} onClick={() => setOpenId(e.id)}
                      style={{ display: "flex", gap: 8, fontSize: 11, padding: 6, borderRadius: 5, cursor: "pointer",
                               background: colors.card, opacity: e.starred ? 0.55 : 1,
                               borderLeft: `3px solid ${e.starred ? "#3B4654" : colors.alert}` }}>
                    {e.snapshot_url ? (
                      <img src={mediaUrl(e.snapshot_url)} alt="" loading="lazy"
                           style={{ width: 64, height: 36, objectFit: "cover", borderRadius: 3, flex: "0 0 auto" }} />
                    ) : <span style={{ width: 64, height: 36, borderRadius: 3, background: "#070A0E", flex: "0 0 auto" }} />}
                    <div style={{ minWidth: 0 }}>
                      <div style={{ fontWeight: 600, display: "flex", gap: 5, alignItems: "center" }}>
                        <span>{e.zone_id ?? "no zone"} · {(e.confidence * 100).toFixed(0)}%</span>
                        {slow && <span title={`Delivered ${deliverySeconds(e).toFixed(0)} s after detection (QR-04 budget ${QR04_BUDGET_S} s)`}
                                       style={{ color: colors.warn, fontWeight: 400 }}>late</span>}
                        {!e.has_clip && <span style={{ color: colors.faint, fontWeight: 400 }}>no clip</span>}
                      </div>
                      <div style={{ color: colors.muted, marginTop: 1, whiteSpace: "nowrap", overflow: "hidden",
                                    textOverflow: "ellipsis" }}>
                        {cameraName(e.camera_id)} · {ago(e.detected_at, nowMs)} · {e.starred ? "acknowledged" : "new"}
                      </div>
                    </div>
                  </li>
                );
              })}
              {!visible.length && <li style={{ fontSize: 11, color: colors.faint }}>no events</li>}
            </ul>
          </Panel>
        </aside>
      </main>

      {opened && (
        <EventDetail event={opened} cameraName={cameraName(opened.camera_id)} onClose={() => setOpenId(null)}
                     onAcknowledge={setAcknowledged} reload={reload} />
      )}
    </div>
  );
}
