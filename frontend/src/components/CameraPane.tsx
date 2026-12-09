import { mediaUrl, type ApiEvent, type Camera } from "../api";
import { ago, colors, mono } from "./ui";

interface Props {
  camera: Camera;
  /** The camera's most recent event, if any: its snapshot fills the pane. */
  latest?: ApiEvent;
  showZones: boolean;
  /** From the edge heartbeat. null: edge offline, so unknown. */
  streaming: boolean | null | undefined;
  nowMs: number;
  onOpen: (e: ApiEvent) => void;
}

/**
 * One camera: its latest event snapshot with the configured zones drawn over
 * it. No live video yet: that needs the media server behind /media/streams.
 *
 * The overlay is an SVG with a 0..1 viewBox laid exactly over the image, so
 * the API's normalised coordinates map straight onto it.
 */
export function CameraPane({ camera, latest, showZones, streaming, nowMs, onOpen }: Props) {
  const snapshot = latest?.snapshot_url ? mediaUrl(latest.snapshot_url) : null;
  const status = streaming == null ? ["unknown", colors.faint] : streaming ? ["streaming", colors.ok] : ["no signal", colors.warn];

  return (
    <figure style={{ margin: 0, border: `1px solid ${colors.border}`, borderRadius: 8, overflow: "hidden",
                     background: "#070A0E", minWidth: 0 }}>
      <div style={{ position: "relative", aspectRatio: snapshot ? undefined : "16 / 9",
                    cursor: latest ? "pointer" : "default" }}
           onClick={() => latest && onOpen(latest)}>
        {snapshot ? (
          <img src={snapshot} alt={`Latest event on ${camera.name}`} style={{ display: "block", width: "100%" }} />
        ) : (
          <span style={{ position: "absolute", inset: 0, display: "grid", placeItems: "center", fontSize: 11,
                         color: colors.faint, fontFamily: mono }}>
            no events yet
          </span>
        )}
        {showZones && camera.zones.length > 0 && (
          <svg viewBox="0 0 1 1" preserveAspectRatio="none"
               style={{ position: "absolute", inset: 0, width: "100%", height: "100%", pointerEvents: "none" }}>
            {camera.zones.map((z, i) => (
              <polygon key={z.id ?? i} points={z.polygon.map(([x, y]) => `${x},${y}`).join(" ")}
                       fill="rgba(226,75,74,0.10)" stroke="rgba(226,75,74,0.7)" strokeWidth={1.5}
                       strokeDasharray="5 4" vectorEffect="non-scaling-stroke" />
            ))}
          </svg>
        )}
      </div>

      <figcaption style={{ display: "flex", alignItems: "center", gap: 8, padding: "6px 9px", fontSize: 11,
                           borderTop: `1px solid ${colors.border}`, fontFamily: mono }}>
        <strong style={{ fontWeight: 600, fontFamily: "Inter, system-ui, sans-serif" }}>{camera.name}</strong>
        <span style={{ color: colors.faint }}>{camera.kind}</span>
        <span style={{ color: status[1] }}>{status[0]}</span>
        <span style={{ flex: 1 }} />
        {showZones && camera.zones.length > 0 && (
          <span style={{ color: colors.muted }}>{camera.zones.map((z) => z.name).join(", ")}</span>
        )}
        <span style={{ color: colors.muted }}>
          {latest ? `last event ${ago(latest.detected_at, nowMs)}` : "—"}
        </span>
      </figcaption>
    </figure>
  );
}
