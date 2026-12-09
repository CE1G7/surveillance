import { useEffect, useState } from "react";
import { mediaUrl, type ApiEvent } from "../api";
import { btn, colors, deliverySeconds, mono, QR04_BUDGET_S, Row } from "./ui";

interface Props {
  event: ApiEvent;
  cameraName: string;
  onClose: () => void;
  onAcknowledge: (id: string, acknowledged: boolean) => Promise<void>;
  /** Fresh copy from the API: media URLs are only signed for 15 minutes. */
  reload: (id: string) => Promise<ApiEvent>;
}

export function EventDetail({ event, cameraName, onClose, onAcknowledge, reload }: Props) {
  const [fresh, setFresh] = useState<ApiEvent | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    reload(event.id).then(setFresh).catch(() => setFresh(event));
  }, [event.id, reload]);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => e.key === "Escape" && onClose();
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose]);

  // Status changes (acknowledged by anyone) arrive through the stream as `event`.
  const e = { ...(fresh ?? event), starred: event.starred, seq: event.seq };
  const delay = deliverySeconds(e);

  const toggle = async () => {
    setBusy(true);
    setError(null);
    try {
      await onAcknowledge(e.id, !e.starred);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed");
    } finally {
      setBusy(false);
    }
  };

  return (
    <div onClick={onClose} role="dialog" aria-modal="true"
         style={{ position: "fixed", inset: 0, background: "rgba(5,8,12,.75)", display: "grid", placeItems: "center",
                  zIndex: 10, padding: 24 }}>
      <div onClick={(ev) => ev.stopPropagation()}
           style={{ width: "min(960px, 100%)", maxHeight: "100%", overflow: "auto", background: colors.panel,
                    border: `1px solid ${colors.border}`, borderRadius: 8, display: "grid",
                    gridTemplateColumns: "1fr 240px" }}>
        <div style={{ background: "#070A0E", display: "grid", placeItems: "center", minHeight: 240 }}>
          {!fresh ? (
            <span style={{ fontSize: 11, color: colors.faint }}>loading…</span>
          ) : e.clip_url ? (
            <video src={mediaUrl(e.clip_url)} controls autoPlay muted playsInline
                   poster={e.snapshot_url ? mediaUrl(e.snapshot_url) : undefined}
                   style={{ width: "100%", display: "block" }} />
          ) : e.snapshot_url ? (
            <img src={mediaUrl(e.snapshot_url)} alt="Event snapshot" style={{ width: "100%", display: "block" }} />
          ) : (
            <span style={{ fontSize: 11, color: colors.faint }}>no media</span>
          )}
        </div>

        <div style={{ padding: 14, display: "grid", gap: 12, alignContent: "start" }}>
          <div style={{ display: "flex", alignItems: "center" }}>
            <strong style={{ fontSize: 13, flex: 1 }}>{cameraName}</strong>
            <button onClick={onClose} style={btn()} aria-label="Close">✕</button>
          </div>
          <dl style={{ display: "grid", gridTemplateColumns: "1fr auto", gap: "6px 10px", margin: 0, fontSize: 11 }}>
            <Row k="DETECTED" v={new Date(e.detected_at).toLocaleString()} />
            <Row k="DELIVERY" v={`${delay.toFixed(1)} s`} warn={delay > QR04_BUDGET_S} />
            <Row k="CONFIDENCE" v={`${(e.confidence * 100).toFixed(0)}%`} />
            <Row k="ZONE" v={e.zone_id ?? "—"} />
            <Row k="CLIP" v={e.has_clip ? "yes" : "not uploaded yet"} warn={!e.has_clip} />
            <Row k="STATUS" v={e.starred ? "acknowledged" : "new"} warn={!e.starred} />
          </dl>
          <button onClick={toggle} disabled={busy}
                  style={{ ...btn(!e.starred), padding: "8px 10px", fontSize: 12, opacity: busy ? 0.6 : 1 }}>
            {e.starred ? "Mark as new" : "Acknowledge"}
          </button>
          {error && <span role="alert" style={{ fontSize: 11, color: "#FF9B9B" }}>{error}</span>}
          <span style={{ fontSize: 9, color: colors.faint, fontFamily: mono, wordBreak: "break-all" }}>{e.id}</span>
        </div>
      </div>
    </div>
  );
}
