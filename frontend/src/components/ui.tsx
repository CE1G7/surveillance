import type React from "react";

export const colors = {
  bg: "#0E1116", panel: "#11161D", card: "#141A22", border: "#1C232C", borderStrong: "#2E3845",
  text: "#E6EAEF", muted: "#8A94A0", faint: "#6B7683",
  alert: "#E24B4A", warn: "#E7C66B", ok: "#4FC3C7", info: "#9FC6E8",
};

export const mono = "ui-monospace, monospace";

export const btn = (on = false): React.CSSProperties => ({
  padding: "5px 10px", fontSize: 11, borderRadius: 5, border: `1px solid ${colors.borderStrong}`,
  background: on ? "#1C2530" : "transparent", color: on ? "#fff" : "#A8B3BF", cursor: "pointer",
  fontFamily: "inherit",
});

export function Panel({ title, children, scroll }: { title: string; children: React.ReactNode; scroll?: boolean }) {
  return (
    <section style={{ border: `1px solid ${colors.border}`, borderRadius: 8, background: colors.panel,
                      display: "flex", flexDirection: "column", minHeight: 0 }}>
      <h2 style={{ margin: 0, padding: "8px 10px", fontSize: 10, letterSpacing: ".06em", textTransform: "uppercase",
                   color: colors.muted, borderBottom: `1px solid ${colors.border}`, flex: "0 0 auto" }}>{title}</h2>
      <div style={{ padding: 10, overflowY: scroll ? "auto" : "visible", minHeight: 0 }}>{children}</div>
    </section>
  );
}

export function Row({ k, v, warn }: { k: string; v: string; warn?: boolean }) {
  return (
    <>
      <dt style={{ color: colors.muted, fontFamily: mono, fontSize: 9 }}>{k}</dt>
      <dd style={{ margin: 0, fontWeight: 600, textAlign: "right", color: warn ? colors.warn : undefined }}>{v}</dd>
    </>
  );
}

export function Pill({ label, color }: { label: string; color: string }) {
  return (
    <span style={{ display: "inline-flex", alignItems: "center", gap: 6, padding: "5px 10px", borderRadius: 999,
                   background: "#10161C", border: `1px solid ${color}44`, fontSize: 11, fontWeight: 600, color }}>
      <span style={{ width: 6, height: 6, borderRadius: 999, background: color }} />
      {label}
    </span>
  );
}

/** "12s ago", "4m ago", "3h ago", or the local date. */
export function ago(iso: string, nowMs: number): string {
  const s = Math.max(0, (nowMs - Date.parse(iso)) / 1000);
  if (s < 60) return `${s.toFixed(0)}s ago`;
  if (s < 3600) return `${Math.floor(s / 60)}m ago`;
  if (s < 86400) return `${Math.floor(s / 3600)}h ago`;
  return new Date(iso).toLocaleDateString();
}

/** QR-04: an alert must be shown within 5 s of detection. */
export const QR04_BUDGET_S = 5;

/** Seconds between the edge detecting and the API receiving. */
export const deliverySeconds = (e: { detected_at: string; received_at: string }) =>
  (Date.parse(e.received_at) - Date.parse(e.detected_at)) / 1000;
