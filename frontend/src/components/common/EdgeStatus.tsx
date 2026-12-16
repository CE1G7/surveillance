import type { ReactNode } from "react";
import type { EdgeStatus as EdgeStatusData } from "../../api/types";
import { DetailRow, Panel, StatusBadge } from "./Panel";
import { RelativeTime } from "./RelativeTime";

function formatUptime(seconds: number) {
  if (seconds < 60) return `${seconds}s`;
  const minutes = Math.floor(seconds / 60);
  if (minutes < 60) return `${minutes}m`;
  const hours = Math.floor(minutes / 60);
  return hours < 24 ? `${hours}h ${minutes % 60}m` : `${Math.floor(hours / 24)}d ${hours % 24}h`;
}

export function EdgeStatus({ status, failed, children }: { status?: EdgeStatusData; failed: boolean; children?: ReactNode }) {
  const badge = failed ? <StatusBadge tone="warning">Status unavailable</StatusBadge>
    : !status ? <StatusBadge tone="muted">Checking…</StatusBadge>
    : status.online ? <StatusBadge tone="ok">Online</StatusBadge>
    : <StatusBadge tone="danger">Offline</StatusBadge>;

  return (
    <Panel title="Edge status" badge={badge} scroll>
      {status && (
        <dl className="readout">
          <DetailRow label="Last heartbeat">
            {status.last_heartbeat ? <RelativeTime date={status.last_heartbeat} /> : "Never"}
          </DetailRow>
          <DetailRow label="Uptime">
            {status.uptime_seconds === null ? "-" : formatUptime(status.uptime_seconds)}
          </DetailRow>
          <DetailRow label="Cameras streaming" warn={!status.online}>
            {status.online ? `${status.cameras.filter((camera) => camera.streaming).length}/${status.cameras.length}` : "Unknown"}
          </DetailRow>
        </dl>
      )}
      {status && !status.online && <p className="warning">No current heartbeat from the edge device. New detections may not reach this console.</p>}
      {failed && <p className="warning" role="status">Could not load edge status. Retrying…</p>}
      {children}
    </Panel>
  );
}
