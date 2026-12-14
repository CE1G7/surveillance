import type { EdgeConfigStatus } from "../../api/types";
import { DetailRow, StatusBadge } from "../common/Panel";
import { RelativeTime } from "../common/RelativeTime";

const syncStates = {
  in_sync: { label: "In sync", tone: "ok" },
  pending: { label: "Pending", tone: "warning" },
  offline: { label: "Offline", tone: "danger" },
  unknown: { label: "Unknown", tone: "muted" },
} as const;

export function ConfigStatus({ configuration }: { configuration?: EdgeConfigStatus }) {
  const sync = syncStates[configuration?.sync_status ?? "unknown"];
  return (
    <section className="edge-configuration" aria-labelledby="edge-configuration-heading">
      <h3 id="edge-configuration-heading">Configuration</h3>
      <dl className="readout">
        <DetailRow label="Server version">{configuration?.server_version ?? "-"}</DetailRow>
        <DetailRow label="Device version">{configuration?.device_version ?? "-"}</DetailRow>
        <DetailRow label="Sync status"><StatusBadge tone={sync.tone}>{sync.label}</StatusBadge></DetailRow>
        <DetailRow label="Last updated">
          {configuration ? <RelativeTime date={configuration.updated_at} /> : "-"}
        </DetailRow>
      </dl>
    </section>
  );
}
