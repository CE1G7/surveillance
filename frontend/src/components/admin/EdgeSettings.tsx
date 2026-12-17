import { useState } from "react";
import type { AdminEdgeConfig } from "../../api/edgeConfig";
import type { EdgeConfigStatus } from "../../api/types";
import { useEdgeStatus } from "../../hooks/useEdgeStatus";
import { EdgeStatus } from "../common/EdgeStatus";
import { ConfigStatus } from "./ConfigStatus";
import { EdgeSettingsForm } from "./EdgeSettingsForm";

export function EdgeSettings({ busy, onBusyChange, onDirtyChange }: {
  busy: boolean;
  onBusyChange: (busy: boolean) => void;
  onDirtyChange: (dirty: boolean) => void;
}) {
  const { status, failed, refresh } = useEdgeStatus();
  const [saved, setSaved] = useState<AdminEdgeConfig>();
  const polled = status?.configuration;
  // Show the saved server version immediately, while waiting for a fresh heartbeat status.
  const configuration: EdgeConfigStatus | undefined = saved && polled && saved.version > polled.server_version
    ? {
        ...polled,
        server_version: saved.version,
        updated_at: saved.updated_at,
        sync_status: polled.sync_status === "in_sync" ? "pending" : polled.sync_status,
      }
    : polled;

  return (
    <div className="admin-grid">
      <EdgeStatus status={status} failed={failed}><ConfigStatus configuration={configuration} /></EdgeStatus>
      <EdgeSettingsForm busy={busy} onBusyChange={onBusyChange} onDirtyChange={onDirtyChange} onSaved={(config) => {
        setSaved(config);
        refresh();
      }} />
    </div>
  );
}
