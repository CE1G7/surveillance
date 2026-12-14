import type { AreaStatus } from "../../api/types";
import { DetailRow, Panel, StatusBadge } from "../common/Panel";
import { RelativeTime } from "../common/RelativeTime";

export function EdgeStatus({ areas, failed, noCameras }: { areas: AreaStatus[]; failed: number; noCameras: boolean }) {
  const offline = areas.some((area) => !area.edge_online);
  const lastHeartbeat = areas.reduce<string | null>((latest, area) => {
    const heartbeat = area.last_heartbeat;
    return heartbeat && (!latest || Date.parse(heartbeat) > Date.parse(latest)) ? heartbeat : latest;
  }, null);
  const badge = offline ? <StatusBadge tone="danger">Offline</StatusBadge>
    : failed > 0 ? <StatusBadge tone="warning">{areas.length ? "Status incomplete" : "Status unavailable"}</StatusBadge>
    : areas.length > 0 ? <StatusBadge tone="ok">Online</StatusBadge>
    : <StatusBadge tone="muted">{noCameras ? "No cameras" : "Awaiting status"}</StatusBadge>;

  return (
    <Panel title="Edge status" badge={badge} scroll>
      {areas.length > 0 && (
        <dl className="readout">
          <DetailRow label="Last heartbeat">
            {lastHeartbeat ? <RelativeTime date={lastHeartbeat} /> : "Never"}
          </DetailRow>
          {areas.map((area) => (
            <DetailRow key={area.area_id} label={areas.length > 1 || failed > 0 ? `Streaming · Area ${area.area_id}` : "Cameras streaming"}
                       warn={!area.edge_online}>
              {area.edge_online
                ? `${area.cameras.filter((camera) => camera.streaming).length}/${area.cameras.length}`
                : "Unknown"}
            </DetailRow>
          ))}
        </dl>
      )}
      {offline && <p className="warning">No current heartbeat from the edge device. New detections may not reach this console.</p>}
      {failed > 0 ? <p className="warning" role="status">Status unavailable for {failed} {failed === 1 ? "area" : "areas"}.</p>
        : areas.length === 0 && <p className="muted">{noCameras ? "No areas with cameras." : "Awaiting status…"}</p>}
    </Panel>
  );
}
