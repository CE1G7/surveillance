import { useState } from "react";
import type { ApiEvent, Camera } from "../../api/types";
import { StatusBadge } from "../common/Panel";
import { RelativeTime } from "../common/RelativeTime";
import { Snapshot } from "../common/Snapshot";

export function CameraPane({ camera, latest, showZones, streaming, onOpen }: {
  camera: Camera;
  latest?: ApiEvent;
  showZones: boolean;
  streaming?: boolean | null;
  onOpen: (event: ApiEvent) => void;
}) {
  const path = latest?.snapshot_url;
  const [image, setImage] = useState<{ path: typeof path; width: number; height: number }>();
  const preview = (
    <>
      <Snapshot event={latest} alt="" fallback={latest ? "No snapshot available" : "No events yet"}
                onLoad={({ currentTarget }) => setImage({
                  path, width: currentTarget.naturalWidth, height: currentTarget.naturalHeight,
                })} />
      {showZones && camera.zones.length > 0 && image && image.path === path && (
        <svg viewBox={`0 0 ${image.width} ${image.height}`} preserveAspectRatio="xMidYMid meet" aria-hidden="true">
          <g transform={`scale(${image.width} ${image.height})`}>
            {camera.zones.map((zone, index) => (
              <polygon key={zone.id ?? index} points={zone.polygon.map((point) => point.join(",")).join(" ")}
                       vectorEffect="non-scaling-stroke" />
            ))}
          </g>
        </svg>
      )}
    </>
  );
  return (
    <figure className="camera-card">
      {latest ? (
        <button className="camera-frame" type="button" onClick={() => onOpen(latest)}
                aria-label={`Open latest event for ${camera.name}`}>{preview}</button>
      ) : <div className="camera-frame">{preview}</div>}
      <figcaption className="camera-caption">
        <strong>{camera.name}</strong>
        <span className="muted">{camera.kind}</span>
        {!camera.enabled ? <StatusBadge tone="muted">Disabled</StatusBadge>
          : streaming == null ? <StatusBadge tone="muted">Unknown</StatusBadge>
          : streaming ? <StatusBadge tone="ok">Streaming</StatusBadge>
          : <StatusBadge tone="warning">No signal</StatusBadge>}
        {latest && <span className="camera-age muted"><RelativeTime date={latest.detected_at} /></span>}
        {showZones && camera.zones.length > 0 && (
          <span className="camera-zones muted">Zones: {camera.zones.map((zone) => zone.name).join(", ")}</span>
        )}
      </figcaption>
    </figure>
  );
}
