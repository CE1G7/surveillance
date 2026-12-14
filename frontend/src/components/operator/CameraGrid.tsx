import { useMemo } from "react";
import type { ApiEvent, AreaStatus, Camera } from "../../api/types";
import { CameraPane } from "./CameraPane";

export function CameraGrid({ cameras, error, retry, events, areas, showZones, onOpen }: {
  cameras?: Camera[];
  error: string;
  retry: () => void;
  events: ApiEvent[];
  areas: AreaStatus[];
  showZones: boolean;
  onOpen: (event: ApiEvent) => void;
}) {
  const latest = useMemo(() => {
    const result = new Map<number, ApiEvent>();
    for (const event of events) if (!result.has(event.camera_id)) result.set(event.camera_id, event);
    return result;
  }, [events]);
  const streaming = new Map(areas.flatMap((area) =>
    area.cameras.map((camera) => [camera.camera_id, area.edge_online ? camera.streaming : null] as const)));

  return (
    <section className="camera-grid" aria-label="Cameras">
      {error ? (
        <div>
          <p className="error" role="alert">Cameras could not be loaded: {error}</p>
          <button type="button" onClick={retry}>Retry</button>
        </div>
      ) : !cameras ? <p className="muted" role="status">Loading cameras…</p>
        : !cameras.length ? <p className="muted">No cameras in your areas.</p> : null}
      {cameras?.map((camera) => (
        <CameraPane key={camera.id} camera={camera} latest={latest.get(camera.id)} showZones={showZones}
                    streaming={streaming.get(camera.id)} onOpen={onOpen} />
      ))}
    </section>
  );
}
