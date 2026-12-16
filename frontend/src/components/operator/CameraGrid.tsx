import type { ApiEvent, Camera, EdgeCameraStatus } from "../../api/types";
import { CameraPane } from "./CameraPane";

export function CameraGrid({ cameras, error, retry, latest, cameraStatuses, showZones, onOpen }: {
  cameras?: Camera[];
  error: string;
  retry: () => void;
  latest: ReadonlyMap<number, ApiEvent>;
  cameraStatuses?: EdgeCameraStatus[];
  showZones: boolean;
  onOpen: (event: ApiEvent) => void;
}) {
  const streaming = new Map(cameraStatuses?.map((camera) => [camera.camera_id, camera.streaming]));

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
