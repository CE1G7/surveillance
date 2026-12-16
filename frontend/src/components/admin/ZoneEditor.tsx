import { useEffect, useRef, useState, type KeyboardEvent } from "react";
import { getLatestClip } from "../../api/events";
import { mediaUrl } from "../../api/client";
import type { ApiEvent, Zone } from "../../api/types";
import { useConfirm } from "../../hooks/useConfirm";
import { messageOf } from "../../utils/formatting";

type Point = Zone["polygon"][number];
type Preview =
  | { status: "loading" | "empty" }
  | { status: "ready"; event: ApiEvent }
  | { status: "error"; message: string };

function normalized(value: number) {
  return Math.round(Math.max(0, Math.min(1, value)) * 100000) / 100000;
}

const arrowOffsets: Record<string, Point | undefined> = {
  ArrowUp: [0, -1],
  ArrowDown: [0, 1],
  ArrowLeft: [-1, 0],
  ArrowRight: [1, 0],
};

export function ZoneEditor({ cameraId, zones, onChange, disabled }: {
  cameraId?: number;
  zones: Zone[];
  onChange: (zones: Zone[]) => void;
  disabled: boolean;
}) {
  const [selected, setSelected] = useState(0);
  const [selectedPoint, setSelectedPoint] = useState<number | null>(null);
  const [refresh, setRefresh] = useState(0);
  const [preview, setPreview] = useState<Preview>({ status: "loading" });
  const [imageStatus, setImageStatus] = useState<"loading" | "ready" | "error">("loading");
  const frame = useRef<HTMLDivElement>(null);
  const zone = zones[selected];
  const confirm = useConfirm();

  useEffect(() => {
    if (cameraId === undefined) return;
    const request = new AbortController();
    getLatestClip(cameraId, request.signal).then((event) => {
      if (!request.signal.aborted) setPreview(event ? { status: "ready", event } : { status: "empty" });
    }).catch((error: unknown) => {
      if (!request.signal.aborted) {
        setPreview({ status: "error", message: messageOf(error) });
      }
    });
    return () => request.abort();
  }, [cameraId, refresh]);

  const snapshot = preview.status === "ready" ? preview.event.snapshot_url : null;
  const ready = Boolean(snapshot) && imageStatus === "ready";

  function refreshPreview() {
    setPreview({ status: "loading" });
    setImageStatus("loading");
    setRefresh((value) => value + 1);
  }

  function selectZone(index: number) {
    setSelected(index);
    setSelectedPoint(null);
  }

  function updateZone(change: Partial<Zone>) {
    onChange(zones.map((entry, index) => index === selected ? { ...entry, ...change } : entry));
  }

  function addZone() {
    let number = zones.length + 1;
    while (zones.some((entry) => entry.name === `Zone ${number}`)) number++;
    onChange([...zones, { id: null, name: `Zone ${number}`, polygon: [] }]);
    selectZone(zones.length);
  }

  async function removeZone() {
    if (!await confirm({
      title: "Remove detection zone?",
      message: `Remove “${zone.name.trim() || "Untitled zone"}” and all its points? Save the camera to apply this change.`,
      confirmLabel: "Remove zone",
      variant: "danger",
    })) return;
    onChange(zones.filter((_, index) => index !== selected));
    selectZone(Math.max(0, Math.min(selected, zones.length - 2)));
  }

  function addPoint(point: Point) {
    if (!zone) return;
    updateZone({ polygon: [...zone.polygon, point] });
    setSelectedPoint(zone.polygon.length);
  }

  function pointAt(clientX: number, clientY: number): Point | undefined {
    const rect = frame.current?.getBoundingClientRect();
    if (!rect?.width || !rect.height) return;
    return [normalized((clientX - rect.left) / rect.width), normalized((clientY - rect.top) / rect.height)];
  }

  function movePoint(index: number, point: Point) {
    updateZone({ polygon: zone.polygon.map((entry, position) => position === index ? point : entry) });
  }

  function moveWithKeyboard(event: KeyboardEvent<HTMLButtonElement>, index: number, [x, y]: Point) {
    const offset = arrowOffsets[event.key];
    if (!offset) return;
    event.preventDefault();
    const step = event.shiftKey ? 0.05 : 0.01;
    movePoint(index, [normalized(x + offset[0] * step), normalized(y + offset[1] * step)]);
  }

  return (
    <section className="admin-zones" aria-label="Detection zones">
      <div className="admin-title">
        <h3>Detection zones</h3>
        {cameraId !== undefined && (
          <button type="button" disabled={disabled || preview.status === "loading"} onClick={refreshPreview}>
            Refresh snapshot
          </button>
        )}
      </div>
      {cameraId === undefined ? (
        <p className="muted">Save the camera first. A snapshot will be available once it has recorded a clip with a snapshot.</p>
      ) : (
        <>
          {preview.status === "loading" && <p role="status">Looking for the latest recorded clip…</p>}
          {preview.status === "empty" && <p className="muted">This camera has no recorded clips yet.</p>}
          {preview.status === "error" && (
            <p className="error" role="alert">Could not look up the latest clip: {preview.message}</p>
          )}
          {preview.status === "ready" && (
            <p className="muted">
              Latest clip · <time dateTime={preview.event.detected_at}>{new Date(preview.event.detected_at).toLocaleString()}</time>
              {!snapshot && " · No snapshot was recorded for this clip."}
            </p>
          )}
          {snapshot && imageStatus === "loading" && <p role="status">Loading snapshot…</p>}
          {snapshot && imageStatus === "error" && (
            <p className="error" role="alert">The snapshot could not be loaded. Try refreshing it.</p>
          )}
          {(zones.length > 0 || ready) && (
            <>
              <div className="admin-actions">
                {zones.length > 0 && (
                  <label className="admin-zone-select">Zone
                    <select value={selected} onChange={(event) => {
                      event.stopPropagation();
                      selectZone(Number(event.target.value));
                    }}>
                      {zones.map((entry, index) => (
                        <option key={index} value={index}>{entry.name || "Untitled zone"}</option>
                      ))}
                    </select>
                  </label>
                )}
                <button type="button" disabled={!ready || disabled} onClick={addZone}>Add zone</button>
              </div>
              {zone && (
                <>
                  <label>Zone name
                    <input value={zone.name} onChange={(event) => updateZone({ name: event.target.value })} />
                  </label>
                  <div className="admin-actions">
                    <button type="button" disabled={!ready || disabled} onClick={() => addPoint([0.5, 0.5])}>Add point at center</button>
                    <button type="button" disabled={!ready || disabled || selectedPoint === null} onClick={() => {
                      updateZone({ polygon: zone.polygon.filter((_, index) => index !== selectedPoint) });
                      setSelectedPoint(null);
                    }}>Remove selected point</button>
                    <button type="button" className="danger" disabled={disabled} onClick={removeZone}>Remove zone</button>
                  </div>
                </>
              )}
            </>
          )}
          {ready && zone && (
            <p className="muted">
              Click the snapshot to place points; the last point connects back to the first. Drag a point to move it, or focus it and use the arrow keys.
            </p>
          )}
          {snapshot && imageStatus !== "error" && (
            <div className="admin-zone-frame" ref={frame}>
              <img src={mediaUrl(snapshot)} alt="Snapshot from this camera’s latest recorded clip"
                   onLoad={() => setImageStatus("ready")} onError={() => setImageStatus("error")} />
              {ready && (
                <>
                  <svg viewBox="0 0 1 1" preserveAspectRatio="none" aria-hidden="true"
                       className={zone && !disabled ? "admin-zone-draw" : undefined}
                       onClick={(event) => {
                         if (disabled) return;
                         const point = pointAt(event.clientX, event.clientY);
                         if (point) addPoint(point);
                       }}>
                    {zones.map((entry, index) => (
                      <polygon key={index} className={index === selected ? "admin-zone-active" : undefined}
                               points={entry.polygon.map((point) => point.join(",")).join(" ")}
                               vectorEffect="non-scaling-stroke" />
                    ))}
                  </svg>
                  {zone?.polygon.map(([x, y], index) => (
                    <button type="button" key={index} className="admin-zone-point" disabled={disabled}
                            style={{ left: `${x * 100}%`, top: `${y * 100}%` }}
                            aria-label={`Point ${index + 1}`} aria-pressed={selectedPoint === index}
                            onClick={() => setSelectedPoint(index)} onFocus={() => setSelectedPoint(index)}
                            onKeyDown={(event) => moveWithKeyboard(event, index, [x, y])}
                            onPointerDown={(event) => {
                              if (event.button !== 0) return;
                              setSelectedPoint(index);
                              event.currentTarget.setPointerCapture(event.pointerId);
                            }}
                            onPointerMove={(event) => {
                              if (!event.currentTarget.hasPointerCapture(event.pointerId)) return;
                              const point = pointAt(event.clientX, event.clientY);
                              if (point) movePoint(index, point);
                            }}>{index + 1}</button>
                  ))}
                </>
              )}
            </div>
          )}
        </>
      )}
    </section>
  );
}
