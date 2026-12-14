import type { ApiEvent } from "../../api/types";
import { DELIVERY_BUDGET_SECONDS, deliverySeconds } from "../../utils/formatting";
import { Panel } from "../common/Panel";
import { RelativeTime } from "../common/RelativeTime";
import { Snapshot } from "../common/Snapshot";

export function EventList({ events, cameraName, onOpen, minConfidence, onConfidenceChange, reconnecting }: {
  events: ApiEvent[];
  cameraName: (id: number) => string;
  onOpen: (event: ApiEvent) => void;
  minConfidence: number;
  onConfidenceChange: (value: number) => void;
  reconnecting: boolean;
}) {
  const visible = events.filter((event) => event.confidence >= minConfidence);
  const unacknowledged = visible.filter((event) => !event.starred).length;
  return (
    <Panel title={`Events · ${unacknowledged} unacknowledged`} scroll toolbar={
      <>
        <label className="confidence-filter">
          Minimum confidence: {Math.round(minConfidence * 100)}%
          <input type="range" min={0} max={95} step={5} value={Math.round(minConfidence * 100)}
                 onChange={(event) => onConfidenceChange(event.target.valueAsNumber / 100)} />
        </label>
        {reconnecting && <p className="warning event-connection" role="status">Event connection interrupted. Reconnecting…</p>}
      </>
    }>
      {!visible.length ? <p className="muted">No matching events.</p> : (
        <ul className="events">
          {visible.slice(0, 100).map((event) => {
            const delay = deliverySeconds(event);
            return (
              <li key={event.id}>
                <button type="button" className={`event-row${event.starred ? " event-acknowledged" : ""}`}
                        onClick={() => onOpen(event)}>
                  <span className="event-thumb"><Snapshot path={event.snapshot_url} alt="" fallback="" /></span>
                  <span className="event-text">
                    <strong>{cameraName(event.camera_id)}</strong>
                    <span>{event.zone_id ?? "No zone"} · {(event.confidence * 100).toFixed(0)}%</span>
                    <span className="muted event-meta">
                      <RelativeTime date={event.detected_at} /> · {event.starred ? "Acknowledged" : "New"}
                      {!event.has_clip && " · No clip"}
                      {delay > DELIVERY_BUDGET_SECONDS && (
                        <> · <span className="warning" title={`Delivered ${delay.toFixed(0)}s after detection`}>Late</span></>
                      )}
                    </span>
                  </span>
                </button>
              </li>
            );
          })}
        </ul>
      )}
    </Panel>
  );
}
