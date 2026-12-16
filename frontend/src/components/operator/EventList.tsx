import type { Area, ApiEvent, Camera } from "../../api/types";
import { NO_FILTERS, PAGE_SIZE, isFiltered, type Filters } from "../../hooks/useEventSearch";
import { DELIVERY_BUDGET_SECONDS, deliverySeconds } from "../../utils/formatting";
import { Panel } from "../common/Panel";
import { RelativeTime } from "../common/RelativeTime";
import { Snapshot } from "../common/Snapshot";

export function EventList({
  events, total, unacknowledged, loading, error, retry, filters, onFilters, cameras, areas,
  cameraName, onOpen, minConfidence, onConfidenceChange, reconnecting, historyFailed, previewsFailed,
}: {
  events: ApiEvent[];
  total: number;
  unacknowledged: number;
  loading: boolean;
  error: string;
  retry: () => void;
  filters: Filters;
  onFilters: (filters: Filters) => void;
  cameras?: Camera[];
  areas?: Area[];
  cameraName: (id: number) => string;
  onOpen: (event: ApiEvent) => void;
  minConfidence: number;
  onConfidenceChange: (value: number) => void;
  reconnecting: boolean;
  historyFailed: boolean;
  previewsFailed: boolean;
}) {
  const visible = events.filter((event) => event.confidence >= minConfidence);
  const pages = Math.max(1, Math.ceil(total / PAGE_SIZE));
  return (
    <Panel title={`Events · ${unacknowledged} unacknowledged`} scroll toolbar={
      <>
        <EventFilters filters={filters} onFilters={onFilters} cameras={cameras} areas={areas} />
        <label className="confidence-filter">
          Minimum confidence: {Math.round(minConfidence * 100)}%
          <input type="range" min={0} max={95} step={5} value={Math.round(minConfidence * 100)}
                 onChange={(event) => onConfidenceChange(event.target.valueAsNumber / 100)} />
        </label>
        {reconnecting && <p className="warning event-connection" role="status">Event connection interrupted. Reconnecting…</p>}
        {historyFailed && <p className="warning event-connection" role="status">Recent event history is incomplete.</p>}
        {previewsFailed && <p className="warning event-connection" role="status">Some camera previews may be missing.</p>}
      </>
    }>
      {error && (
        <>
          <p className="error" role="alert">Events could not be loaded: {error}</p>
          <button type="button" onClick={retry}>Retry</button>
        </>
      )}
      {!events.length && error ? null
        : loading && !events.length ? <p className="muted" role="status">Loading events…</p>
        : !events.length ? <EmptyEvents filtered={isFiltered(filters)} />
        : !visible.length ? (
          <p className="muted">No event on this page reaches {Math.round(minConfidence * 100)}% confidence.</p>
        ) : (
        <ul className="events">
          {visible.map((event) => {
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
      {total > 0 && !error && (
        <nav className="event-paging" aria-label="Event pages">
          <button type="button" disabled={filters.page <= 1}
                  onClick={() => onFilters({ ...filters, page: filters.page - 1 })}>Previous</button>
          <span className="muted">Page {filters.page} of {pages} · {total} matching</span>
          <button type="button" disabled={filters.page >= pages}
                  onClick={() => onFilters({ ...filters, page: filters.page + 1 })}>Next</button>
        </nav>
      )}
    </Panel>
  );
}

/**
 * A filtered list that found nothing must not read like a quiet perimeter:
 * an operator has to be able to tell the two apart at a glance.
 */
function EmptyEvents({ filtered }: { filtered: boolean }) {
  if (filtered) return <p className="muted">No events match these filters.</p>;
  return <p className="muted">No events recorded yet.</p>;
}

function EventFilters({ filters, onFilters, cameras, areas }: {
  filters: Filters;
  onFilters: (filters: Filters) => void;
  cameras?: Camera[];
  areas?: Area[];
}) {
  const set = (patch: Partial<Filters>) => onFilters({ ...filters, ...patch, page: 1 });
  return (
    <div className="event-filters">
      <label>From
        <input type="date" value={filters.from} max={filters.to || undefined}
               onChange={(e) => set({ from: e.target.value })} />
      </label>
      <label>To
        <input type="date" value={filters.to} min={filters.from || undefined}
               onChange={(e) => set({ to: e.target.value })} />
      </label>
      <label>Camera
        <select value={filters.cameraId ?? ""}
                onChange={(e) => set({ cameraId: e.target.value ? Number(e.target.value) : null })}>
          <option value="">All cameras</option>
          {cameras?.map((camera) => <option key={camera.id} value={camera.id}>{camera.name}</option>)}
        </select>
      </label>
      <label>Area
        <select value={filters.areaId ?? ""}
                onChange={(e) => set({ areaId: e.target.value ? Number(e.target.value) : null })}>
          <option value="">All areas</option>
          {areas?.map((area) => <option key={area.id} value={area.id}>{area.name}</option>)}
        </select>
      </label>
      <label>Status
        <select value={filters.acknowledged === null ? "" : String(filters.acknowledged)}
                onChange={(e) => set({ acknowledged: e.target.value ? e.target.value === "true" : null })}>
          <option value="">Any status</option>
          <option value="false">New</option>
          <option value="true">Acknowledged</option>
        </select>
      </label>
      <button type="button" disabled={!isFiltered(filters)} onClick={() => onFilters(NO_FILTERS)}>Reset</button>
    </div>
  );
}
