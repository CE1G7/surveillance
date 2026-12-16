import { useEffect, useMemo, useState } from "react";
import type { ApiEvent, User } from "../api/types";
import { EdgeStatus } from "../components/common/EdgeStatus";
import { PageHeader, type PageLink } from "../components/common/PageHeader";
import { CameraGrid } from "../components/operator/CameraGrid";
import { EventList } from "../components/operator/EventList";
import { EventDetail } from "../components/operator/EventDetail";
import { useEdgeStatus } from "../hooks/useEdgeStatus";
import { useAreas } from "../hooks/useAreas";
import { useCameras } from "../hooks/useCameras";
import { useEvents } from "../hooks/useEvents";
import { useEventSearch, type Filters } from "../hooks/useEventSearch";
import "../styles/operator.css";

function readFilters(): Filters {
  const params = new URLSearchParams(location.search);
  const id = (key: string) => {
    const raw = params.get(key) ?? "";
    const value = Number(raw);
    return /^\d+$/.test(raw) && Number.isSafeInteger(value) && value > 0 ? value : null;
  };
  const date = (key: string) => {
    const raw = params.get(key) ?? "";
    if (!/^\d{4}-\d{2}-\d{2}$/.test(raw) || raw.startsWith("0000")) return "";
    const parsed = new Date(`${raw}T00:00:00Z`);
    return Number.isFinite(parsed.getTime()) && parsed.toISOString().startsWith(raw) ? raw : "";
  };
  const status = params.get("status");
  return {
    from: date("from"),
    to: date("to"),
    areaId: id("area"),
    cameraId: id("camera"),
    acknowledged: status === "acknowledged" ? true : status === "new" ? false : null,
    page: id("page") ?? 1,
  };
}

function filtersUrl(filters: Filters) {
  const url = new URL(location.href);
  const set = (key: string, value: string) => {
    if (value) url.searchParams.set(key, value);
    else url.searchParams.delete(key);
  };
  set("from", filters.from);
  set("to", filters.to);
  set("area", filters.areaId === null ? "" : String(filters.areaId));
  set("camera", filters.cameraId === null ? "" : String(filters.cameraId));
  set("status", filters.acknowledged === null ? "" : filters.acknowledged ? "acknowledged" : "new");
  set("page", filters.page > 1 ? String(filters.page) : "");
  return url.pathname + url.search + url.hash;
}

export function OperatorPage({ user, adminLink, onSignOut, minConfidence, onConfidenceChange, showZones, onZonesChange }: {
  user: User;
  adminLink?: PageLink;
  onSignOut: () => void;
  minConfidence: number;
  onConfidenceChange: (value: number) => void;
  showZones: boolean;
  onZonesChange: (value: boolean) => void;
}) {
  const { cameras, error, retry } = useCameras();
  const { events, latest, stream, historyFailed, previewsFailed, setAcknowledged } = useEvents();
  const [filters, setFilters] = useState(readFilters);
  const searchFilters = useMemo(() => ({ ...filters, minConfidence }), [filters, minConfidence]);
  const search = useEventSearch(searchFilters, events);
  const allAreas = useAreas();
  const [opened, setOpened] = useState<ApiEvent | null>(null);


  // Replaced, not pushed: a filtered view can be reloaded or shared without
  // filling the history with one entry per keystroke.
  useEffect(() => { history.replaceState(null, "", filtersUrl(filters)); }, [filters]);

  const { status, failed } = useEdgeStatus();
  const cameraNames = useMemo(() => new Map(cameras?.map((camera) => [camera.id, camera.name])), [cameras]);
  const currentEvent = opened && (events.find((event) => event.id === opened.id)
    ?? search.items.find((event) => event.id === opened.id) ?? opened);
  const cameraName = (id: number) => cameraNames.get(id) ?? `Camera ${id}`;
  const unacknowledged = events.filter((event) => !event.starred).length;

  return (
    <div className="operator">
      <PageHeader title="Operator console" user={user} onSignOut={onSignOut}>
        <button type="button" aria-pressed={showZones} onClick={() => onZonesChange(!showZones)}>Zones</button>
        {adminLink && <a className="button-link" {...adminLink}>Admin</a>}
      </PageHeader>

      <main className="operator-layout">
        <CameraGrid cameras={cameras} error={error} retry={retry} latest={latest} cameraStatuses={status?.cameras}
                    showZones={showZones} onOpen={setOpened} />
        <aside className="operator-sidebar" aria-label="Edge status and events">
          <EdgeStatus status={status} failed={failed} />
          <EventList events={search.items} total={search.total} unacknowledged={unacknowledged}
                     loading={search.loading} error={search.error} retry={search.retry}
                     filters={filters} onFilters={setFilters} cameras={cameras} areas={allAreas}
                     cameraName={cameraName} onOpen={setOpened}
                     minConfidence={minConfidence} onConfidenceChange={(value) => {
                       onConfidenceChange(value);
                       if (filters.page !== 1) setFilters({ ...filters, page: 1 });
                     }}
                     historyFailed={historyFailed} previewsFailed={previewsFailed}
                     reconnecting={stream === "reconnecting"} />
        </aside>
      </main>

      {currentEvent && (
        <EventDetail key={currentEvent.id} event={currentEvent} cameraName={cameraName(currentEvent.camera_id)}
                     onClose={() => setOpened(null)} onAcknowledge={setAcknowledged} />
      )}
    </div>
  );
}
