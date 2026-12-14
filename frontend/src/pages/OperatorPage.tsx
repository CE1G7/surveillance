import { useEffect, useMemo, useState } from "react";
import type { ApiEvent, User } from "../api/types";
import { PageHeader, type PageLink } from "../components/common/PageHeader";
import { CameraGrid } from "../components/operator/CameraGrid";
import { EdgeStatus } from "../components/operator/EdgeStatus";
import { EventList } from "../components/operator/EventList";
import { EventDetail } from "../components/operator/EventDetail";
import { useAreas } from "../hooks/useAreas";
import { useAreaStatus } from "../hooks/useAreaStatus";
import { useCameras } from "../hooks/useCameras";
import { useEvents } from "../hooks/useEvents";
import { useEventSearch, type Filters } from "../hooks/useEventSearch";
import "../styles/operator.css";

function readFilters(): Filters {
  const params = new URLSearchParams(location.search);
  const id = (key: string) => params.get(key) ? Number(params.get(key)) : null;
  return {
    from: params.get("from") ?? "",
    to: params.get("to") ?? "",
    areaId: id("area"),
    cameraId: id("camera"),
    acknowledged: params.has("status") ? params.get("status") === "acknowledged" : null,
    page: Number(params.get("page") ?? 1),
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
  const { events, stream, setAcknowledged } = useEvents();
  const [filters, setFilters] = useState(readFilters);
  const search = useEventSearch(filters, events);
  const allAreas = useAreas();
  const [opened, setOpened] = useState<ApiEvent | null>(null);

  // Replaced, not pushed: a filtered view can be reloaded or shared without
  // filling the history with one entry per keystroke.
  useEffect(() => { history.replaceState(null, "", filtersUrl(filters)); }, [filters]);

  const areaIds = useMemo(() => [...new Set(cameras?.map((camera) => camera.area_id))], [cameras]);
  const { areas, failed } = useAreaStatus(areaIds);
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
        <CameraGrid cameras={cameras} error={error} retry={retry} events={events} areas={areas}
                    showZones={showZones} onOpen={setOpened} />
        <aside className="operator-sidebar" aria-label="Edge status and events">
          <EdgeStatus areas={areas} failed={failed} noCameras={cameras?.length === 0} />
          <EventList events={search.items} total={search.total} unacknowledged={unacknowledged}
                     loading={search.loading} error={search.error} retry={search.retry}
                     filters={filters} onFilters={setFilters} cameras={cameras} areas={allAreas}
                     cameraName={cameraName} onOpen={setOpened}
                     minConfidence={minConfidence} onConfidenceChange={onConfidenceChange}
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
