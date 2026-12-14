import { useMemo, useState } from "react";
import type { ApiEvent, User } from "../api/types";
import { PageHeader, type PageLink } from "../components/common/PageHeader";
import { CameraGrid } from "../components/operator/CameraGrid";
import { EdgeStatus } from "../components/operator/EdgeStatus";
import { EventList } from "../components/operator/EventList";
import { EventDetail } from "../components/operator/EventDetail";
import { useAreaStatus } from "../hooks/useAreaStatus";
import { useCameras } from "../hooks/useCameras";
import { useEvents } from "../hooks/useEvents";
import "../styles/operator.css";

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
  const [opened, setOpened] = useState<ApiEvent | null>(null);

  const areaIds = useMemo(() => [...new Set(cameras?.map((camera) => camera.area_id))], [cameras]);
  const { areas, failed } = useAreaStatus(areaIds);
  const cameraNames = useMemo(() => new Map(cameras?.map((camera) => [camera.id, camera.name])), [cameras]);
  const currentEvent = opened && (events.find((event) => event.id === opened.id) ?? opened);
  const cameraName = (id: number) => cameraNames.get(id) ?? `Camera ${id}`;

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
          <EventList events={events} cameraName={cameraName} onOpen={setOpened}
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
