import { useMemo, useState } from "react";
import type { ApiEvent, User } from "../api/types";
import { EdgeStatus } from "../components/common/EdgeStatus";
import { PageHeader, type PageLink } from "../components/common/PageHeader";
import { CameraGrid } from "../components/operator/CameraGrid";
import { EventList } from "../components/operator/EventList";
import { EventDetail } from "../components/operator/EventDetail";
import { useEdgeStatus } from "../hooks/useEdgeStatus";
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

  const { status, failed } = useEdgeStatus();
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
        <CameraGrid cameras={cameras} error={error} retry={retry} events={events} cameraStatuses={status?.cameras}
                    showZones={showZones} onOpen={setOpened} />
        <aside className="operator-sidebar" aria-label="Edge status and events">
          <EdgeStatus status={status} failed={failed} />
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
