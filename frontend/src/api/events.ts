import { apiFetch } from "./auth";
import type { ApiEvent, Page } from "./types";

export interface EventQuery {
  from?: string;
  to?: string;
  area_id?: number;
  camera_id?: number;
  min_confidence?: number;
  starred?: boolean;
  has_clip?: boolean;
  page?: number;
  limit?: number;
}

const search = (query: EventQuery) => {
  const params = new URLSearchParams();
  for (const [key, value] of Object.entries(query)) if (value !== undefined) params.set(key, String(value));
  return params.toString();
};

export async function listEvents(query: EventQuery, signal: AbortSignal): Promise<Page<ApiEvent>> {
  return (await apiFetch(`/events?${search(query)}`, { signal, cache: "no-store" })).json();
}

export async function latestPerCamera(signal: AbortSignal): Promise<ApiEvent[]> {
  return (await apiFetch("/events/latest-per-camera", { signal, cache: "no-store" })).json();
}

export async function getLatestClip(cameraId: number, signal: AbortSignal) {
  const page = await listEvents({ camera_id: cameraId, has_clip: true, limit: 1 }, signal);
  return page.items[0] ?? null;
}

export async function getEvent(id: string, signal: AbortSignal): Promise<ApiEvent> {
  return (await apiFetch(`/events/${id}`, { signal, cache: "no-store" })).json();
}

export async function acknowledgeEvent(id: string, acknowledged: boolean): Promise<ApiEvent> {
  return (await apiFetch(`/events/${id}/star`, { method: acknowledged ? "PUT" : "DELETE" })).json();
}

export async function openEventStream(lastSeq: number | null, signal: AbortSignal) {
  const response = await apiFetch("/events/stream", {
    signal,
    headers: lastSeq === null ? {} : { "Last-Event-ID": String(lastSeq) },
  });
  if (!response.body) throw new Error("Missing event stream.");
  return response.body;
}
