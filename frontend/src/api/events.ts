import { apiFetch } from "./auth";
import type { ApiEvent, Page } from "./types";

export async function listEvents(limit: number, signal: AbortSignal): Promise<Page<ApiEvent>> {
  return (await apiFetch(`/events?limit=${limit}`, { signal, cache: "no-store" })).json();
}

export async function getLatestClip(cameraId: number, signal: AbortSignal) {
  const response = await apiFetch(`/events?camera_id=${cameraId}&has_clip=true&limit=1`, { signal, cache: "no-store" });
  const page: Page<ApiEvent> = await response.json();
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
