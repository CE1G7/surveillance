import type { ApiEvent } from "../api/types";

export const KEEP = 200;

export function compareEvents(a: ApiEvent, b: ApiEvent) {
  return Date.parse(b.detected_at) - Date.parse(a.detected_at) || b.seq - a.seq;
}

export interface EventStore {
  recent: Map<string, ApiEvent>;
  opened: ApiEvent | null;
}

export function mergeEvents(store: EventStore, incoming: ApiEvent[], requestedId?: string): EventStore {
  let { opened } = store;
  const recent = new Map(store.recent);
  for (const event of incoming) {
    // A detail GET may complete after the operator has moved to another event.
    if (requestedId && (opened?.id !== requestedId || event.id !== requestedId)) continue;
    const old = opened?.id === event.id ? opened : recent.get(event.id);
    if (old && old.seq > event.seq) continue;
    if (old?.seq === event.seq && !requestedId) {
      // Reconciliation re-signs media without changing seq. Renew the list
      // links without replacing the open detail or restarting its video.
      if (recent.has(event.id)) {
        recent.set(event.id, { ...old, snapshot_url: event.snapshot_url, clip_url: event.clip_url });
      }
      continue;
    }
    if (opened?.id === event.id) opened = event;
    recent.set(event.id, event);
  }
  const sorted = [...recent.values()].sort(compareEvents);
  return { recent: new Map(sorted.slice(0, KEEP).map(e => [e.id, e])), opened };
}

// Keep the playing resource across a star change, even if the API re-signed it.
// A same-version GET (or explicit refresh after a media error) can replace it.
export function videoSource(old: ApiEvent, next: ApiEvent, playing: string | null) {
  if (old.id === next.id && old.seq < next.seq && old.starred !== next.starred &&
      old.clip_url?.split("?")[0] === next.clip_url?.split("?")[0]) return playing;
  return next.clip_url;
}
