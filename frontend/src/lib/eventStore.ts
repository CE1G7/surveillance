import type { ApiEvent } from "../api";

export const KEEP = 200;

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
    if (old && (old.seq > event.seq || (old.seq === event.seq && !requestedId))) continue;
    if (opened?.id === event.id) opened = event;
    recent.set(event.id, event);
  }
  const sorted = [...recent.values()].sort((a, b) =>
    Date.parse(b.detected_at) - Date.parse(a.detected_at) || b.seq - a.seq);
  return { recent: new Map(sorted.slice(0, KEEP).map(e => [e.id, e])), opened };
}

// Keep the playing resource across a star change, even if the API re-signed it.
// A same-version GET (or explicit refresh after a media error) can replace it.
export function videoSource(old: ApiEvent, next: ApiEvent, playing: string | null) {
  if (old.id === next.id && old.seq < next.seq && old.starred !== next.starred &&
      old.clip_url?.split("?")[0] === next.clip_url?.split("?")[0]) return playing;
  return next.clip_url;
}
