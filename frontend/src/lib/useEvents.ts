import { useCallback, useEffect, useMemo, useState } from "react";
import { ApiError, apiFetch, getJson, type ApiEvent, type Page } from "../api";
import { readSse } from "./sse";

export type StreamState = "connecting" | "live" | "reconnecting";

const KEEP = 200;

/**
 * Recent events, kept current: one page from GET /events, then every new or
 * changed event from the SSE stream. The stream starts after the newest seq
 * already loaded, so nothing created in between is missed; after a dropped
 * connection it resumes from the last seq it saw.
 *
 * Merging is by event id, keeping the higher seq: a starred event or an
 * uploaded clip arrives again with the same id and replaces the old copy.
 */
export function useEvents() {
  const [byId, setById] = useState<Map<string, ApiEvent>>(new Map());
  const [stream, setStream] = useState<StreamState>("connecting");

  const merge = useCallback((incoming: ApiEvent[]) => {
    setById((prev) => {
      const next = new Map(prev);
      for (const e of incoming) {
        const old = next.get(e.id);
        if (!old || e.seq >= old.seq) next.set(e.id, e);
      }
      return next;
    });
  }, []);

  useEffect(() => {
    const ctrl = new AbortController();
    let lastSeq: number | null = null;

    (async () => {
      try {
        const page = await getJson<Page<ApiEvent>>(`/events?limit=${KEEP}`, { signal: ctrl.signal });
        merge(page.items);
        if (page.items.length) lastSeq = Math.max(...page.items.map((e) => e.seq));
      } catch {
        if (ctrl.signal.aborted) return;
      }

      for (let attempt = 0; !ctrl.signal.aborted; ) {
        try {
          const r = await apiFetch("/events/stream", {
            signal: ctrl.signal,
            headers: lastSeq != null ? { "Last-Event-ID": String(lastSeq) } : {},
          });
          setStream("live");
          attempt = 0;
          for await (const msg of readSse(r.body!)) {
            if (msg.id) lastSeq = Number(msg.id);
            if (msg.event === "event") merge([JSON.parse(msg.data)]);
          }
        } catch (e) {
          if (ctrl.signal.aborted) return;
          if (e instanceof ApiError && e.status === 401) return; // signed out
        }
        setStream("reconnecting");
        await sleep(Math.min(1000 * 2 ** attempt++, 15_000), ctrl.signal);
      }
    })();

    return () => ctrl.abort();
  }, [merge]);

  const events = useMemo(
    () => [...byId.values()]
      .sort((a, b) => b.detected_at.localeCompare(a.detected_at) || b.seq - a.seq)
      .slice(0, KEEP),
    [byId],
  );

  /** Acknowledge = star (until the API has an event status). */
  const setAcknowledged = useCallback(async (id: string, acknowledged: boolean) => {
    const r = await apiFetch(`/events/${id}/star`, { method: acknowledged ? "PUT" : "DELETE" });
    merge([await r.json()]);
  }, [merge]);

  /** Re-read one event: its media URLs are signed for 15 minutes only. */
  const reload = useCallback(async (id: string) => {
    const e = await getJson<ApiEvent>(`/events/${id}`);
    merge([e]);
    return e;
  }, [merge]);

  return { events, stream, setAcknowledged, reload };
}

function sleep(ms: number, signal: AbortSignal) {
  return new Promise<void>((resolve) => {
    const t = setTimeout(resolve, ms);
    signal.addEventListener("abort", () => { clearTimeout(t); resolve(); }, { once: true });
  });
}
