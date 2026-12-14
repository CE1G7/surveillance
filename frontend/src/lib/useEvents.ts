import { useCallback, useEffect, useMemo, useState } from "react";
import { ApiError, apiFetch, getJson, type ApiEvent, type Page } from "../api";
import { KEEP, mergeEvents, type EventStore } from "./eventStore";
import { readSse } from "./sse";

export type StreamState = "connecting" | "live" | "reconnecting";

export function useEvents() {
  const [{ recent, opened }, setStore] = useState<EventStore>({ recent: new Map(), opened: null });
  const [stream, setStream] = useState<StreamState>("connecting");
  const [refresh, setRefresh] = useState(0);
  const reload = useCallback(() => setRefresh(n => n + 1), []);
  const open = useCallback((event: ApiEvent | null) => {
    setStore(prev => ({ ...prev, opened: event && (prev.recent.get(event.id) ?? event) }));
  }, []);
  const merge = useCallback((incoming: ApiEvent[]) => {
    setStore(prev => mergeEvents(prev, incoming));
  }, []);

  useEffect(() => {
    const ctrl = new AbortController();
    const { signal } = ctrl;
    let lastSeq: number | null = null;
    (async () => {
      try {
        const page = await getJson<Page<ApiEvent>>(`/events?limit=${KEEP}`, { signal });
        if (signal.aborted) return;
        merge(page.items);
        // An empty area still has a cursor. Cover arrivals between GET and SSE.
        lastSeq = Math.max(0, ...page.items.map(e => e.seq));
      } catch {
        if (signal.aborted) return;
      }

      for (let attempt = 0; !signal.aborted; ) {
        try {
          const r = await apiFetch("/events/stream", {
            signal, headers: lastSeq != null ? { "Last-Event-ID": String(lastSeq) } : {},
          });
          if (signal.aborted) return;
          if (attempt) reload();
          setStream("live");
          attempt = 0;
          for await (const msg of readSse(r.body!)) {
            if (signal.aborted) return;
            if (msg.event === "event") merge([JSON.parse(msg.data)]);
            if (msg.id) lastSeq = Math.max(lastSeq ?? 0, Number(msg.id));
          }
        } catch (e) {
          if (signal.aborted || (e instanceof ApiError && e.status === 401)) return;
        }
        setStream("reconnecting");
        await sleep(Math.min(1000 * 2 ** attempt++, 15_000), signal);
      }
    })();
    return () => ctrl.abort();
  }, [merge, reload]);

  const id = opened?.id;
  const waiting = opened && !opened.has_clip;
  useEffect(() => {
    if (!id) return;
    const ctrl = new AbortController();
    const { signal } = ctrl;
    (async () => {
      for (let n = 0; n < (waiting ? 12 : 3) && !signal.aborted; n++) {
        try {
          const event: ApiEvent = await getJson<ApiEvent>(`/events/${id}`, { signal });
          if (signal.aborted) return;
          setStore(prev => mergeEvents(prev, [event], id));
          if (event.id === id && event.has_clip) return;
        } catch (e) {
          if (signal.aborted || (e instanceof ApiError && e.status === 401)) return;
        }
        await sleep(Math.min(2000 * 2 ** n, 30_000), signal);
      }
    })();
    return () => ctrl.abort();
  }, [id, waiting, refresh]);

  const events = useMemo(() => [...recent.values()], [recent]);
  const setAcknowledged = useCallback(async (id: string, acknowledged: boolean) => {
    const r = await apiFetch(`/events/${id}/star`, { method: acknowledged ? "PUT" : "DELETE" });
    merge([await r.json()]);
  }, [merge]);

  return { events, opened, open, stream, setAcknowledged, reload };
}

function sleep(ms: number, signal: AbortSignal) {
  return new Promise<void>((resolve) => {
    function finish() {
      clearTimeout(timer);
      signal.removeEventListener("abort", finish);
      resolve();
    }
    const timer = setTimeout(finish, ms);
    signal.addEventListener("abort", finish, { once: true });
    if (signal.aborted) finish();
  });
}
