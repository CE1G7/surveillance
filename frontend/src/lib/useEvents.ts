import { useCallback, useEffect, useMemo, useState } from "react";
import { ApiError, apiFetch, getJson, type ApiEvent, type Page } from "../api";
import { KEEP, mergeEvents, type EventStore } from "./eventStore";
import { syncEvents, type StreamState } from "./eventSync";
import { readSse } from "./sse";

export type { StreamState } from "./eventSync";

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
    void syncEvents({
      signal: ctrl.signal,
      list: async (signal) => (await getJson<Page<ApiEvent>>(`/events?limit=${KEEP}`, { signal })).items,
      openStream: async (headers, signal) => readSse((await apiFetch("/events/stream", { signal, headers })).body!),
      merge,
      setStream,
      sleep,
      onReconnected: reload,
      isFatal: (e) => e instanceof ApiError && e.status === 401,
    });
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
