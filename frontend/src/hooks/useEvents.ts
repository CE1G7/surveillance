import { useCallback, useEffect, useMemo, useState } from "react";
import { ApiError } from "../api/client";
import { acknowledgeEvent, getEvent, listEvents, openEventStream } from "../api/events";
import type { ApiEvent } from "../api/types";
import { messageOf } from "../utils/formatting";
import { KEEP, mergeEvents, type EventStore } from "../lib/eventStore";
import { syncEvents, type StreamState } from "../lib/eventSync";
import { readSse } from "../utils/sse";

export { compareEvents } from "../lib/eventStore";
export type { StreamState } from "../lib/eventSync";

export function useEvents() {
  const [{ recent, opened }, setStore] = useState<EventStore>({ recent: new Map(), opened: null });
  const [stream, setStream] = useState<StreamState>("connecting");
  const [refresh, setRefresh] = useState(0);
  const [loading, setLoading] = useState(false);
  const [loadError, setLoadError] = useState("");
  const reload = useCallback(() => setRefresh(n => n + 1), []);
  const open = useCallback((event: ApiEvent | null) => {
    setLoadError("");
    setLoading(!!event);
    setStore(prev => {
      const live = event && prev.recent.get(event.id);
      return { ...prev, opened: event && live && live.seq > event.seq ? live : event };
    });
  }, []);
  const merge = useCallback((incoming: ApiEvent[]) => {
    setStore(prev => mergeEvents(prev, incoming));
  }, []);

  useEffect(() => {
    const ctrl = new AbortController();
    void syncEvents({
      signal: ctrl.signal,
      list: async (signal) => (await listEvents({ limit: KEEP }, signal)).items,
      openStream: async (headers, signal) => readSse(await openEventStream(Number(headers["Last-Event-ID"] ?? 0), signal)),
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
    setLoading(true);
    setLoadError("");
    (async () => {
      for (let n = 0; n < (waiting ? 12 : 3) && !signal.aborted; n++) {
        try {
          const event = await getEvent(id, signal);
          if (signal.aborted) return;
          setLoadError("");
          setStore(prev => mergeEvents(prev, [event], id));
          if (event.id === id && event.has_clip) return;
        } catch (e) {
          if (signal.aborted) return;
          setLoadError(messageOf(e));
          if (e instanceof ApiError && e.status === 401) return;
        } finally {
          if (!signal.aborted) setLoading(false);
        }
        await sleep(Math.min(2000 * 2 ** n, 30_000), signal);
      }
    })();
    return () => ctrl.abort();
  }, [id, waiting, refresh]);

  const events = useMemo(() => [...recent.values()], [recent]);
  const setAcknowledged = useCallback(async (id: string, acknowledged: boolean) => {
    const saved = await acknowledgeEvent(id, acknowledged);
    merge([saved]);
    return saved;
  }, [merge]);

  return { events, opened, open, stream, setAcknowledged, reload, loading, loadError };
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
