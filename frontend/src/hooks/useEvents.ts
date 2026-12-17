import { useCallback, useEffect, useMemo, useState } from "react";
import { ApiError } from "../api/client";
import { acknowledgeEvent, getEvent, latestPerCamera, listEvents, openEventStream } from "../api/events";
import type { ApiEvent } from "../api/types";
import { messageOf } from "../utils/formatting";
import { KEEP, compareEvents, mergeEvents, type EventStore } from "../lib/eventStore";
import { syncEvents, type StreamState } from "../lib/eventSync";
import { readSse } from "../utils/sse";

export { compareEvents };
export type { StreamState } from "../lib/eventSync";

export function useEvents() {
  const [{ recent, opened }, setStore] = useState<EventStore>({ recent: new Map(), opened: null });
  const [latest, setLatest] = useState<Map<number, ApiEvent>>(new Map());
  const [historyFailed, setHistoryFailed] = useState(false);
  const [previewsFailed, setPreviewsFailed] = useState(false);
  const [stream, setStream] = useState<StreamState>("connecting");
  const [refresh, setRefresh] = useState(0);
  const [loading, setLoading] = useState(false);
  const [loadError, setLoadError] = useState("");
  const reload = useCallback(() => setRefresh(n => n + 1), []);

  const mergePreviews = useCallback((incoming: ApiEvent[]) => {
    setLatest((previous) => {
      const next = new Map(previous);
      for (const event of incoming) {
        const old = next.get(event.camera_id);
        if (!old || compareEvents(event, old) <= 0) next.set(event.camera_id, event);
      }
      return next;
    });
  }, []);

  const open = useCallback((event: ApiEvent | null) => {
    setLoadError("");
    setLoading(!!event);
    setStore(prev => {
      const live = event && prev.recent.get(event.id);
      return { ...prev, opened: event && live && live.seq > event.seq ? live : event };
    });
  }, []);

  const merge = useCallback((incoming: ApiEvent[]) => {
    mergePreviews(incoming);
    setStore(prev => mergeEvents(prev, incoming));
  }, [mergePreviews]);

  useEffect(() => {
    const ctrl = new AbortController();
    void loadWithRetry(ctrl.signal, () => latestPerCamera(ctrl.signal), mergePreviews, setPreviewsFailed);
    void syncEvents({
      signal: ctrl.signal,
      list: async (signal) => {
        try {
          const page = await listEvents({ limit: KEEP }, signal);
          if (!signal.aborted) setHistoryFailed(false);
          return page.items;
        } catch (e) {
          if (!signal.aborted) setHistoryFailed(true);
          throw e;
        }
      },
      openStream: async (headers, signal) => readSse(await openEventStream(Number(headers["Last-Event-ID"] ?? 0), signal)),
      merge,
      setStream,
      sleep,
      onReconnected: reload,
      isFatal: (e) => e instanceof ApiError && e.status === 401,
    });
    return () => ctrl.abort();
  }, [merge, mergePreviews, reload]);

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
          mergePreviews([event]);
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
  }, [id, waiting, refresh, mergePreviews]);

  const events = useMemo(() => [...recent.values()], [recent]);
  const setAcknowledged = useCallback(async (id: string, acknowledged: boolean) => {
    const saved = await acknowledgeEvent(id, acknowledged);
    merge([saved]);
    return saved;
  }, [merge]);

  return { events, latest, opened, open, stream, historyFailed, previewsFailed, setAcknowledged, reload, loading, loadError };
}

export async function loadWithRetry<T>(
  signal: AbortSignal, load: () => Promise<T>, apply: (data: T) => void, onStatus: (failed: boolean, error?: unknown) => void,
) {
  for (let attempt = 0; !signal.aborted; attempt++) {
    let data: T;
    try {
      data = await load();
    } catch (error) {
      if (signal.aborted) return;
      onStatus(true, error);
      if (error instanceof ApiError && error.status < 500 && error.status !== 429) return;
      await sleep(Math.min(1000 * 2 ** attempt, 15_000), signal);
      continue;
    }
    if (!signal.aborted) {
      apply(data);
      onStatus(false);
    }
    return;
  }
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
