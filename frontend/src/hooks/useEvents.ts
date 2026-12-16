import { useCallback, useEffect, useMemo, useState } from "react";
import { ApiError } from "../api/client";
import { acknowledgeEvent, latestPerCamera, listEvents, openEventStream } from "../api/events";
import type { ApiEvent } from "../api/types";
import { readSse } from "../utils/sse";

type StreamState = "connecting" | "live" | "reconnecting";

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
  const [latest, setLatest] = useState<Map<number, ApiEvent>>(new Map());
  const [historyFailed, setHistoryFailed] = useState(false);
  const [previewsFailed, setPreviewsFailed] = useState(false);
  const [stream, setStream] = useState<StreamState>("connecting");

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

  const merge = useCallback((incoming: ApiEvent[]) => {
    mergePreviews(incoming);
    setById((prev) => {
      const next = new Map(prev);
      for (const e of incoming) {
        const old = next.get(e.id);
        if (!old || e.seq >= old.seq) next.set(e.id, e);
      }
      if (next.size <= KEEP) return next;
      return new Map(
        [...next].sort(([, a], [, b]) => compareEvents(a, b)).slice(0, KEEP),
      );
    });
  }, [mergePreviews]);

  useEffect(() => {
    const ctrl = new AbortController();
    let lastSeq: number | null = null;

    void loadWithRetry(ctrl.signal, () => latestPerCamera(ctrl.signal), mergePreviews, setPreviewsFailed);

    // Start streaming after the first history attempt, even if recovery is still pending.
    let started = false;
    void loadWithRetry(ctrl.signal, () => listEvents({ limit: KEEP }, ctrl.signal), (page) => {
      merge(page.items);
      lastSeq ??= Math.max(0, ...page.items.map((e) => e.seq));
    }, (failed) => {
      setHistoryFailed(failed);
      if (!started) {
        started = true;
        void connect();
      }
    });

    async function connect() {
      for (let attempt = 0; !ctrl.signal.aborted; ) {
        try {
          const body = await openEventStream(lastSeq, ctrl.signal);
          if (ctrl.signal.aborted) return;
          setStream("live");
          for await (const msg of readSse(body)) {
            if (msg.event !== "event") continue;
            const event: ApiEvent = JSON.parse(msg.data);
            merge([event]);
            lastSeq = event.seq;
            attempt = 0;
          }
        } catch (e) {
          if (ctrl.signal.aborted) return;
          if (e instanceof ApiError && e.status === 401) return; // signed out
        }
        if (ctrl.signal.aborted) return;
        setStream("reconnecting");
        await sleep(Math.min(1000 * 2 ** attempt++, 15_000), ctrl.signal);
      }
    }

    return () => ctrl.abort();
  }, [merge, mergePreviews]);

  const events = useMemo(
    () => [...byId.values()]
      .sort(compareEvents),
    [byId],
  );

  /** Acknowledge = star (until the API has an event status). */
  const setAcknowledged = useCallback(async (id: string, acknowledged: boolean) => {
    const saved = await acknowledgeEvent(id, acknowledged);
    merge([saved]);
    return saved;
  }, [merge]);

  return { events, latest, stream, historyFailed, previewsFailed, setAcknowledged };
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

export function compareEvents(a: ApiEvent, b: ApiEvent) {
  return Date.parse(b.detected_at) - Date.parse(a.detected_at) || b.seq - a.seq;
}

function sleep(ms: number, signal: AbortSignal) {
  return new Promise<void>((resolve) => {
    if (signal.aborted) return resolve();
    function done() {
      clearTimeout(timer);
      signal.removeEventListener("abort", done);
      resolve();
    }
    const timer = setTimeout(done, ms);
    signal.addEventListener("abort", done, { once: true });
  });
}
