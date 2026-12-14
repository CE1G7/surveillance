import { useCallback, useEffect, useMemo, useState } from "react";
import { ApiError } from "../api/client";
import { acknowledgeEvent, listEvents, openEventStream } from "../api/events";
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
  const [stream, setStream] = useState<StreamState>("connecting");

  const merge = useCallback((incoming: ApiEvent[]) => {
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
  }, []);

  useEffect(() => {
    const ctrl = new AbortController();
    let lastSeq: number | null = null;

    (async () => {
      try {
        const page = await listEvents({ limit: KEEP }, ctrl.signal);
        if (ctrl.signal.aborted) return;
        merge(page.items);
        lastSeq = Math.max(0, ...page.items.map((e) => e.seq));
      } catch {
        if (ctrl.signal.aborted) return;
      }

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
    })();

    return () => ctrl.abort();
  }, [merge]);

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

  return { events, stream, setAcknowledged };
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
