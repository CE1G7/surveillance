import { useEffect, useMemo, useState } from "react";
import { listEvents } from "../api/events";
import type { ApiEvent } from "../api/types";
import { messageOf } from "../utils/formatting";
import { compareEvents, loadWithRetry } from "./useEvents";

export interface Filters {
  from: string;
  to: string;
  areaId: number | null;
  cameraId: number | null;
  acknowledged: boolean | null;
  page: number;
}

export const NO_FILTERS: Filters = {
  from: "", to: "", areaId: null, cameraId: null, acknowledged: null, page: 1,
};

export const PAGE_SIZE = 25;

const DEBOUNCE_MS = 300;

/**
 * Both bounds are sent without an offset, which the API reads as UTC, so the
 * browser's timezone never enters. `to` is exclusive in the API
 * (detected_at < until), so a picked date is sent as the following midnight:
 * the window is then exactly that UTC day, final second included.
 */
const dayAfter = (date: string) => new Date(Date.parse(`${date}T00:00:00Z`) + 86_400_000).toISOString().slice(0, 19);

export const isFiltered = ({ from, to, areaId, cameraId, acknowledged }: Filters) =>
  Boolean(from || to || areaId !== null || cameraId !== null || acknowledged !== null);

type SearchFilters = Filters & { minConfidence: number };

const matches = (e: ApiEvent, f: SearchFilters) =>
  e.confidence >= f.minConfidence
  && (!f.from || e.detected_at >= f.from)
  && (!f.to || e.detected_at < dayAfter(f.to))
  && (f.areaId === null || e.area_id === f.areaId)
  && (f.cameraId === null || e.camera_id === f.cameraId)
  && (f.acknowledged === null || e.starred === f.acknowledged);

/**
 * One page of GET /events. The server applies all filters before pagination.
 *
 * `live` are the unfiltered events from useEvents, which owns the stream. On the
 * first page a live event is merged in only if it matches the active filter, so
 * a non-matching one never appears. A listed event that stops matching -- one
 * acknowledged while "New" is selected -- stays until the next query, so a row
 * never disappears under the operator's hands. Later pages are shown as the
 * server returned them.
 */
export function useEventSearch(filters: SearchFilters, live: ApiEvent[]) {
  const [result, setResult] = useState<{ query: SearchFilters; items: ApiEvent[]; total: number }>();
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [attempt, setAttempt] = useState(0);
  const [query, setQuery] = useState(filters);

  useEffect(() => {
    const timer = setTimeout(() => setQuery(filters), DEBOUNCE_MS);
    return () => clearTimeout(timer);
  }, [filters]);

  useEffect(() => {
    const request = new AbortController();
    setLoading(true);
    setError("");
    void loadWithRetry(request.signal, () => listEvents({
      from: query.from || undefined,
      to: query.to ? dayAfter(query.to) : undefined,
      area_id: query.areaId ?? undefined,
      camera_id: query.cameraId ?? undefined,
      min_confidence: query.minConfidence,
      starred: query.acknowledged ?? undefined,
      page: query.page,
      limit: PAGE_SIZE,
    }, request.signal), (page) => setResult({ query, items: page.items, total: page.total }), (failed, failure) => {
      setError(failed ? messageOf(failure) : "");
      setLoading(false);
    });
    return () => request.abort();
  }, [query, attempt]);

  const current = result?.query === filters ? result : undefined;
  const items = useMemo(() => {
    if (filters.page !== 1) return current?.items ?? [];
    const next = new Map(current?.items.map((e) => [e.id, e]));
    for (const e of live) {
      const old = next.get(e.id);
      if (old) {
        if (e.seq >= old.seq) next.set(e.id, e);
      } else if (matches(e, filters)) {
        next.set(e.id, e);
      }
    }
    return [...next.values()].sort(compareEvents).slice(0, PAGE_SIZE);
  }, [current, live, filters]);

  function retry() {
    setError("");
    setAttempt((value) => value + 1);
  }

  // The first matching SSE alert can arrive after an empty search response.
  return {
    items, total: Math.max(current?.total ?? 0, items.length),
    loading: loading || filters !== query, error: filters === query ? error : "", retry,
  };
}
