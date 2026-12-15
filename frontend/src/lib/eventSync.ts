import type { ApiEvent } from "../api/types";
import type { SseMessage } from "../utils/sse";

export type StreamState = "connecting" | "live" | "reconnecting";

/**
 * Keeps the event list in sync: a baseline `GET /events`, then the SSE stream
 * resumed from a cursor (`Last-Event-ID`).
 *
 * - The stream is never opened without a baseline: if the first GET fails it is
 *   retried (with backoff) instead of assuming the stream alone gives the history.
 * - After every interruption of the stream the list is fetched again
 *   (reconciliation) before the stream is resumed from the *confirmed* cursor: the
 *   cursor only moves forward, and only with what was really received.
 *
 * Pure of React and of `fetch`: every effect is injected, so it is unit-tested.
 */
export interface SyncDeps {
  signal: AbortSignal;
  list(signal: AbortSignal): Promise<ApiEvent[]>;
  openStream(headers: Record<string, string>, signal: AbortSignal): Promise<AsyncIterable<SseMessage>>;
  merge(events: ApiEvent[]): void;
  setStream(state: StreamState): void;
  sleep(ms: number, signal: AbortSignal): Promise<void>;
  /** A stream (re)opened after a failure: let detail views refresh. */
  onReconnected?(): void;
  /** Errors that end the sync (e.g. 401: the session is gone). */
  isFatal?(error: unknown): boolean;
}

export function advanceCursor(cursor: number | null, seqs: Iterable<number>): number | null {
  let next = cursor;
  for (const seq of seqs) {
    if (Number.isFinite(seq) && (next === null || seq > next)) next = seq;
  }
  return next;
}

export function streamHeaders(cursor: number | null): Record<string, string> {
  return cursor !== null ? { "Last-Event-ID": String(cursor) } : {};
}

export function backoffMs(attempt: number): number {
  return Math.min(1000 * 2 ** Math.min(attempt, 10), 15_000);
}

export async function syncEvents(deps: SyncDeps): Promise<void> {
  const { signal } = deps;
  const fatal = (e: unknown) => signal.aborted || (deps.isFatal?.(e) ?? false);
  let cursor: number | null = null;
  let listed = false;     // a baseline list arrived
  let reconcile = false;  // the stream was interrupted: list again before resuming
  for (let attempt = 0; !signal.aborted; ) {
    if (!listed || reconcile) {
      try {
        const items = await deps.list(signal);
        if (signal.aborted) return;
        deps.merge(items);
        // An empty area still has a cursor. A reconciliation never moves a cursor
        // that the stream already confirmed: the stream replays from it.
        if (cursor === null) cursor = advanceCursor(0, items.map(e => e.seq));
        listed = true;
        reconcile = false;
      } catch (e) {
        if (fatal(e)) return;
        if (!listed) {
          // No baseline: never fall back to a stream without a cursor.
          deps.setStream("reconnecting");
          await deps.sleep(backoffMs(attempt++), signal);
          continue;
        }
        // The confirmed cursor still covers the gap; the list is retried next time.
      }
    }
    try {
      const stream = await deps.openStream(streamHeaders(cursor), signal);
      if (signal.aborted) return;
      if (attempt) deps.onReconnected?.();
      deps.setStream("live");
      attempt = 0;
      for await (const msg of stream) {
        if (signal.aborted) return;
        if (msg.event === "event") deps.merge([JSON.parse(msg.data) as ApiEvent]);
        if (msg.id) cursor = advanceCursor(cursor, [Number(msg.id)]);
      }
    } catch (e) {
      if (fatal(e)) return;
    }
    if (signal.aborted) return;
    reconcile = true;
    deps.setStream("reconnecting");
    await deps.sleep(backoffMs(attempt++), signal);
  }
}
