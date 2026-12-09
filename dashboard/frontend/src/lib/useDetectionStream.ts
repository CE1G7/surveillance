import { useCallback, useEffect, useRef, useState } from "react";
import type { CameraId, DetectionEvent, DetectionFrame, NodeStatus, UplinkState } from "../types";

const BUFFER_MS = 3000;
const SILENCE_OFFLINE_MS = 2500;
const SILENCE_DEGRADED_MS = 1200;

export interface StreamState {
  node: NodeStatus | null;
  /** Observed uplink state: what the node reported, floored by observed silence. */
  uplink: UplinkState;
  connected: boolean;
  staleMs: number;
  events: DetectionEvent[];
}

/**
 * WebSocket client for detections, node status and events.
 *
 * Three behaviours the requirements actually need:
 *
 *  1. FR-10 -- deduplication by idempotency_key. After an outage the edge
 *     delivers its backlog, and an at-least-once uplink will redeliver at
 *     least one of them. Without this the operator sees the same intruder
 *     twice and stops trusting the alert count.
 *
 *  2. Silence is a state. The real edge does not send "uplink: offline" when
 *     the uplink is offline -- it sends nothing. A console that trusts only
 *     the last message displays a frozen perimeter and calls it healthy.
 *
 *  3. A jitter buffer, so overlay boxes match the frame actually on screen
 *     rather than racing ahead of a stream that is seconds behind.
 */
export function useDetectionStream(url: string) {
  const [state, setState] = useState<StreamState>({
    node: null, uplink: "offline", connected: false, staleMs: -1, events: [],
  });

  const buffers = useRef<Record<string, DetectionFrame[]>>({});
  const lastMsgAt = useRef(0);
  const seenKeys = useRef<Set<string>>(new Set());

  useEffect(() => {
    let ws: WebSocket | null = null;
    let closed = false;
    let attempt = 0;
    let timer: number | undefined;

    const connect = () => {
      if (closed) return;
      ws = new WebSocket(url);

      ws.onopen = () => { attempt = 0; setState((s) => ({ ...s, connected: true })); };

      ws.onmessage = (ev) => {
        lastMsgAt.current = performance.now();
        let msg: any;
        try { msg = JSON.parse(ev.data as string); } catch { return; }

        if (msg.type === "detections") {
          const cam = msg.camera_id as CameraId;
          const buf = (buffers.current[cam] ??= []);
          buf.push(msg);
          const cutoff = Date.now() / 1000 - BUFFER_MS / 1000;
          while (buf.length && buf[0].ts < cutoff) buf.shift();

        } else if (msg.type === "node_status") {
          setState((s) => ({ ...s, node: msg as NodeStatus }));

        } else if (msg.type === "event") {
          const e = msg.event as DetectionEvent;
          setState((s) => {
            const i = s.events.findIndex((x) => x.event_id === e.event_id);
            if (i >= 0) {
              // Known event: a status change is an update, a redelivery is noise.
              if (s.events[i].status === e.status) return s;
              const next = s.events.slice();
              next[i] = e;
              return { ...s, events: next };
            }
            if (seenKeys.current.has(e.idempotency_key)) return s;   // FR-10
            seenKeys.current.add(e.idempotency_key);
            return { ...s, events: [e, ...s.events].slice(0, 200) };
          });
        }
      };

      ws.onclose = () => {
        setState((s) => ({ ...s, connected: false }));
        if (closed) return;
        timer = window.setTimeout(connect, Math.min(250 * 2 ** attempt++, 5000));
      };

      ws.onerror = () => ws?.close();
    };

    connect();

    const tick = window.setInterval(() => {
      const stale = lastMsgAt.current === 0 ? Infinity : performance.now() - lastMsgAt.current;
      setState((s) => {
        const observed: UplinkState =
          stale > SILENCE_OFFLINE_MS ? "offline" : stale > SILENCE_DEGRADED_MS ? "degraded" : "online";
        const reported = s.node?.uplink ?? "offline";
        const rank = { online: 2, degraded: 1, offline: 0 } as const;
        const uplink = rank[observed] < rank[reported] ? observed : reported;
        const staleMs = stale === Infinity ? -1 : Math.round(stale);
        if (uplink === s.uplink && Math.abs(staleMs - s.staleMs) < 100) return s;
        return { ...s, uplink, staleMs };
      });
    }, 250);

    return () => { closed = true; window.clearInterval(tick); window.clearTimeout(timer); ws?.close(); };
  }, [url]);

  /** Detections to draw now, matched to the frame on screen. `displayLagMs` is
   *  encode + network + decode: measure it on the real pipeline and set it.
   *  The drone path is reported at roughly 4-5 s, which is far too much to
   *  guess at. */
  const framesFor = useCallback((cam: CameraId, displayLagMs = 150): DetectionFrame | null => {
    const buf = buffers.current[cam];
    if (!buf?.length) return null;
    const target = Date.now() / 1000 - displayLagMs / 1000;
    let best = buf[0], bestDiff = Math.abs(best.ts - target);
    for (let i = 1; i < buf.length; i++) {
      const d = Math.abs(buf[i].ts - target);
      if (d < bestDiff) { best = buf[i]; bestDiff = d; }
    }
    return bestDiff > 1.0 ? null : best;
  }, []);

  return { ...state, framesFor };
}
