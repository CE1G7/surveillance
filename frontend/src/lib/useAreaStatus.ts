import { useEffect, useState } from "react";
import { getJson, type AreaStatus } from "../api";

const POLL_MS = 5_000;

/** Edge heartbeat state per area, polled. There is no push for it. */
export function useAreaStatus(areaIds: number[]) {
  const [status, setStatus] = useState<Record<number, AreaStatus>>({});
  const [error, setError] = useState(false);
  const key = [...areaIds].sort((a, b) => a - b).join(",");

  useEffect(() => {
    if (!key) return;
    const ids = key.split(",").map(Number);
    let cancelled = false;
    const poll = async () => {
      try {
        const all = await Promise.all(ids.map((id) => getJson<AreaStatus>(`/areas/${id}/status`)));
        if (cancelled) return;
        setStatus(Object.fromEntries(all.map((s) => [s.area_id, s])));
        setError(false);
      } catch {
        if (!cancelled) setError(true);
      }
    };
    poll();
    const t = setInterval(poll, POLL_MS);
    return () => { cancelled = true; clearInterval(t); };
  }, [key]);

  return { status, error };
}
