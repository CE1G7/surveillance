import { useEffect, useState } from "react";
import { getAreaStatus } from "../api/catalog";
import type { AreaStatus } from "../api/types";

const POLL_MS = 5_000;

/** Edge heartbeat state per area, polled. There is no push for it. */
export function useAreaStatus(areaIds: number[]) {
  const [result, setResult] = useState<{ key: string; areas: AreaStatus[]; failed: number }>({
    key: "", areas: [], failed: 0,
  });
  const key = [...areaIds].sort((a, b) => a - b).join(",");

  useEffect(() => {
    if (!key) return;
    const ids = key.split(",").map(Number);
    const request = new AbortController();
    let timer: ReturnType<typeof setTimeout>;
    const poll = async () => {
      const responses = await Promise.allSettled(ids.map((id) => getAreaStatus(id, request.signal)));
      if (request.signal.aborted) return;
      const areas = responses.flatMap((response) => response.status === "fulfilled" ? [response.value] : []);
      setResult({ key, areas, failed: ids.length - areas.length });
      timer = setTimeout(poll, POLL_MS);
    };
    void poll();
    return () => { request.abort(); clearTimeout(timer); };
  }, [key]);

  return result.key === key ? result : { areas: [], failed: 0 };
}
