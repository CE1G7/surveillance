import { useEffect, useState } from "react";
import { getEdgeStatus } from "../api/edgeStatus";
import type { EdgeStatus } from "../api/types";

const POLL_MS = 5_000;

export function useEdgeStatus() {
  const [result, setResult] = useState<{ status?: EdgeStatus; failed: boolean }>({ failed: false });
  const [revision, setRevision] = useState(0);

  useEffect(() => {
    const request = new AbortController();
    let timer: ReturnType<typeof setTimeout>;

    async function poll() {
      try {
        const status = await getEdgeStatus(request.signal);
        if (!request.signal.aborted) setResult({ status, failed: false });
      } catch {
        if (!request.signal.aborted) setResult({ failed: true });
      } finally {
        if (!request.signal.aborted) timer = setTimeout(poll, POLL_MS);
      }
    }

    void poll();
    return () => { request.abort(); clearTimeout(timer); };
  }, [revision]);

  return { ...result, refresh: () => setRevision((value) => value + 1) };
}
