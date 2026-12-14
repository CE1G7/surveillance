import { useEffect, useState } from "react";
import { listCameras } from "../api/catalog";
import type { Camera } from "../api/types";
import { messageOf } from "../utils/formatting";

export function useCameras() {
  const [cameras, setCameras] = useState<Camera[]>();
  const [error, setError] = useState("");
  const [attempt, setAttempt] = useState(0);

  useEffect(() => {
    const request = new AbortController();
    listCameras(request.signal).then((list) => {
      if (!request.signal.aborted) setCameras(list);
    }).catch((failure) => {
      if (!request.signal.aborted) setError(messageOf(failure));
    });
    return () => request.abort();
  }, [attempt]);

  function retry() {
    setError("");
    setAttempt((value) => value + 1);
  }

  return { cameras, error, retry };
}
