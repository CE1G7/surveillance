import { useEffect, useState } from "react";
import { listAreas } from "../api/catalog";
import type { Area } from "../api/types";

export function useAreas() {
  const [areas, setAreas] = useState<Area[]>();

  useEffect(() => {
    const request = new AbortController();
    listAreas(request.signal).then((list) => {
      if (!request.signal.aborted) setAreas(list);
    }).catch(() => {
      // The area selector is one filter among several; without it the rest still work.
    });
    return () => request.abort();
  }, []);

  return areas;
}
