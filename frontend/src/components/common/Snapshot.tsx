import { useEffect, useState } from "react";
import { mediaUrl } from "../../api/client";
import { getEvent } from "../../api/events";
import type { ApiEvent } from "../../api/types";

export function Snapshot({ event, path: propPath, alt, fallback, onLoad }: {
  event?: ApiEvent;
  path?: string | null;
  alt: string;
  fallback: string;
  onLoad?: React.ReactEventHandler<HTMLImageElement>;
}) {
  const path = event?.snapshot_url ?? propPath;
  const [failed, setFailed] = useState<string>();
  const [retry, setRetry] = useState<{ original: string; url: string }>();
  const id = event?.id;
  const seq = event?.seq;

  // A lazy image may load after its signature expires. Retry once per URL.
  useEffect(() => {
    if (!path || failed !== path || !id || seq === undefined) return;
    const request = new AbortController();
    getEvent(id, request.signal).then(fresh => {
      if (!request.signal.aborted && fresh.id === id && fresh.seq >= seq && fresh.snapshot_url) {
        setRetry({ original: path, url: fresh.snapshot_url });
      }
    }).catch(() => { /* Keep the fallback until the next list refresh. */ });
    return () => request.abort();
  }, [failed, path, id, seq]);

  const src = retry?.original === path ? retry?.url : path;
  return src && src !== failed ? (
    <img key={src} src={mediaUrl(src)} alt={alt} loading="lazy" onLoad={onLoad} onError={() => setFailed(src)} />
  ) : (
    <span className="snapshot-fallback muted">{fallback}</span>
  );
}
