import { useState, type ComponentPropsWithoutRef } from "react";
import { getJson, mediaUrl, type ApiEvent } from "../api";

type Props = Omit<ComponentPropsWithoutRef<"img">, "src" | "onError"> & { event: ApiEvent };

// A lazy thumbnail can first load after its signature expires. Retry once
// per supplied URL, even if the image is missing or the API is offline.
export function Snapshot({ event, ...props }: Props) {
  const [retry, setRetry] = useState<{ original: string; url: string }>();
  const original = event.snapshot_url;
  if (!original) return null;
  const retried = retry?.original === original;
  const renew = async () => {
    setRetry({ original, url: original });
    try {
      const fresh = await getJson<ApiEvent>(`/events/${event.id}`);
      const url = fresh.snapshot_url;
      if (fresh.id === event.id && fresh.seq >= event.seq && url) {
        // A camera pane can switch events while the request is in flight.
        setRetry(current => current?.original === original ? { original, url } : current);
      }
    } catch {
      // The next successful list refresh supplies another signed URL.
    }
  };
  return <img {...props} src={mediaUrl(retried ? retry.url : original)} onError={retried ? undefined : renew} />;
}
