import { useState } from "react";
import { mediaUrl } from "../../api/client";

export function Snapshot({ path, alt, fallback, onLoad }: {
  path: string | null | undefined;
  alt: string;
  fallback: string;
  onLoad?: React.ReactEventHandler<HTMLImageElement>;
}) {
  const [failedPath, setFailedPath] = useState<string>();
  return path && path !== failedPath ? (
    <img key={path} src={mediaUrl(path)} alt={alt} loading="lazy" onLoad={onLoad} onError={() => setFailedPath(path)} />
  ) : (
    <span className="snapshot-fallback muted">{fallback}</span>
  );
}
