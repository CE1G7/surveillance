import { useState } from "react";
import { mediaUrl } from "../../api/client";

export function Snapshot({ path, alt, fallback }: {
  path: string | null | undefined;
  alt: string;
  fallback: string;
}) {
  const [failedPath, setFailedPath] = useState<string>();
  return path && path !== failedPath ? (
    <img key={path} src={mediaUrl(path)} alt={alt} loading="lazy" onError={() => setFailedPath(path)} />
  ) : (
    <span className="snapshot-fallback muted">{fallback}</span>
  );
}
