import { apiFetch } from "./auth";
import type { EdgeStatus } from "./types";

export async function getEdgeStatus(signal: AbortSignal): Promise<EdgeStatus> {
  return (await apiFetch("/edge-status", { signal, cache: "no-store" })).json();
}
