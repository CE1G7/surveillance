import { apiFetch } from "./auth";
import { jsonBody } from "./client";

const path = "/admin/retention";
type Retention = { retention_days: number };

export async function getRetention(signal: AbortSignal): Promise<Retention> {
  return (await apiFetch(path, { signal, cache: "no-store" })).json();
}

export async function updateRetention(retention_days: number): Promise<Retention> {
  return (await apiFetch(path, jsonBody("PATCH", { retention_days }))).json();
}
