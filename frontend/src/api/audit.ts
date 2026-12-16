import { apiFetch } from "./auth";
import type { Page } from "./types";

export interface AuditEntry {
  id: number;
  timestamp: string;
  action: string;
  user_id: number | null;
  area_id: number | null;
  detail: string | null;
}

export interface AuditFilters {
  action: string;
  user_id: string;
  area_id: string;
  from: string;
  to: string;
}

export async function listAuditActions(signal: AbortSignal): Promise<string[]> {
  return (await apiFetch("/admin/audit-logs/actions", { signal, cache: "no-store" })).json();
}

export async function listAuditLogs(filters: AuditFilters, page: number, signal: AbortSignal): Promise<Page<AuditEntry>> {
  const { from, to, ...fields } = filters;
  const params = new URLSearchParams({ page: String(page), limit: "25" });
  for (const [key, value] of Object.entries(fields)) if (value) params.set(key, value);
  if (from) params.set("from", new Date(`${from}T00:00`).toISOString());
  if (to) {
    // Include the entire last local day, even across daylight saving changes.
    const end = new Date(`${to}T00:00`);
    end.setDate(end.getDate() + 1);
    params.set("to", end.toISOString());
  }
  return (await apiFetch(`/admin/audit-logs?${params}`, { signal, cache: "no-store" })).json();
}
