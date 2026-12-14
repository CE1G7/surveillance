import type { ApiEvent } from "../api/types";

export const DELIVERY_BUDGET_SECONDS = 5;

export function deliverySeconds(event: ApiEvent) {
  return (Date.parse(event.received_at) - Date.parse(event.detected_at)) / 1000;
}

export function ago(date: string) {
  const seconds = Math.max(0, Math.floor((Date.now() - Date.parse(date)) / 1000));
  if (seconds < 60) return `${seconds}s ago`;
  if (seconds < 3600) return `${Math.floor(seconds / 60)}m ago`;
  if (seconds < 86400) return `${Math.floor(seconds / 3600)}h ago`;
  return new Date(date).toLocaleDateString();
}

export function messageOf(error: unknown) {
  return error instanceof Error ? error.message : "Request failed.";
}
