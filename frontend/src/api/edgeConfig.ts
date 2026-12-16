import { apiFetch } from "./auth";
import { jsonBody } from "./client";

export interface DetectionSettings {
  confidence_threshold: number;
  cooldown_seconds: number;
  min_frames: number;
}

export interface AdminEdgeConfig {
  version: number;
  detection: DetectionSettings;
  updated_at: string;
}

const path = "/admin/edge-config";

export async function getEdgeConfig(signal: AbortSignal): Promise<AdminEdgeConfig> {
  return (await apiFetch(path, { signal, cache: "no-store" })).json();
}

export async function updateEdgeConfig(detection: Partial<DetectionSettings>): Promise<AdminEdgeConfig> {
  return (await apiFetch(path, jsonBody("PATCH", { detection }))).json();
}
