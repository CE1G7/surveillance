type Role = "operator" | "admin";

export interface User {
  id: number;
  email: string;
  name: string;
  role: Role;
  area_ids: number[];
  created_at: string;
}

export interface Area {
  id: number;
  name: string;
  description: string | null;
  camera_ids: number[];
}

/** Polygon coordinates are normalized to the frame, with a top-left origin. */
export interface Zone {
  id: string | null;
  name: string;
  polygon: [number, number][];
}

export interface Camera {
  id: number;
  name: string;
  kind: "fixed" | "drone";
  area_id: number;
  enabled: boolean;
  stream_path: string;
  rtsp_url: string | null;
  zones: Zone[];
  created_at: string;
}

export interface ApiEvent {
  id: string;
  /** Change counter: bumped on create, star and clip upload. */
  seq: number;
  camera_id: number;
  area_id: number;
  detected_at: string;
  received_at: string;
  confidence: number;
  bbox: { x: number; y: number; w: number; h: number } | null;
  zone_id: string | null;
  config_version: number;
  /** Used as "acknowledged" until the API has an event status. */
  starred: boolean;
  has_clip: boolean;
  /** Signed, short-lived paths on the API's host. */
  snapshot_url: string | null;
  clip_url: string | null;
}

export interface Page<T> { items: T[]; total: number; page: number; limit: number }

export interface AreaStatus {
  area_id: number;
  edge_online: boolean;
  last_heartbeat: string | null;
  cameras: { camera_id: number; name: string; streaming: boolean | null }[];
}
