/**
 * The API client: types matching api/app/schemas.py, the session, and fetch.
 *
 * Tokens: the access token (15 min) lives only in memory. The refresh token is
 * kept in sessionStorage so a reload in the same tab stays signed in; it is
 * single-use, so every refresh replaces it. Refreshes are funnelled through one
 * promise: two concurrent refreshes with the same token would look like token
 * theft to the API, which then ends all of the user's sessions.
 */
import { useSyncExternalStore } from "react";
import { API_URL } from "./config";

// --- Types (api/app/schemas.py) ---------------------------------------------

export type Role = "operator" | "admin";

export interface User {
  id: number;
  email: string;
  name: string;
  role: Role;
  area_ids: number[];
  created_at: string;
}

/** Polygon, coordinates normalised 0..1 of the frame, top-left origin. */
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
  zones: Zone[];
  created_at: string;
}

export interface BBox { x: number; y: number; w: number; h: number }

export interface ApiEvent {
  id: string;
  /** Change counter: bumped on create, star and clip upload. */
  seq: number;
  camera_id: number;
  area_id: number;
  detected_at: string;
  received_at: string;
  confidence: number;
  bbox: BBox | null;
  zone_id: string | null;
  config_version: number;
  /** Used as "acknowledged" until the API has an event status. */
  starred: boolean;
  has_clip: boolean;
  /** Signed, short-lived (15 min) paths: "/api/v1/media/...?token=". */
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

interface TokenPair { access_token: string; refresh_token: string; expires_in: number }

// --- Fetch ---------------------------------------------------------------------

const API = `${API_URL}/api/v1`;

/** Media paths from the API are absolute paths on the API's host. */
export const mediaUrl = (path: string) => `${API_URL}${path}`;

export class ApiError extends Error {
  constructor(public status: number, message: string) {
    super(message);
  }
}

async function errorOf(r: Response): Promise<ApiError> {
  let message = `${r.status} ${r.statusText}`;
  try {
    const body = await r.json();
    if (typeof body?.detail === "string") message = body.detail;
  } catch { /* not JSON */ }
  return new ApiError(r.status, message);
}

/** fetch() against /api/v1 with the access token; one refresh-and-retry on 401. */
export async function apiFetch(path: string, init: RequestInit = {}): Promise<Response> {
  const send = () => fetch(`${API}${path}`, {
    ...init,
    headers: { ...init.headers, ...(accessToken ? { Authorization: `Bearer ${accessToken}` } : {}) },
  });
  let r = await send();
  if (r.status === 401 && (await refreshTokens())) r = await send();
  if (r.status === 401) endSession();
  if (!r.ok) throw await errorOf(r);
  return r;
}

export async function getJson<T>(path: string, init?: RequestInit): Promise<T> {
  return (await apiFetch(path, init)).json();
}

// --- Session -------------------------------------------------------------------

const REFRESH_KEY = "surveillance.refresh_token";

export type AuthState =
  | { status: "loading"; user: null }
  | { status: "signed-out"; user: null }
  | { status: "signed-in"; user: User };

let state: AuthState = { status: "loading", user: null };
let accessToken: string | null = null;
let refreshing: Promise<boolean> | null = null;
let restoring: Promise<void> | null = null;
const listeners = new Set<() => void>();

function setState(next: AuthState) {
  state = next;
  listeners.forEach((l) => l());
}

export function useAuth(): AuthState {
  return useSyncExternalStore((l) => { listeners.add(l); return () => listeners.delete(l); }, () => state);
}

function storeTokens(pair: TokenPair) {
  accessToken = pair.access_token;
  sessionStorage.setItem(REFRESH_KEY, pair.refresh_token);
}

function endSession() {
  accessToken = null;
  sessionStorage.removeItem(REFRESH_KEY);
  if (state.status !== "signed-out") setState({ status: "signed-out", user: null });
}

/** True if new tokens were obtained. Only a 401 ends the session; a network
 *  error or 5xx keeps the refresh token for the next try. */
function refreshTokens(): Promise<boolean> {
  refreshing ??= (async () => {
    const token = sessionStorage.getItem(REFRESH_KEY);
    if (!token) return false;
    try {
      const r = await fetch(`${API}/auth/refresh`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ refresh_token: token }),
      });
      if (r.status === 401) { endSession(); return false; }
      if (!r.ok) return false;
      storeTokens(await r.json());
      return true;
    } catch {
      return false;
    }
  })().finally(() => { refreshing = null; });
  return refreshing;
}

async function loadUser() {
  setState({ status: "signed-in", user: await getJson<User>("/users/me") });
}

export async function login(email: string, password: string): Promise<void> {
  const r = await fetch(`${API}/auth/login`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ email, password }),
  });
  if (r.status === 429) throw new ApiError(429, "Too many attempts. Wait a minute and try again.");
  if (!r.ok) throw await errorOf(r);
  storeTokens(await r.json());
  await loadUser();
}

/** On page load: continue the tab's session if it has a refresh token. */
export function restoreSession(): Promise<void> {
  restoring ??= (async () => {
    try {
      if (await refreshTokens()) await loadUser();
      else endSession();
    } catch {
      endSession();
    }
  })();
  return restoring;
}

export async function logout(): Promise<void> {
  const token = sessionStorage.getItem(REFRESH_KEY);
  endSession();
  restoring = null;
  if (token) {
    await fetch(`${API}/auth/logout`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ refresh_token: token }),
    }).catch(() => {});
  }
}
