import { ApiError, assertOk, jsonBody, request } from "./client";
import type { User } from "./types";

type AuthState =
  | { status: "loading"; user: null }
  | { status: "signed-out"; user: null }
  | { status: "signed-in"; user: User };

interface TokenPair { access_token: string; refresh_token: string }

const REFRESH_KEY = "surveillance.refresh_token";
const listeners = new Set<() => void>();
let state: AuthState = { status: "loading", user: null };
let sessionVersion = 0;
let accessToken: string | null = null;
let refreshing: Promise<boolean> | null = null;
let restoring: Promise<void> | null = null;

export function subscribeAuth(listener: () => void) {
  listeners.add(listener);
  return () => { listeners.delete(listener); };
}

export function getAuth() {
  return state;
}

function setState(next: AuthState) {
  state = next;
  listeners.forEach((listener) => listener());
}

export function updateSessionUser(user: User) {
  if (state.status === "signed-in" && state.user.id === user.id) setState({ status: "signed-in", user });
}

function storeTokens(pair: TokenPair) {
  accessToken = pair.access_token;
  sessionStorage.setItem(REFRESH_KEY, pair.refresh_token);
}

function endSession() {
  sessionVersion++;
  accessToken = null;
  sessionStorage.removeItem(REFRESH_KEY);
  if (state.status !== "signed-out") setState({ status: "signed-out", user: null });
}

function revoke(refreshToken: string) {
  return request("/auth/logout", jsonBody("POST", { refresh_token: refreshToken })).catch(() => {});
}

/** Refresh tokens are single-use; concurrent requests share the same rotation. */
function refreshTokens(): Promise<boolean> {
  if (refreshing) return refreshing;
  const token = sessionStorage.getItem(REFRESH_KEY);
  if (!token) return Promise.resolve(false);
  const version = sessionVersion;
  const refresh = (async () => {
    try {
      const response = await request("/auth/refresh", jsonBody("POST", { refresh_token: token }));
      if (response.status === 401 && version === sessionVersion) endSession();
      if (!response.ok) return false;
      const pair: TokenPair = await response.json();
      if (version !== sessionVersion) {
        void revoke(pair.refresh_token);
        return false;
      }
      storeTokens(pair);
      return true;
    } catch {
      return false;
    }
  })().finally(() => { if (refreshing === refresh) refreshing = null; });
  refreshing = refresh;
  return refresh;
}

export async function apiFetch(path: string, init: RequestInit = {}) {
  const version = sessionVersion;
  const sentWith = accessToken;
  const send = () => {
    const headers = new Headers(init.headers);
    if (accessToken) headers.set("Authorization", `Bearer ${accessToken}`);
    return request(path, { ...init, headers });
  };
  let response = await send();
  if (response.status === 401 && sessionVersion === version) {
    init.signal?.throwIfAborted();
    if ((accessToken && accessToken !== sentWith) || await refreshTokens()) {
      if (version !== sessionVersion) throw new DOMException("Session changed", "AbortError");
      response = await send();
      if (response.status === 401 && version === sessionVersion) endSession();
    }
    if (response.status === 401 && version === sessionVersion) {
      if (sessionStorage.getItem(REFRESH_KEY)) throw new ApiError(503, "Could not refresh the session. Try again.");
      endSession();
    }
  }
  return assertOk(response);
}

async function loadUser(version: number) {
  const response = await apiFetch("/users/me", { cache: "no-store" });
  const user: User = await response.json();
  if (version === sessionVersion) setState({ status: "signed-in", user });
}

export async function login(email: string, password: string) {
  const version = ++sessionVersion;
  refreshing = null;
  const response = await request("/auth/login", jsonBody("POST", { email, password }));
  if (response.status === 429) throw new ApiError(429, "Too many attempts. Wait a minute and try again.");
  await assertOk(response);
  const pair: TokenPair = await response.json();
  if (version !== sessionVersion) {
    void revoke(pair.refresh_token);
    return;
  }
  storeTokens(pair);
  try {
    await loadUser(version);
  } catch (error) {
    if (version === sessionVersion) endSession();
    void revoke(pair.refresh_token);
    throw error;
  }
}

export function restoreSession() {
  restoring ??= (async () => {
    const version = sessionVersion;
    try {
      if (await refreshTokens()) await loadUser(version);
    } finally {
      if (version === sessionVersion && state.status === "loading") {
        setState({ status: "signed-out", user: null });
      }
    }
  })().catch(() => {});
  return restoring;
}

export function logout() {
  const token = sessionStorage.getItem(REFRESH_KEY);
  const pending = refreshing;
  endSession();
  refreshing = null;
  // Let any in-flight rotation settle before revoking its old token.
  if (token && pending) void pending.then(() => revoke(token));
  else if (token) void revoke(token);
}
