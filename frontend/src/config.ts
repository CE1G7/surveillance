/**
 * Where the backend is. Resolved in the browser, in this order:
 *
 *  1. window.__CONFIG__ -- written to /config.js by the container at START,
 *     from its API_URL / WS_URL env vars. One image, any deployment.
 *  2. VITE_API_URL / VITE_WS_URL -- build time, for `npm run dev`.
 *  3. Same origin: /api and /ws on the host that served the page. This is the
 *     behind-a-proxy case: leave everything empty and the proxy routes it.
 */
declare global {
  interface Window {
    __CONFIG__?: { apiUrl?: string; wsUrl?: string };
  }
}

const runtime = window.__CONFIG__ ?? {};
const pick = (...values: (string | undefined)[]) => values.find((v) => v) ?? "";

/** Base URL for REST calls, no trailing slash. "" means same origin. */
export const API_URL = pick(runtime.apiUrl, import.meta.env.VITE_API_URL).replace(/\/+$/, "");

/** WebSocket URL. Defaults to /ws on the API's host (or this page's host). */
export const WS_URL = pick(runtime.wsUrl, import.meta.env.VITE_WS_URL) || defaultWsUrl(API_URL);

function defaultWsUrl(api: string): string {
  const base = new URL(api || window.location.origin, window.location.href);
  base.protocol = base.protocol === "https:" ? "wss:" : "ws:";
  base.pathname = "/ws";
  return base.toString();
}
