/**
 * Where the API is. Resolved in the browser, in this order:
 *
 *  1. window.__CONFIG__.apiUrl -- written to /config.js by the container at
 *     start, from its API_URL env var.
 *  2. VITE_API_URL -- build time.
 *  3. Same origin (""): /api on the host that served the page. The normal case:
 *     behind the reverse proxy, and with the Vite dev proxy in `npm run dev`.
 */
declare global {
  interface Window {
    __CONFIG__?: { apiUrl?: string };
  }
}

/** Base URL, no trailing slash. "" means same origin. */
export const API_URL = (window.__CONFIG__?.apiUrl || import.meta.env.VITE_API_URL || "").replace(/\/+$/, "");
