import { defineConfig, loadEnv, type Plugin } from "vite";
import react from "@vitejs/plugin-react";

/**
 * Dev-only guard. When the dev proxy points at a remote API (anything other than
 * localhost), only reads and the auth calls are let through; every write is
 * refused locally and never reaches the remote server. Set
 * VITE_DEV_API_ALLOW_WRITES=1 to disable the guard deliberately.
 */
function remoteWriteGuard(target: string, allowWrites: boolean): Plugin {
  const isLocal = /^https?:\/\/(localhost|127\.0\.0\.1|\[::1\])(:|\/|$)/.test(target);
  const enabled = !isLocal && !allowWrites;
  return {
    name: "remote-write-guard",
    configureServer(server) {
      if (!enabled) return;
      server.config.logger.warn(
        `[remote-write-guard] dev proxy -> ${target}: write requests are blocked (read-only).`,
      );
      // Registered here, so it runs before Vite's own proxy middleware.
      server.middlewares.use((req, res, next) => {
        const url = req.url || "";
        if (!url.startsWith("/api")) return next();
        const method = (req.method || "GET").toUpperCase();
        const isRead = method === "GET" || method === "HEAD" || method === "OPTIONS";
        const isAuth = method === "POST" && /\/auth\/(login|refresh|logout)(\?|$)/.test(url);
        if (isRead || isAuth) return next();
        server.config.logger.warn(`[remote-write-guard] blocked ${method} ${url}`);
        res.statusCode = 403;
        res.setHeader("Content-Type", "application/json");
        res.end(
          JSON.stringify({
            detail:
              "Blocked by remote-write-guard: the dev server is pointed at a remote API, " +
              "so write requests are disabled. See frontend/vite.config.ts.",
          }),
        );
      });
    },
  };
}

export default defineConfig(({ mode }) => {
  const env = loadEnv(mode, process.cwd(), "VITE_");
  const target = env.VITE_DEV_API || "http://localhost:8000";
  return {
    plugins: [react(), remoteWriteGuard(target, env.VITE_DEV_API_ALLOW_WRITES === "1")],
    server: {
      port: 5173,
      host: "0.0.0.0",
      watch: { usePolling: true },
      // Same-origin in dev too: /api goes to the API, as the reverse proxy does in production.
      proxy: { "/api": { target, changeOrigin: true } },
    },
  };
});
