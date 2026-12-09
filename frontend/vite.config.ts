import { defineConfig, loadEnv } from "vite";
import react from "@vitejs/plugin-react";

export default defineConfig(({ mode }) => {
  const env = loadEnv(mode, process.cwd(), "VITE_");
  return {
    plugins: [react()],
    server: {
      port: 5173,
      host: "0.0.0.0",
      watch: { usePolling: true },
      // Same-origin in dev too: /api goes to the API, as the reverse proxy does in production.
      proxy: { "/api": { target: env.VITE_DEV_API || "http://localhost:8000", changeOrigin: true } },
    },
  };
});
