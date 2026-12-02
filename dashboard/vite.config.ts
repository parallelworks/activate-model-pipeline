import tailwindcss from "@tailwindcss/vite";
import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

import { thirdPartyNotice } from "./tools/third-party.mjs";

// The page is served by scripts/dashboard.py, possibly behind a path prefix, so every URL in the
// build is relative. `npm run dev` reads state.json from a dashboard server on port 8765.
export default defineConfig({
  base: "./",
  plugins: [react(), tailwindcss(), thirdPartyNotice()],
  build: {
    outDir: "../scripts/dashboard_dist",
    emptyOutDir: true,
    assetsDir: "assets",
    sourcemap: false,
    target: "es2022",
    // Every asset stays a file of its own, so the page needs no data: URL and the server's
    // Content-Security-Policy can stay at 'self'.
    assetsInlineLimit: 0,
  },
  server: { proxy: { "/state.json": "http://127.0.0.1:8765" } },
});
