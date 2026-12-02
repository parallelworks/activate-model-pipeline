// Records which source the committed bundle was built from, and checks it.
//
//   node tools/source-hash.mjs write   after a build: write scripts/dashboard_dist/source.sha256
//   node tools/source-hash.mjs check   exit 1 when the source has changed since the bundle was built
//
// The hash is SHA-256 over the sorted relative paths and the bytes of every file that decides the
// bundle: src/, tools/, index.html, package.json, package-lock.json, vite.config.ts and tsconfig.json.
// tests/test_dashboard.py computes the same hash in Python, so the check needs no Node.
import { createHash } from "node:crypto";
import { readdirSync, readFileSync, statSync, writeFileSync } from "node:fs";
import { dirname, join, relative, sep } from "node:path";
import { fileURLToPath } from "node:url";

const root = join(dirname(fileURLToPath(import.meta.url)), "..");
const record = join(root, "..", "scripts", "dashboard_dist", "source.sha256");
const inputs = ["src", "tools", "index.html", "package.json", "package-lock.json", "vite.config.ts", "tsconfig.json"];

function files(path) {
  if (!statSync(path).isDirectory()) return [path];
  return readdirSync(path).flatMap((name) => files(join(path, name)));
}

export function sourceHash() {
  const hash = createHash("sha256");
  const paths = inputs.flatMap((name) => files(join(root, name))).map((p) => relative(root, p).split(sep).join("/"));
  for (const path of paths.sort()) {
    hash.update(path);
    hash.update("\0");
    hash.update(readFileSync(join(root, path)));
    hash.update("\0");
  }
  return hash.digest("hex");
}

const mode = process.argv[2];
if (mode === "write") {
  writeFileSync(record, sourceHash() + "\n");
  console.log(`source hash written to ${relative(join(root, ".."), record)}`);
} else if (mode === "check") {
  let recorded = "";
  try {
    recorded = readFileSync(record, "utf8").trim();
  } catch {
    // no record yet: the check below fails with the rebuild command
  }
  if (recorded !== sourceHash()) {
    console.error("the dashboard source has changed since the bundle was built: run `npm run build` in dashboard/");
    process.exit(1);
  }
  console.log("the bundle matches the dashboard source");
} else {
  console.error("usage: node tools/source-hash.mjs write|check");
  process.exit(2);
}
