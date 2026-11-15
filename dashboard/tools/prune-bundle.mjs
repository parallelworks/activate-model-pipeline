// Removes from the built bundle every file the page cannot reach.
//
// The component package loads some of its parts on demand (a markdown renderer and its math fonts,
// for one). This page uses none of them, but the bundler still writes their files. A file is kept
// when index.html names it, or when a kept script or stylesheet names it.
import { readdirSync, readFileSync, rmSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const dist = join(dirname(fileURLToPath(import.meta.url)), "..", "..", "scripts", "dashboard_dist");
const assets = join(dist, "assets");
const names = readdirSync(assets);
const kept = new Set();
const queue = [readFileSync(join(dist, "index.html"), "utf8")];
while (queue.length) {
  const text = queue.pop();
  for (const name of names) {
    if (kept.has(name) || !text.includes(name)) continue;
    kept.add(name);
    if (/\.(js|css)$/.test(name)) queue.push(readFileSync(join(assets, name), "utf8"));
  }
}
const removed = names.filter((name) => !kept.has(name));
for (const name of removed) rmSync(join(assets, name));
console.log(`bundle: kept ${kept.size} files, removed ${removed.length} the page cannot reach`);
