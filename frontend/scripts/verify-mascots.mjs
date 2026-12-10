import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const scriptDir = path.dirname(fileURLToPath(import.meta.url));
const frontendDir = path.resolve(scriptDir, "..");
const sourceDir = path.resolve(frontendDir, "..", "mascot");
const publicDir = path.join(frontendDir, "public", "mascot");

// 1. Verify exact byte parity for every discovered image from root mascot/.
const sourceFiles = fs
  .readdirSync(sourceDir, { withFileTypes: true })
  .filter((e) => e.isFile() && /\.(png|jpe?g|webp|gif|avif|svg)$/i.test(e.name))
  .map((e) => e.name)
  .sort();

assert.ok(sourceFiles.length >= 1, "Expected mascot images in root mascot/");

for (const name of sourceFiles) {
  const srcBytes = fs.readFileSync(path.join(sourceDir, name));
  const pubPath = path.join(publicDir, name);
  assert.ok(fs.existsSync(pubPath), `Missing synced mascot file: ${name}`);
  const pubBytes = fs.readFileSync(pubPath);
  assert.ok(srcBytes.equals(pubBytes), `Byte mismatch for ${name}`);
}

// 2. Verify non-repeating random selection logic over 1,000 consecutive prompts.
function pickNextRandomMascot(images, excludeSrc = null) {
  if (!images || images.length === 0) return null;
  if (images.length === 1) return images[0];
  const candidates = excludeSrc ? images.filter((s) => s !== excludeSrc) : images;
  const pool = candidates.length > 0 ? candidates : images;
  return pool[Math.floor(Math.random() * pool.length) % pool.length];
}

assert.equal(pickNextRandomMascot([]), null);
assert.equal(pickNextRandomMascot(["/mascot/only.png"], "/mascot/only.png"), "/mascot/only.png");

const urls = sourceFiles.map((f) => `/mascot/${encodeURIComponent(f)}`);
let prev = pickNextRandomMascot(urls, null);
assert.ok(prev && urls.includes(prev));

const seen = new Set([prev]);
for (let i = 0; i < 1000; i += 1) {
  const next = pickNextRandomMascot(urls, prev);
  assert.notEqual(next, prev, `Consecutive repeat detected on iteration ${i}: ${next}`);
  seen.add(next);
  prev = next;
}
assert.equal(seen.size, urls.length, "Expected all mascot images to be reachable randomly");

// Verify two-item pool strictly alternates without repeating.
let twoPrev = "/mascot/a.png";
for (let i = 0; i < 20; i += 1) {
  const twoNext = pickNextRandomMascot(["/mascot/a.png", "/mascot/b.png"], twoPrev);
  assert.notEqual(twoNext, twoPrev);
  twoPrev = twoNext;
}

console.log(
  `[verify-mascots] PASSED: ${sourceFiles.length} images verified byte-identical; 1000 non-repeating selections passed.`
);
