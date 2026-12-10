import fs from "node:fs";
import path from "node:path";

const SUPPORTED_EXTENSIONS = new Set([
  ".png",
  ".jpg",
  ".jpeg",
  ".webp",
  ".gif",
  ".avif",
  ".svg",
]);

/**
 * Dynamically discover all supported mascot images inside `frontend/public/mascot`.
 * Never hardcodes filenames so newly added mascot images work automatically.
 */
export function discoverMascotImages(): string[] {
  const mascotDir = path.join(process.cwd(), "public", "mascot");
  if (!fs.existsSync(mascotDir)) {
    return [];
  }

  return fs
    .readdirSync(mascotDir, { withFileTypes: true })
    .filter(
      (entry) =>
        entry.isFile() &&
        SUPPORTED_EXTENSIONS.has(path.extname(entry.name).toLowerCase())
    )
    .map((entry) => entry.name)
    .sort((a, b) => a.localeCompare(b, undefined, { sensitivity: "base" }))
    .map((filename) => `/mascot/${encodeURIComponent(filename)}`);
}
