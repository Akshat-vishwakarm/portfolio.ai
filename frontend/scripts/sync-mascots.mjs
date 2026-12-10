import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const SUPPORTED_EXTENSIONS = new Set([
  ".png",
  ".jpg",
  ".jpeg",
  ".webp",
  ".gif",
  ".avif",
  ".svg",
]);

const scriptDir = path.dirname(fileURLToPath(import.meta.url));
const frontendDir = path.resolve(scriptDir, "..");
const sourceMascotDir = path.resolve(frontendDir, "..", "mascot");
const publicMascotDir = path.join(frontendDir, "public", "mascot");

function syncMascots() {
  if (!fs.existsSync(sourceMascotDir)) {
    console.log(
      "[sync-mascots] Root mascot directory not found; using existing public/mascot assets."
    );
    return;
  }

  fs.mkdirSync(publicMascotDir, { recursive: true });

  const sourceFiles = fs
    .readdirSync(sourceMascotDir, { withFileTypes: true })
    .filter(
      (entry) =>
        entry.isFile() &&
        SUPPORTED_EXTENSIONS.has(path.extname(entry.name).toLowerCase())
    )
    .map((entry) => entry.name);

  const sourceSet = new Set(sourceFiles);

  // Remove stale images in public/mascot that no longer exist in source mascot/.
  for (const existing of fs.readdirSync(publicMascotDir, { withFileTypes: true })) {
    if (existing.isFile() && !sourceSet.has(existing.name)) {
      fs.unlinkSync(path.join(publicMascotDir, existing.name));
    }
  }

  let copied = 0;
  for (const filename of sourceFiles) {
    const srcPath = path.join(sourceMascotDir, filename);
    const destPath = path.join(publicMascotDir, filename);

    let needsCopy = true;
    if (fs.existsSync(destPath)) {
      const srcStat = fs.statSync(srcPath);
      const destStat = fs.statSync(destPath);
      if (srcStat.size === destStat.size && srcStat.mtimeMs <= destStat.mtimeMs) {
        needsCopy = false;
      }
    }

    if (needsCopy) {
      fs.copyFileSync(srcPath, destPath);
      copied += 1;
    }
  }

  console.log(
    `[sync-mascots] Discovered ${sourceFiles.length} mascot images (${copied} copied/updated).`
  );
}

syncMascots();
