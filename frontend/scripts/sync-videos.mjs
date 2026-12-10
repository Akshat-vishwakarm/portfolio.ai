import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const SUPPORTED_VIDEO_EXTENSIONS = new Set([".mp4", ".webm", ".mov"]);

const scriptDir = path.dirname(fileURLToPath(import.meta.url));
const frontendDir = path.resolve(scriptDir, "..");
const sourceVideoDir = path.resolve(frontendDir, "..", "video");
const publicVideoDir = path.join(frontendDir, "public", "video");

function syncVideos() {
  if (!fs.existsSync(sourceVideoDir)) {
    console.log(
      "[sync-videos] Root video directory not found; using existing public/video assets."
    );
    return;
  }

  fs.mkdirSync(publicVideoDir, { recursive: true });

  const sourceFiles = fs
    .readdirSync(sourceVideoDir, { withFileTypes: true })
    .filter(
      (entry) =>
        entry.isFile() &&
        SUPPORTED_VIDEO_EXTENSIONS.has(path.extname(entry.name).toLowerCase())
    )
    .map((entry) => entry.name);

  let copied = 0;
  for (const filename of sourceFiles) {
    const srcPath = path.join(sourceVideoDir, filename);
    const destPath = path.join(publicVideoDir, filename);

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
    `[sync-videos] Discovered ${sourceFiles.length} video files (${copied} copied/updated).`
  );
}

syncVideos();
