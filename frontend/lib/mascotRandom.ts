/**
 * Pick a random mascot URL from `images`, avoiding consecutive repeats whenever
 * more than one valid image exists.
 */
export function pickNextRandomMascot(
  images: string[],
  excludeSrc?: string | null,
  randomFn: () => number = Math.random
): string | null {
  if (!images || images.length === 0) {
    return null;
  }
  if (images.length === 1) {
    return images[0];
  }

  const candidates = excludeSrc
    ? images.filter((src) => src !== excludeSrc)
    : images;
  const pool = candidates.length > 0 ? candidates : images;
  const idx = Math.floor(randomFn() * pool.length) % pool.length;
  return pool[idx];
}

/**
 * Derive a readable alt text description from a static `/mascot/...` URL.
 */
export function formatMascotAlt(src: string): string {
  try {
    const filename = decodeURIComponent(src.split("/").pop() || "Mascot");
    const stem = filename.replace(/\.[^.]+$/, "").trim();
    return stem ? `Akshat portfolio mascot — ${stem}` : "Akshat portfolio mascot";
  } catch {
    return "Akshat portfolio mascot";
  }
}
