"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { formatMascotAlt, pickNextRandomMascot } from "@/lib/mascotRandom";

interface MascotDisplayProps {
  images: string[];
  triggerCount: number;
}

const FADE_DURATION_MS = 280;

export function MascotDisplay({ images, triggerCount }: MascotDisplayProps) {
  const [validImages, setValidImages] = useState<string[]>(images);
  const [displayedSrc, setDisplayedSrc] = useState<string | null>(null);
  const [incomingSrc, setIncomingSrc] = useState<string | null>(null);
  const [incomingVisible, setIncomingVisible] = useState(false);

  const preloadedUpcomingRef = useRef<string | null>(null);
  const lastTriggerRef = useRef<number>(triggerCount);
  const fadeTimerRef = useRef<number | null>(null);
  const validImagesRef = useRef<string[]>(images);
  const incomingImgRef = useRef<HTMLImageElement | null>(null);
  const loadedIncomingRef = useRef<string | null>(null);

  useEffect(() => {
    validImagesRef.current = validImages;
  }, [validImages]);

  useEffect(() => {
    setValidImages(images);
    validImagesRef.current = images;
  }, [images]);

  const preloadImage = useCallback((src: string | null) => {
    if (!src || typeof window === "undefined") return;
    const loader = new window.Image();
    loader.onerror = () => {
      // Remove broken upcoming assets before they ever get shown.
      setValidImages((prev) => prev.filter((item) => item !== src));
      if (preloadedUpcomingRef.current === src) {
        preloadedUpcomingRef.current = null;
      }
    };
    loader.src = src;
  }, []);

  const scheduleUpcomingPreload = useCallback(
    (pool: string[], active: string | null) => {
      const nextCandidate = pickNextRandomMascot(pool, active);
      preloadedUpcomingRef.current = nextCandidate;
      preloadImage(nextCandidate);
    },
    [preloadImage]
  );

  // Pick initial random pose on client mount only (prevents SSR hydration mismatch).
  useEffect(() => {
    if (displayedSrc || validImages.length === 0) return;
    const initial = pickNextRandomMascot(validImages, null);
    if (!initial) return;
    setDisplayedSrc(initial);
    scheduleUpcomingPreload(validImages, initial);
  }, [displayedSrc, validImages, scheduleUpcomingPreload]);

  const transitionToMascot = useCallback(
    (nextSrc: string) => {
      if (fadeTimerRef.current !== null) {
        window.clearTimeout(fadeTimerRef.current);
        fadeTimerRef.current = null;
      }
      setIncomingVisible(false);
      setIncomingSrc(nextSrc);
    },
    []
  );

  // Trigger a new random pose strictly on each new user prompt submission.
  useEffect(() => {
    if (triggerCount === lastTriggerRef.current) return;
    lastTriggerRef.current = triggerCount;

    const pool = validImagesRef.current;
    if (pool.length === 0) return;

    const active = incomingSrc ?? displayedSrc;
    let chosen = preloadedUpcomingRef.current;
    if (!chosen || !pool.includes(chosen) || (pool.length > 1 && chosen === active)) {
      chosen = pickNextRandomMascot(pool, active);
    }
    if (!chosen) return;

    if (!displayedSrc) {
      setDisplayedSrc(chosen);
    } else if (chosen !== displayedSrc) {
      transitionToMascot(chosen);
    }

    scheduleUpcomingPreload(pool, chosen);
  }, [
    triggerCount,
    displayedSrc,
    incomingSrc,
    transitionToMascot,
    scheduleUpcomingPreload,
  ]);

  useEffect(() => {
    return () => {
      if (fadeTimerRef.current !== null) {
        window.clearTimeout(fadeTimerRef.current);
      }
    };
  }, []);

  const handleIncomingLoad = useCallback(() => {
    if (!incomingSrc || loadedIncomingRef.current === incomingSrc) return;
    loadedIncomingRef.current = incomingSrc;
    const targetSrc = incomingSrc;
    window.requestAnimationFrame(() => {
      setIncomingVisible(true);
    });
    if (fadeTimerRef.current !== null) {
      window.clearTimeout(fadeTimerRef.current);
    }
    fadeTimerRef.current = window.setTimeout(() => {
      setDisplayedSrc(targetSrc);
      setIncomingSrc(null);
      setIncomingVisible(false);
      loadedIncomingRef.current = null;
      fadeTimerRef.current = null;
    }, FADE_DURATION_MS);
  }, [incomingSrc]);

  // Fallback for cached images whose load completed before React attached onLoad.
  useEffect(() => {
    if (!incomingSrc) return;
    const img = incomingImgRef.current;
    if (img && img.complete && img.naturalWidth > 0) {
      handleIncomingLoad();
    }
  }, [incomingSrc, handleIncomingLoad]);

  const handleImageError = (failedSrc: string) => {
    const remaining = validImagesRef.current.filter((item) => item !== failedSrc);
    setValidImages(remaining);
    validImagesRef.current = remaining;

    if (preloadedUpcomingRef.current === failedSrc) {
      preloadedUpcomingRef.current = null;
    }

    const fallback = pickNextRandomMascot(remaining, null);
    if (failedSrc === incomingSrc) {
      setIncomingSrc(null);
      setIncomingVisible(false);
    }
    if (failedSrc === displayedSrc) {
      setDisplayedSrc(fallback);
    }
    if (fallback) {
      scheduleUpcomingPreload(remaining, fallback);
    }
  };

  if (!displayedSrc && !incomingSrc) {
    return null;
  }

  return (
    <div className="relative w-full max-w-[528px] h-[76.8vh] max-h-[792px] flex items-center justify-center">
      {displayedSrc && (
        <img
          src={displayedSrc}
          alt={formatMascotAlt(displayedSrc)}
          draggable={false}
          onError={() => handleImageError(displayedSrc)}
          className="absolute inset-0 h-full w-full object-contain select-none"
        />
      )}

      {incomingSrc && (
        <img
          ref={incomingImgRef}
          key={incomingSrc}
          src={incomingSrc}
          alt={formatMascotAlt(incomingSrc)}
          draggable={false}
          onLoad={handleIncomingLoad}
          onError={() => handleImageError(incomingSrc)}
          className={`absolute inset-0 h-full w-full object-contain select-none transition-opacity duration-300 ease-out ${
            incomingVisible ? "opacity-100" : "opacity-0"
          }`}
        />
      )}
    </div>
  );
}
