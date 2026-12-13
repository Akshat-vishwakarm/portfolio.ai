"use client";

import Link from "next/link";
import { useCallback, useEffect, useRef, useState } from "react";
import { clearLegacyChatStorage } from "@/lib/storageCleanup";
import { AboutProjectModal } from "./AboutProjectModal";

type PlaybackPhase = "loading" | "vid1" | "vid2" | "fallback";

const MIN_LOADING_MS = 450;
const MAX_LOADING_WAIT_MS = 2200;
const VID2_PRELOAD_LEAD_SEC = 1.5;
const TRANSITION_CLEANUP_MS = 350;
const GITHUB_REPO_URL = "https://github.com/Akshat-vishwakarm/portfolio.ai";
const RESUME_DOWNLOAD_PATH = "/Akshat_Vishwakarma_Resume.pdf";
const SECONDARY_ACTION_CLASS =
  "inline-flex items-center justify-center gap-2 rounded-full border border-[#D4D4D4] bg-white/85 px-6 py-3 font-label text-sm sm:text-[15px] font-medium text-[#111111] transition-all duration-150 ease-out hover:scale-[1.02] hover:border-[#111111] hover:bg-[#F5F5F5] active:scale-[0.99] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#111111]";

export function LandingPage() {
  const [phase, setPhase] = useState<PlaybackPhase>("loading");
  const [prepareVid2, setPrepareVid2] = useState(false);
  const [keepVid1Mounted, setKeepVid1Mounted] = useState(true);
  const [vid2Visible, setVid2Visible] = useState(false);
  const [aboutOpen, setAboutOpen] = useState(false);

  const vid1Ref = useRef<HTMLVideoElement | null>(null);
  const vid2Ref = useRef<HTMLVideoElement | null>(null);

  const phaseRef = useRef<PlaybackPhase>("loading");
  const vid1ReadyRef = useRef(false);
  const minDelayDoneRef = useRef(false);
  const cleanupTimerRef = useRef<number | null>(null);

  const updatePhase = useCallback((next: PlaybackPhase) => {
    phaseRef.current = next;
    setPhase(next);
  }, []);

  const attemptPlay = useCallback((video: HTMLVideoElement | null) => {
    if (!video) return;
    video.muted = true;
    const playPromise = video.play();
    if (playPromise && typeof playPromise.catch === "function") {
      playPromise.catch(() => {
        // Browsers with strict autoplay locks will resume on first interaction.
      });
    }
  }, []);

  const enterVid1 = useCallback(() => {
    if (phaseRef.current !== "loading") return;
    updatePhase("vid1");
    attemptPlay(vid1Ref.current);
  }, [attemptPlay, updatePhase]);

  const enterVid2 = useCallback(() => {
    if (phaseRef.current === "vid2" || phaseRef.current === "fallback") return;
    if (vid1Ref.current) {
      vid1Ref.current.pause();
    }
    setPrepareVid2(true);
    updatePhase("vid2");
  }, [updatePhase]);

  // Clear any legacy client chat storage and run brief loading transition.
  useEffect(() => {
    clearLegacyChatStorage();
    if (vid1Ref.current && vid1Ref.current.readyState >= 3) {
      vid1ReadyRef.current = true;
    }

    const minTimer = window.setTimeout(() => {
      minDelayDoneRef.current = true;
      if (vid1ReadyRef.current && phaseRef.current === "loading") {
        enterVid1();
      }
    }, MIN_LOADING_MS);

    const maxTimer = window.setTimeout(() => {
      if (phaseRef.current === "loading") {
        enterVid1();
      }
    }, MAX_LOADING_WAIT_MS);

    return () => {
      window.clearTimeout(minTimer);
      window.clearTimeout(maxTimer);
      if (cleanupTimerRef.current !== null) {
        window.clearTimeout(cleanupTimerRef.current);
      }
    };
  }, [enterVid1]);

  // Clean up media decoders on unmount so no audio/video keeps running in background.
  useEffect(() => {
    const v1 = vid1Ref.current;
    const v2 = vid2Ref.current;
    return () => {
      if (v1) {
        v1.pause();
        v1.removeAttribute("src");
        v1.load();
      }
      if (v2) {
        v2.pause();
        v2.removeAttribute("src");
        v2.load();
      }
    };
  }, []);

  // Start Video 2 smoothly as soon as Video 1 finishes, then unmount Video 1.
  useEffect(() => {
    if (phase !== "vid2") return;

    const v2 = vid2Ref.current;
    if (!v2) return;

    const revealAndPlay = () => {
      attemptPlay(v2);
      setVid2Visible(true);
      if (cleanupTimerRef.current !== null) {
        window.clearTimeout(cleanupTimerRef.current);
      }
      cleanupTimerRef.current = window.setTimeout(() => {
        setKeepVid1Mounted(false);
        cleanupTimerRef.current = null;
      }, TRANSITION_CLEANUP_MS);
    };

    if (v2.readyState >= 2) {
      revealAndPlay();
      return;
    }

    const onCanPlay = () => {
      revealAndPlay();
    };
    v2.addEventListener("canplay", onCanPlay, { once: true });
    return () => {
      v2.removeEventListener("canplay", onCanPlay);
    };
  }, [phase, attemptPlay]);

  const handleVid1CanPlay = () => {
    vid1ReadyRef.current = true;
    if (minDelayDoneRef.current && phaseRef.current === "loading") {
      enterVid1();
    }
  };

  const handleVid1TimeUpdate = () => {
    const v1 = vid1Ref.current;
    if (!v1 || prepareVid2 || !Number.isFinite(v1.duration) || v1.duration <= 0) {
      return;
    }
    if (v1.duration - v1.currentTime <= VID2_PRELOAD_LEAD_SEC) {
      setPrepareVid2(true);
    }
  };

  const handleVid1Error = () => {
    setKeepVid1Mounted(false);
    enterVid2();
  };

  const handleVid2Error = () => {
    setKeepVid1Mounted(false);
    updatePhase("fallback");
  };

  // Fallback click/keydown listener if a browser blocked muted autoplay initially.
  useEffect(() => {
    const resumeIfPaused = () => {
      if (phaseRef.current === "vid1" && vid1Ref.current?.paused) {
        attemptPlay(vid1Ref.current);
      } else if (phaseRef.current === "vid2" && vid2Ref.current?.paused) {
        attemptPlay(vid2Ref.current);
      }
    };
    window.addEventListener("pointerdown", resumeIfPaused, { once: true });
    window.addEventListener("keydown", resumeIfPaused, { once: true });
    return () => {
      window.removeEventListener("pointerdown", resumeIfPaused);
      window.removeEventListener("keydown", resumeIfPaused);
    };
  }, [attemptPlay]);

  return (
    <div className="relative min-h-dvh w-full overflow-hidden bg-white text-[#111111] flex items-center justify-start">
      {/* Full-Viewport Background Video Layer (Natural Brightness, No Overlay) */}
      <div className="absolute inset-0 z-0 overflow-hidden bg-white" aria-hidden="true">
        {keepVid1Mounted && phase !== "fallback" && (
          <video
            ref={vid1Ref}
            src="/video/vid1.mp4"
            autoPlay
            muted
            playsInline
            preload="auto"
            onCanPlay={handleVid1CanPlay}
            onTimeUpdate={handleVid1TimeUpdate}
            onEnded={enterVid2}
            onError={handleVid1Error}
            className="absolute inset-0 h-full w-full object-cover object-center"
          />
        )}

        {(prepareVid2 || phase === "vid2") && phase !== "fallback" && (
          <video
            ref={vid2Ref}
            src="/video/vid2.mp4"
            muted
            loop
            playsInline
            preload="auto"
            onError={handleVid2Error}
            className={`absolute inset-0 h-full w-full object-cover object-center transition-opacity duration-300 ease-out ${
              vid2Visible ? "opacity-100" : "opacity-0"
            }`}
          />
        )}

        {phase === "fallback" && (
          <div className="absolute inset-0 bg-white" />
        )}
      </div>

      {/* Left-Aligned Vertically Centered Hero Content */}
      <main
        className={`relative z-10 w-full max-w-[760px] pl-[8vw] sm:pl-[9vw] pr-6 py-12 text-left flex flex-col items-start transition-all duration-500 ease-out motion-reduce:transition-none motion-reduce:transform-none ${
          phase === "loading"
            ? "opacity-0 translate-y-3"
            : "opacity-100 translate-y-0"
        }`}
      >
        <p
          className={`font-title text-lg sm:text-2xl md:text-[26px] font-bold tracking-[-0.015em] leading-snug text-[#111111] [text-shadow:0_1px_12px_rgba(255,255,255,0.92)] transition-all duration-500 ease-out motion-reduce:transition-none motion-reduce:transform-none ${
            phase === "loading"
              ? "opacity-0 translate-y-2"
              : "opacity-100 translate-y-0"
          }`}
        >
          Hi, I&apos;m Akshat Vishwakarma.
        </p>

        <h1
          className={`mt-1.5 font-headline text-4xl sm:text-5xl md:text-6xl leading-[1.06] tracking-[-0.02em] text-[#111111] [text-shadow:0_1px_12px_rgba(255,255,255,0.92)] transition-all duration-500 delay-75 ease-out motion-reduce:transition-none motion-reduce:transform-none ${
            phase === "loading"
              ? "opacity-0 translate-y-2"
              : "opacity-100 translate-y-0"
          }`}
        >
          Welcome to Portfolio.AI
        </h1>

        <p
          className={`mt-4 max-w-lg font-body text-base sm:text-lg leading-relaxed text-[#404040] [text-shadow:0_1px_10px_rgba(255,255,255,0.9)] text-pretty transition-all duration-500 delay-100 ease-out motion-reduce:transition-none motion-reduce:transform-none ${
            phase === "loading"
              ? "opacity-0 translate-y-2"
              : "opacity-100 translate-y-0"
          }`}
        >
          An interactive AI-powered portfolio. Don&apos;t just browse my work.
          Talk to it.
        </p>

        <nav
          aria-label="Primary actions"
          className={`mt-8 flex flex-row flex-wrap items-center justify-start gap-3 transition-all duration-500 delay-150 ease-out motion-reduce:transition-none motion-reduce:transform-none ${
            phase === "loading"
              ? "opacity-0 translate-y-2"
              : "opacity-100 translate-y-0"
          }`}
        >
          <Link
            href="/chat"
            className="inline-flex items-center justify-center gap-2 rounded-full bg-[#111111] px-7 py-3 font-label text-sm sm:text-[15px] font-semibold text-white transition-all duration-150 ease-out hover:scale-[1.02] hover:bg-[#27272a] active:scale-[0.99] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#111111]"
          >
            <span>Start</span>
            <span className="material-symbols-outlined text-[18px]" aria-hidden="true">
              arrow_forward
            </span>
          </Link>

          <button
            type="button"
            onClick={() => setAboutOpen(true)}
            className={SECONDARY_ACTION_CLASS}
          >
            <span>About Project</span>
          </button>

          <a
            href={RESUME_DOWNLOAD_PATH}
            download="Akshat_Vishwakarma_Resume.pdf"
            className={SECONDARY_ACTION_CLASS}
          >
            <span>Download Resume</span>
            <span className="material-symbols-outlined text-[18px]" aria-hidden="true">
              download
            </span>
          </a>

          <a
            href={GITHUB_REPO_URL}
            target="_blank"
            rel="noopener noreferrer"
            className={SECONDARY_ACTION_CLASS}
          >
            <span>GitHub</span>
            <span className="material-symbols-outlined text-[16px]" aria-hidden="true">
              open_in_new
            </span>
          </a>
        </nav>
      </main>

      {/* Brief Minimal Loading Screen */}
      <div
        aria-hidden={phase !== "loading"}
        className={`fixed inset-0 z-30 flex flex-col items-center justify-center bg-[#09090b] transition-opacity duration-500 ease-out ${
          phase === "loading"
            ? "opacity-100"
            : "pointer-events-none opacity-0"
        }`}
      >
        <div className="flex flex-col items-center gap-4 px-6 text-center">
          <span className="font-headline text-2xl tracking-tight text-white">
            Portfolio.AI
          </span>
          <div className="h-[2px] w-36 overflow-hidden rounded-full bg-white/15">
            <div className="h-full w-1/2 rounded-full bg-white animate-landing-progress" />
          </div>
          <span className="font-mono text-xs tracking-wider text-zinc-400">
            Loading experience...
          </span>
        </div>
      </div>

      {/* About Project Architecture Modal */}
      <AboutProjectModal
        isOpen={aboutOpen}
        onClose={() => setAboutOpen(false)}
      />
    </div>
  );
}
