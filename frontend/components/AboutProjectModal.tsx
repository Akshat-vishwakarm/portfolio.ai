"use client";

import Link from "next/link";
import { useEffect } from "react";

interface AboutProjectModalProps {
  isOpen: boolean;
  onClose: () => void;
}

const ARCHITECTURE_STEPS = [
  {
    step: "1. Document Ingestion",
    detail:
      "Recursively discovers and reads personal Markdown files covering projects, skills, education, and experience.",
  },
  {
    step: "2. Text Chunking",
    detail:
      "Splits Markdown into section-preserving overlapping chunks with document paths and heading metadata.",
  },
  {
    step: "3. Embedding Generation",
    detail:
      "Encodes text into 768-dimensional semantic vectors using Google Gemini Embeddings (gemini-embedding-001).",
  },
  {
    step: "4. Vector Search",
    detail:
      "Indexes embeddings in persistent ChromaDB and combines cosine similarity with lexical BM25 scoring.",
  },
  {
    step: "5. Context Retrieval",
    detail:
      "Filters the highest-relevance portfolio chunks within score thresholds and prompt token budgets.",
  },
  {
    step: "6. LLM Response Generation",
    detail:
      "Sends only the retrieved portfolio context to the Google Gemini API to stream grounded answers with source citations.",
  },
];

export function AboutProjectModal({ isOpen, onClose }: AboutProjectModalProps) {
  useEffect(() => {
    if (!isOpen) return;
    const handleKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape") {
        onClose();
      }
    };
    window.addEventListener("keydown", handleKeyDown);
    return () => window.removeEventListener("keydown", handleKeyDown);
  }, [isOpen, onClose]);

  if (!isOpen) return null;

  return (
    <div
      role="dialog"
      aria-modal="true"
      aria-labelledby="about-project-title"
      className="fixed inset-0 z-40 flex items-center justify-center bg-black/75 backdrop-blur-xs p-4 sm:p-6"
      onClick={onClose}
    >
      <div
        className="relative w-full max-w-2xl max-h-[88dvh] overflow-y-auto rounded-2xl border border-white/15 bg-[#111114] p-6 sm:p-8 text-left text-zinc-100 shadow-2xl"
        onClick={(event) => event.stopPropagation()}
      >
        <div className="flex items-start justify-between gap-4 border-b border-white/10 pb-4">
          <div>
            <p className="font-mono text-xs uppercase tracking-widest text-zinc-400">
              Architecture Overview
            </p>
            <h2
              id="about-project-title"
              className="mt-1 font-headline text-2xl tracking-tight text-white"
            >
              About Portfolio.AI
            </h2>
          </div>

          <button
            type="button"
            onClick={onClose}
            aria-label="Close About Project dialog"
            className="inline-flex h-9 w-9 shrink-0 items-center justify-center rounded-full border border-white/15 text-zinc-300 transition-colors hover:bg-white/10 hover:text-white focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-white"
          >
            <span className="material-symbols-outlined text-[18px]" aria-hidden="true">
              close
            </span>
          </button>
        </div>

        <div className="mt-5 space-y-4 font-body text-[15px] leading-6 text-zinc-300">
          <p>
            <strong className="font-semibold text-white">Portfolio.AI</strong> is
            an interactive AI-powered personal portfolio built using{" "}
            <strong className="font-semibold text-white">
              Retrieval-Augmented Generation (RAG)
            </strong>
            . Instead of scrolling through static resume pages, visitors can have
            a direct conversation with an AI assistant representing Akshat
            Vishwakarma to explore his skills, projects, education, and
            development experience.
          </p>
          <p>
            Every response is grounded in Akshat&apos;s personal Markdown
            knowledge base—retrieving only relevant documented sections and
            sending them to the LLM so answers stay factual and transparent with
            source filenames.
          </p>
        </div>

        <div className="mt-6">
          <h3 className="font-headline text-base text-white">
            Technical RAG Pipeline
          </h3>
          <ol className="mt-3 grid gap-2.5 sm:grid-cols-2">
            {ARCHITECTURE_STEPS.map((item) => (
              <li
                key={item.step}
                className="rounded-xl border border-white/10 bg-white/[0.03] p-3.5"
              >
                <div className="font-label text-[13px] font-semibold text-white">
                  {item.step}
                </div>
                <p className="mt-1 font-body text-[13px] leading-5 text-zinc-400">
                  {item.detail}
                </p>
              </li>
            ))}
          </ol>
        </div>

        <div className="mt-6 flex flex-wrap items-center justify-end gap-3 border-t border-white/10 pt-4">
          <button
            type="button"
            onClick={onClose}
            className="rounded-full border border-white/20 px-5 py-2 font-label text-[13px] text-zinc-200 transition-colors hover:bg-white/10 hover:text-white focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-white"
          >
            Close
          </button>
          <Link
            href="/chat"
            className="inline-flex items-center gap-1.5 rounded-full bg-white px-5 py-2 font-label text-[13px] font-semibold text-[#111111] transition-colors hover:bg-zinc-200 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-white"
          >
            <span>Start Chatting</span>
            <span className="material-symbols-outlined text-[16px]" aria-hidden="true">
              arrow_forward
            </span>
          </Link>
        </div>
      </div>
    </div>
  );
}
