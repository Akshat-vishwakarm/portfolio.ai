"use client";

import { useState } from "react";
import type { RetrievalInfo, SourceReference } from "@/types/chat";

interface SourceReferencesProps {
  sources: SourceReference[];
  retrievalInfo?: RetrievalInfo;
  copied: boolean;
  onCopy: () => void;
  showCopy?: boolean;
}

export function SourceReferences({
  sources,
  retrievalInfo,
  copied,
  onCopy,
  showCopy = true,
}: SourceReferencesProps) {
  const [drawerOpen, setDrawerOpen] = useState(false);

  const uniqueDocs = Array.from(
    new Map(sources.map((src) => [src.source_path, src])).values()
  );

  const uniqueCategories = Array.from(
    new Set(
      sources
        .map((src) => src.category)
        .filter((cat): cat is string => Boolean(cat && cat !== "general"))
    )
  );

  // Count excerpts per document for the expandable source drawer.
  const docCounts = new Map<string, number>();
  for (const src of sources) {
    docCounts.set(src.document_name, (docCounts.get(src.document_name) || 0) + 1);
  }
  const chunkBreakdown = Array.from(docCounts.entries())
    .map(([name, count]) => `${name} (${count})`)
    .join(" · ");

  const scores = sources.map((s) => s.score).filter((n) => Number.isFinite(n));
  const minScore = scores.length > 0 ? Math.min(...scores).toFixed(2) : null;
  const maxScore = scores.length > 0 ? Math.max(...scores).toFixed(2) : null;
  const modelName = retrievalInfo?.model || "gemini-3.5-flash-lite";

  return (
    <div className="border-t border-outline-variant pt-3 flex flex-col gap-3">
      {uniqueDocs.length > 0 && (
        <div className="flex flex-wrap items-center gap-2">
          <span className="font-label text-label-sm text-on-surface-variant mr-1">
            SOURCES
          </span>
          {uniqueDocs.map((src) => (
            <button
              key={src.source_path}
              type="button"
              onClick={() => setDrawerOpen((prev) => !prev)}
              title={`${src.source_path} — ${src.heading}`}
              className="inline-flex items-center gap-1 px-2 py-1 rounded-sm bg-surface-container border border-outline-variant text-on-surface hover:bg-surface-container-high transition-colors duration-120 ease-out"
            >
              <span
                className="material-symbols-outlined text-[14px] text-on-surface-variant"
                aria-hidden="true"
              >
                description
              </span>
              <span className="font-mono text-mono-sm">{src.document_name}</span>
              {src.category && src.category !== "general" && (
                <span className="font-label text-[10px] uppercase tracking-wide text-on-surface-variant">
                  · {src.category}
                </span>
              )}
            </button>
          ))}
        </div>
      )}

      <div className="flex items-center justify-between gap-3">
        <div className="flex items-center gap-3">
          {sources.length > 0 && (
            <button
              type="button"
              onClick={() => setDrawerOpen((prev) => !prev)}
              aria-expanded={drawerOpen}
              className="inline-flex items-center gap-1 font-label text-label-sm text-on-surface-variant hover:text-on-surface transition-colors duration-120 ease-out"
            >
              <span>
                {sources.length} {sources.length === 1 ? "chunk" : "chunks"}
              </span>
              <span
                className="material-symbols-outlined text-[16px]"
                aria-hidden="true"
              >
                {drawerOpen ? "expand_less" : "expand_more"}
              </span>
            </button>
          )}
          <span className="font-mono text-mono-sm text-on-surface-variant">
            {modelName}
          </span>
        </div>

        {showCopy && (
          <button
            type="button"
            onClick={onCopy}
            className="inline-flex items-center justify-center gap-1 px-3 py-1 rounded-[8px] border border-outline-variant bg-surface text-on-surface hover:bg-surface-container transition-colors duration-120 ease-out"
            aria-label="Copy response"
          >
            <span
              className="material-symbols-outlined text-[15px] text-on-surface-variant"
              aria-hidden="true"
            >
              content_copy
            </span>
            <span className="font-label text-label-sm">
              {copied ? "Copied" : "Copy"}
            </span>
          </button>
        )}
      </div>

      {drawerOpen && sources.length > 0 && (
        <div className="rounded-[8px] bg-surface-container border border-outline-variant p-3 flex flex-col gap-1">
          <span className="font-mono text-mono-sm text-on-surface-variant">
            {uniqueDocs.length} {uniqueDocs.length === 1 ? "source" : "sources"}
            {uniqueCategories.length > 0 ? ` · ${uniqueCategories.join(", ")}` : ""}
            {minScore && maxScore ? ` · relevance ${minScore}–${maxScore}` : ""}
          </span>
          <p className="font-body text-body-sm text-on-surface">
            {chunkBreakdown}
          </p>
          <div className="mt-1 flex flex-col gap-1">
            {sources.map((src, idx) => (
              <div
                key={`${src.source_path}-${idx}`}
                className="flex items-center justify-between gap-2 text-body-sm text-on-surface-variant"
              >
                <span className="truncate font-mono text-mono-sm">
                  {src.source_path} — {src.heading || "Overview"}
                </span>
                <span className="shrink-0 font-mono text-mono-sm">
                  {src.score.toFixed(2)}
                </span>
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}
