"use client";

import { useState, type ReactNode } from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import type { ChatMessageItem } from "@/types/chat";
import { LoadingIndicator } from "./LoadingIndicator";
import { SourceReferences } from "./SourceReferences";

interface MessageBubbleProps {
  message: ChatMessageItem;
  onRetry?: (messageId: string, question: string) => void;
}

function CodeBlock({
  className,
  children,
}: {
  className?: string;
  children?: ReactNode;
}) {
  const [copiedCode, setCopiedCode] = useState(false);
  const codeText = String(children ?? "").replace(/\n$/, "");
  const languageMatch = /language-(\w+)/.exec(className || "");
  const isInline = !languageMatch && !codeText.includes("\n");

  if (isInline) {
    return (
      <code className="rounded-sm bg-surface-container border border-outline-variant px-1.5 py-0.5 font-mono text-[13px] text-on-surface">
        {children}
      </code>
    );
  }

  const handleCopyCode = async () => {
    try {
      await navigator.clipboard.writeText(codeText);
      setCopiedCode(true);
      setTimeout(() => setCopiedCode(false), 1500);
    } catch {
      // Clipboard may be restricted in non-HTTPS contexts.
    }
  };

  return (
    <div className="my-3 overflow-hidden rounded-[8px] border border-outline-variant bg-surface-container">
      <div className="flex items-center justify-between border-b border-outline-variant px-3 py-1.5">
        <span className="font-mono text-mono-sm text-on-surface-variant">
          {languageMatch?.[1] || "code"}
        </span>
        <button
          type="button"
          onClick={handleCopyCode}
          className="font-label text-label-sm text-on-surface-variant hover:text-on-surface transition-colors duration-120 ease-out"
        >
          {copiedCode ? "Copied" : "Copy"}
        </button>
      </div>
      <pre className="overflow-x-auto p-3 font-mono text-[13px] leading-5 text-on-surface">
        <code>{codeText}</code>
      </pre>
    </div>
  );
}

export function MessageBubble({ message, onRetry }: MessageBubbleProps) {
  const [copiedAnswer, setCopiedAnswer] = useState(false);

  const handleCopyAnswer = async () => {
    if (!message.content) return;
    try {
      await navigator.clipboard.writeText(message.content);
      setCopiedAnswer(true);
      setTimeout(() => setCopiedAnswer(false), 1500);
    } catch {
      // Clipboard may be unavailable.
    }
  };

  if (message.role === "user") {
    return (
      <div className="flex flex-col items-start gap-1">
        <span className="font-label text-label-sm text-on-surface-variant">
          You
        </span>
        <div className="px-4 py-3 rounded-md bg-surface-container border border-outline-variant max-w-prose">
          <p className="font-body text-body-md text-on-surface text-pretty whitespace-pre-wrap break-words">
            {message.content}
          </p>
        </div>
      </div>
    );
  }

  return (
    <article className="flex flex-col gap-4 max-w-prose">
      <div className="flex items-center gap-2">
        <span className="font-label text-label-sm text-on-surface-variant">
          Akshat AI
        </span>
      </div>

      {message.isStreaming && !message.content ? (
        <LoadingIndicator />
      ) : (
        <div className="prose-editorial break-words">
          <ReactMarkdown
            remarkPlugins={[remarkGfm]}
            components={{
              code: ({ className, children }) => (
                <CodeBlock className={className}>{children}</CodeBlock>
              ),
              a: ({ href, children }) => (
                <a href={href} target="_blank" rel="noopener noreferrer">
                  {children}
                </a>
              ),
            }}
          >
            {message.content}
          </ReactMarkdown>
        </div>
      )}

      {!message.isStreaming && message.isError && message.retryQuestion && onRetry && (
        <div className="border-t border-outline-variant pt-3 flex items-center justify-between gap-3">
          <span className="font-body text-body-sm text-on-surface-variant">
            Request failed. Your question was preserved.
          </span>
          <button
            type="button"
            onClick={() => onRetry(message.id, message.retryQuestion!)}
            className="inline-flex items-center justify-center px-3 py-1 rounded-[8px] border border-outline bg-surface text-on-surface font-label text-label-sm hover:bg-surface-container transition-colors duration-120 ease-out"
          >
            Retry
          </button>
        </div>
      )}

      {!message.isStreaming && !message.isError && message.content && (
        <SourceReferences
          sources={message.sources || []}
          retrievalInfo={message.retrievalInfo}
          copied={copiedAnswer}
          onCopy={handleCopyAnswer}
          showCopy={true}
        />
      )}
    </article>
  );
}
