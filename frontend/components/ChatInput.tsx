"use client";

import { useEffect, useRef, useState, type KeyboardEvent } from "react";

interface ChatInputProps {
  onSend: (message: string) => void;
  onStop?: () => void;
  isLoading: boolean;
}

const MAX_CHARS = 2000;

export function ChatInput({ onSend, onStop, isLoading }: ChatInputProps) {
  const [value, setValue] = useState("");
  const textareaRef = useRef<HTMLTextAreaElement | null>(null);

  useEffect(() => {
    const el = textareaRef.current;
    if (!el) return;
    el.style.height = "auto";
    el.style.height = `${Math.max(48, Math.min(el.scrollHeight, 180))}px`;
  }, [value]);

  const submitMessage = () => {
    const trimmed = value.trim();
    if (!trimmed || isLoading) return;
    onSend(trimmed);
    setValue("");
    if (textareaRef.current) {
      textareaRef.current.style.height = "48px";
    }
  };

  const handleKeyDown = (event: KeyboardEvent<HTMLTextAreaElement>) => {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      submitMessage();
    }
  };

  return (
    <div className="w-full rounded-lg bg-surface border border-outline focus-within:border-primary transition-colors duration-120 ease-out px-4 py-3 flex flex-col gap-2">
      <textarea
        ref={textareaRef}
        id="chat-input"
        rows={2}
        value={value}
        maxLength={MAX_CHARS}
        disabled={isLoading}
        onChange={(e) => setValue(e.target.value)}
        onKeyDown={handleKeyDown}
        placeholder="Ask me about my projects, skills, experience, or anything else..."
        aria-label="Ask Akshat AI"
        className="w-full resize-none bg-transparent border-0 p-0 text-on-surface placeholder:text-on-surface-variant font-body text-body-md focus:ring-0 focus:outline-none disabled:opacity-60"
      />

      <div className="flex items-center justify-between gap-3">
        <span className="font-body text-body-sm text-on-surface-variant">
          Enter to send · Shift + Enter for new line
        </span>

        {isLoading && onStop ? (
          <button
            type="button"
            onClick={onStop}
            aria-label="Stop response"
            className="inline-flex items-center justify-center w-9 h-9 rounded-full bg-primary text-on-primary hover:opacity-90 transition-colors duration-120 ease-out shrink-0"
          >
            <span
              className="material-symbols-outlined text-[18px]"
              aria-hidden="true"
            >
              stop
            </span>
          </button>
        ) : (
          <button
            id="send-btn"
            type="button"
            onClick={submitMessage}
            disabled={isLoading || !value.trim()}
            aria-label="Send message"
            className="inline-flex items-center justify-center w-9 h-9 rounded-full bg-primary text-on-primary hover:opacity-90 transition-colors duration-120 ease-out disabled:opacity-30 shrink-0"
          >
            <span
              className="material-symbols-outlined text-[18px]"
              aria-hidden="true"
            >
              arrow_upward
            </span>
          </button>
        )}
      </div>
    </div>
  );
}
