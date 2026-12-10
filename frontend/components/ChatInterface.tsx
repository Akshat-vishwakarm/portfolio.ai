"use client";

import { useEffect, useRef } from "react";
import { useChatWorkspace } from "@/hooks/useChatWorkspace";
import {
  COMPLETE_PROFILE_SUMMARY_PROMPT,
  STITCH_SUGGESTED_PROMPTS,
} from "@/lib/constants";
import { ChatInput } from "./ChatInput";
import { MascotDisplay } from "./MascotDisplay";
import { MessageBubble } from "./MessageBubble";

interface ChatInterfaceProps {
  initialMascots: string[];
}

export function ChatInterface({ initialMascots }: ChatInterfaceProps) {
  const {
    messages,
    sessionResetNonce,
    health,
    backendOffline,
    isStreaming,
    promptCount,
    sendMessage,
    retryMessage,
    stopStreaming,
    clearConversation,
    refreshHealth,
  } = useChatWorkspace();

  const bottomRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth", block: "end" });
  }, [messages.length, messages[messages.length - 1]?.content]);

  return (
    <div className="min-h-dvh w-full flex flex-col md:flex-row bg-surface">
      {/* LEFT SECTION: MASCOT DISPLAY AREA (38% tablet, 40% desktop, hidden on mobile) */}
      <aside
        aria-label="Portfolio mascot"
        className="hidden md:flex md:w-[38%] lg:w-[40%] md:sticky md:top-0 md:h-dvh items-center justify-center bg-surface px-6 lg:px-10 py-8 select-none pointer-events-none"
      >
        <MascotDisplay images={initialMascots} triggerCount={promptCount} />
      </aside>

      {/* RIGHT SECTION: AI CHAT INTERFACE (100% mobile, 62% tablet, 60% desktop) */}
      <div className="w-full md:w-[62%] lg:w-[60%] min-h-dvh flex flex-col bg-surface">
        {/* Minimal Sticky Header */}
        <header className="sticky top-0 z-20 bg-surface border-b border-outline-variant">
          <div className="w-full max-w-[740px] px-4 sm:px-6 lg:pl-6 lg:pr-8 py-4 flex items-center justify-between gap-3">
            <div className="flex flex-col">
              <h1 className="font-headline text-headline-md text-on-surface">
                portfoli.ai
              </h1>
              <p className="font-body text-body-sm text-on-surface-variant">
                Personal AI Portfolio Assistant
              </p>
            </div>

            <button
              id="clear-chat-btn"
              type="button"
              onClick={clearConversation}
              disabled={messages.length === 0 && !isStreaming}
              className="inline-flex items-center justify-center px-3 py-1.5 rounded-[8px] border border-outline-variant bg-surface text-on-surface font-label text-label-sm hover:bg-surface-container transition-colors duration-120 ease-out disabled:opacity-40"
            >
              Clear Chat
            </button>
          </div>
        </header>

        {/* Scrollable Conversation Stream */}
        <main
          id="chat-scroll-area"
          className="flex-1 w-full max-w-[740px] px-4 sm:px-6 lg:pl-6 lg:pr-8 py-6 flex flex-col gap-8"
        >
          {messages.length === 0 ? (
            <div className="py-8 flex flex-col gap-2 max-w-prose">
              <h2 className="font-headline text-headline-sm text-on-surface">
                Start a new conversation
              </h2>
              <p className="font-body text-body-md text-on-surface-variant text-pretty">
                Ask anything about Akshat&apos;s projects, technical skills,
                hackathons, or select a prompt below.
              </p>

              {backendOffline && (
                <div className="mt-4 rounded-[8px] border border-outline-variant bg-surface-container px-4 py-3 font-body text-body-sm text-on-surface flex items-center justify-between gap-3">
                  <span>
                    Backend service is waking up or temporarily unreachable. If hosted
                    on Render, cold starts can take up to ~30–50 seconds.
                  </span>
                  <button
                    type="button"
                    onClick={() => void refreshHealth()}
                    className="shrink-0 rounded-[8px] border border-outline bg-surface px-3 py-1 font-label text-label-sm text-on-surface hover:bg-surface-container-high transition-colors duration-120 ease-out"
                  >
                    Reconnect
                  </button>
                </div>
              )}

              {!backendOffline && health && !health.gemini_configured && (
                <div className="mt-4 rounded-[8px] border border-outline-variant bg-surface-container px-4 py-3 font-body text-body-sm text-on-surface">
                  Gemini API key is not configured on the backend service. Set{" "}
                  <code className="font-mono">GEMINI_API_KEY</code> and restart the backend.
                </div>
              )}
            </div>
          ) : (
            <div id="messages-container" className="flex flex-col gap-8">
              {messages.map((msg) => (
                <MessageBubble
                  key={msg.id}
                  message={msg}
                  onRetry={(msgId, q) => void retryMessage(msgId, q)}
                />
              ))}
              <div ref={bottomRef} />
            </div>
          )}
        </main>

        {/* Sticky Bottom Composer: Suggested Questions + Complete Profile Summary + Input */}
        <footer className="sticky bottom-0 z-20 bg-surface pt-3 pb-4 sm:pb-6">
          <div className="w-full max-w-[740px] px-4 sm:px-6 lg:pl-6 lg:pr-8 flex flex-col gap-3">
            <div className="flex items-center gap-2 overflow-x-auto no-scrollbar sm:flex-wrap pb-1">
              {STITCH_SUGGESTED_PROMPTS.map((item) => (
                <button
                  key={item.key}
                  type="button"
                  disabled={isStreaming}
                  onClick={() => void sendMessage(item.query)}
                  className="inline-flex items-center px-3 py-1 rounded-full bg-surface-container border border-outline-variant text-on-surface font-label text-label-sm hover:bg-surface-container-high transition-colors duration-120 ease-out whitespace-nowrap shrink-0 disabled:opacity-40"
                >
                  <span>{item.label}</span>
                </button>
              ))}

              <span
                className="hidden sm:inline-block w-px h-4 bg-outline-variant mx-1"
                aria-hidden="true"
              />

              <button
                id="complete-summary-btn"
                type="button"
                disabled={isStreaming}
                onClick={() =>
                  void sendMessage(COMPLETE_PROFILE_SUMMARY_PROMPT.query)
                }
                className="inline-flex items-center justify-center gap-1 px-3 py-1 rounded-full bg-primary text-on-primary font-label text-label-sm hover:opacity-90 transition-colors duration-120 ease-out whitespace-nowrap shrink-0 disabled:opacity-40"
              >
                <span>{COMPLETE_PROFILE_SUMMARY_PROMPT.label}</span>
              </button>
            </div>

            <ChatInput
              key={sessionResetNonce}
              onSend={(q) => void sendMessage(q)}
              onStop={stopStreaming}
              isLoading={isStreaming}
            />
          </div>
        </footer>
      </div>
    </div>
  );
}
