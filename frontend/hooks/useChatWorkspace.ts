"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import {
  ApiRequestError,
  fetchHealth,
  streamChatMessage,
  type HistoryPayloadItem,
} from "@/lib/api";
import { clearLegacyChatStorage } from "@/lib/storageCleanup";
import type { ChatMessageItem, HealthStatus } from "@/types/chat";

function makeId(prefix: string): string {
  if (typeof crypto !== "undefined" && typeof crypto.randomUUID === "function") {
    return `${prefix}_${crypto.randomUUID()}`;
  }
  return `${prefix}_${Date.now()}_${Math.random().toString(36).slice(2, 8)}`;
}

const MAX_HISTORY_ITEM_CHARS = 3800;

function buildHistoryPayload(items: ChatMessageItem[]): HistoryPayloadItem[] {
  return items
    .filter((m) => !m.isError && !m.isStreaming && m.content.trim().length > 0)
    .slice(-12)
    .map((m) => ({
      role: m.role,
      content: m.content.trim().slice(0, MAX_HISTORY_ITEM_CHARS),
    }));
}

export function useChatWorkspace() {
  const [messages, setMessages] = useState<ChatMessageItem[]>([]);
  const [conversationId, setConversationId] = useState<string>("");
  const [sessionResetNonce, setSessionResetNonce] = useState(0);
  const [health, setHealth] = useState<HealthStatus | null>(null);
  const [backendOffline, setBackendOffline] = useState(false);
  const [isStreaming, setIsStreaming] = useState(false);
  const [promptCount, setPromptCount] = useState(0);

  const abortRef = useRef<AbortController | null>(null);
  const submittingRef = useRef(false);

  const refreshHealth = useCallback(async () => {
    try {
      const data = await fetchHealth();
      setHealth(data);
      setBackendOffline(false);
    } catch {
      setBackendOffline(true);
    }
  }, []);

  useEffect(() => {
    void refreshHealth();
  }, [refreshHealth]);

  const clearConversation = useCallback(() => {
    abortRef.current?.abort();
    abortRef.current = null;
    submittingRef.current = false;
    setIsStreaming(false);
    setMessages([]);
    setConversationId(makeId("conv"));
    setSessionResetNonce((prev) => prev + 1);
    clearLegacyChatStorage();
  }, []);

  // Always start with a completely clean session on mount and bfcache restores.
  useEffect(() => {
    clearLegacyChatStorage();
    setConversationId(makeId("conv"));

    const handlePageShow = (event: PageTransitionEvent) => {
      if (event.persisted) {
        clearConversation();
      }
    };

    window.addEventListener("pageshow", handlePageShow);
    return () => {
      window.removeEventListener("pageshow", handlePageShow);
      abortRef.current?.abort();
    };
  }, [clearConversation]);

  const stopStreaming = useCallback(() => {
    abortRef.current?.abort();
  }, []);

  const runStreamingTurn = useCallback(
    async (
      question: string,
      historyPayload: HistoryPayloadItem[],
      assistantMsgId: string
    ) => {
      const controller = new AbortController();
      abortRef.current = controller;
      setIsStreaming(true);

      const updateAssistant = (
        updater: (msg: ChatMessageItem) => ChatMessageItem
      ) => {
        setMessages((prev) =>
          prev.map((m) => (m.id === assistantMsgId ? updater(m) : m))
        );
      };

      try {
        submittingRef.current = true;
        await streamChatMessage(
          question,
          historyPayload,
          {
            onMetadata: (sources, retrievalInfo) => {
              updateAssistant((msg) => ({
                ...msg,
                sources,
                retrievalInfo,
              }));
            },
            onToken: (delta) => {
              updateAssistant((msg) => ({
                ...msg,
                content: msg.content + delta,
              }));
            },
            onDone: (result) => {
              updateAssistant((msg) => ({
                ...msg,
                content: result.answer || msg.content,
                sources: result.sources,
                retrievalInfo: result.retrieval_info,
                isStreaming: false,
              }));
            },
          },
          controller.signal
        );
        setBackendOffline(false);
      } catch (err) {
        if (controller.signal.aborted) {
          updateAssistant((msg) => ({
            ...msg,
            content: msg.content || "_Generation stopped._",
            isStreaming: false,
          }));
          return;
        }

        const friendlyError =
          err instanceof ApiRequestError
            ? err.message
            : "Backend service is currently waking up or unreachable. Please retry in a few seconds.";

        if (!(err instanceof ApiRequestError) || err.status >= 502) {
          setBackendOffline(true);
        }

        updateAssistant((msg) => ({
          ...msg,
          content: friendlyError,
          isStreaming: false,
          isError: true,
          retryQuestion: question,
        }));
      } finally {
        if (abortRef.current === controller) {
          abortRef.current = null;
        }
        submittingRef.current = false;
        setIsStreaming(false);
      }
    },
    []
  );

  const sendMessage = useCallback(
    async (rawQuestion: string) => {
      const question = rawQuestion.trim();
      if (!question || isStreaming || submittingRef.current) return;
      submittingRef.current = true;

      const now = new Date().toISOString();
      const userMessage: ChatMessageItem = {
        id: makeId("usr"),
        role: "user",
        content: question,
        createdAt: now,
      };
      const assistantMessage: ChatMessageItem = {
        id: makeId("ast"),
        role: "assistant",
        content: "",
        createdAt: now,
        isStreaming: true,
      };

      const historyPayload = buildHistoryPayload(messages);

      setMessages((prev) => [...prev, userMessage, assistantMessage]);
      setPromptCount((prev) => prev + 1);

      await runStreamingTurn(question, historyPayload, assistantMessage.id);
    },
    [messages, isStreaming, runStreamingTurn]
  );

  const retryMessage = useCallback(
    async (failedAssistantId: string, question: string) => {
      if (isStreaming || submittingRef.current) return;
      submittingRef.current = true;
      const failedIdx = messages.findIndex((m) => m.id === failedAssistantId);
      const priorSlice = failedIdx > 0 ? messages.slice(0, failedIdx - 1) : [];

      const historyPayload = buildHistoryPayload(priorSlice);

      const replacementId = makeId("ast");
      const replacementMsg: ChatMessageItem = {
        id: replacementId,
        role: "assistant",
        content: "",
        createdAt: new Date().toISOString(),
        isStreaming: true,
      };

      setMessages((prev) =>
        prev.map((m) => (m.id === failedAssistantId ? replacementMsg : m))
      );

      await runStreamingTurn(question, historyPayload, replacementId);
    },
    [messages, isStreaming, runStreamingTurn]
  );

  return {
    messages,
    conversationId,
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
  };
}
