import type {
  HealthStatus,
  IngestResponse,
  KnowledgeStats,
  MessageRole,
  RetrievalInfo,
  SourceReference,
} from "@/types/chat";

function resolveApiBaseUrl(): string {
  const configured = (
    process.env.NEXT_PUBLIC_API_BASE_URL ||
    process.env.NEXT_PUBLIC_API_URL ||
    ""
  )
    .trim()
    .replace(/\/+$/, "");

  if (configured) {
    return configured;
  }
  if (process.env.NODE_ENV !== "production") {
    return "http://localhost:8000";
  }
  return "";
}

export function getApiBaseUrl(): string {
  const url = resolveApiBaseUrl();
  if (!url) {
    throw new ApiRequestError(
      "Backend API URL is not configured for production (set NEXT_PUBLIC_API_BASE_URL).",
      500
    );
  }
  return url;
}

export interface HistoryPayloadItem {
  role: MessageRole;
  content: string;
}

export interface ChatApiResult {
  answer: string;
  conversation_id?: string;
  sources: SourceReference[];
  retrieval_info: RetrievalInfo;
}

export interface ConversationSummaryResult {
  summary: string;
  conversation_id: string;
  turns_summarized: number;
}

export class ApiRequestError extends Error {
  status: number;
  retryAfter?: number;

  constructor(message: string, status: number, retryAfter?: number) {
    super(message);
    this.name = "ApiRequestError";
    this.status = status;
    this.retryAfter = retryAfter;
  }
}

export async function fetchHealth(timeoutMs = 12_000): Promise<HealthStatus> {
  const baseUrl = getApiBaseUrl();
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);

  try {
    const response = await fetch(`${baseUrl}/health`, {
      method: "GET",
      cache: "no-store",
      signal: controller.signal,
    });
    if (!response.ok) {
      throw new ApiRequestError("Backend health check failed.", response.status);
    }
    return response.json();
  } catch (err) {
    if (err instanceof ApiRequestError) throw err;
    throw new ApiRequestError(
      "Backend service is waking up or temporarily unreachable.",
      503
    );
  } finally {
    clearTimeout(timer);
  }
}

export async function fetchStats(): Promise<KnowledgeStats> {
  const response = await fetch(`${getApiBaseUrl()}/stats`, {
    method: "GET",
    cache: "no-store",
  });
  if (!response.ok) {
    throw new ApiRequestError("Unable to load knowledge statistics.", response.status);
  }
  return response.json();
}

export async function triggerIngest(rebuild = false): Promise<IngestResponse> {
  const response = await fetch(`${getApiBaseUrl()}/ingest`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ rebuild }),
  });
  if (!response.ok) {
    const data = await response.json().catch(() => ({}));
    throw new ApiRequestError(
      data.detail || "Knowledge synchronization failed.",
      response.status
    );
  }
  return response.json();
}

export async function sendChatMessage(
  question: string,
  history: HistoryPayloadItem[]
): Promise<ChatApiResult> {
  const response = await fetch(`${getApiBaseUrl()}/chat`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ question, history }),
  });

  if (!response.ok) {
    const retryHeader = response.headers.get("Retry-After");
    const retryAfter = retryHeader ? Number.parseInt(retryHeader, 10) : undefined;
    const data = await response.json().catch(() => ({}));
    throw new ApiRequestError(
      data.detail || "Unable to generate a response right now.",
      response.status,
      Number.isFinite(retryAfter) ? retryAfter : undefined
    );
  }
  return response.json();
}

export async function sendApiChat(
  message: string,
  conversationId?: string,
  history: HistoryPayloadItem[] = []
): Promise<ChatApiResult> {
  const response = await fetch(`${getApiBaseUrl()}/api/chat`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      message,
      conversation_id: conversationId,
      history,
    }),
  });

  if (!response.ok) {
    const retryHeader = response.headers.get("Retry-After");
    const retryAfter = retryHeader ? Number.parseInt(retryHeader, 10) : undefined;
    const data = await response.json().catch(() => ({}));
    throw new ApiRequestError(
      data.detail || "Unable to generate a response right now.",
      response.status,
      Number.isFinite(retryAfter) ? retryAfter : undefined
    );
  }
  return response.json();
}

export async function requestConversationSummary(
  history: HistoryPayloadItem[],
  conversationId?: string
): Promise<ConversationSummaryResult> {
  const response = await fetch(`${getApiBaseUrl()}/api/summary`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      conversation_id: conversationId,
      history,
    }),
  });
  if (!response.ok) {
    const data = await response.json().catch(() => ({}));
    throw new ApiRequestError(
      data.detail || "Unable to summarize conversation right now.",
      response.status
    );
  }
  return response.json();
}

export interface StreamHandlers {
  onMetadata?: (sources: SourceReference[], retrievalInfo: RetrievalInfo) => void;
  onToken?: (delta: string) => void;
  onDone?: (result: ChatApiResult) => void;
}

export async function streamChatMessage(
  question: string,
  history: HistoryPayloadItem[],
  handlers: StreamHandlers,
  signal?: AbortSignal
): Promise<void> {
  const baseUrl = getApiBaseUrl();
  const timeoutController = new AbortController();
  const coldStartTimeout = setTimeout(() => timeoutController.abort(), 75_000);

  const forwardAbort = () => timeoutController.abort();
  signal?.addEventListener("abort", forwardAbort, { once: true });

  let response: Response;
  try {
    response = await fetch(`${baseUrl}/chat/stream`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question, history }),
      signal: timeoutController.signal,
    });
  } catch (err) {
    clearTimeout(coldStartTimeout);
    signal?.removeEventListener("abort", forwardAbort);
    if (signal?.aborted) {
      throw err;
    }
    throw new ApiRequestError(
      "Backend service may be waking up from idle sleep (cold start) or is temporarily unreachable. Please retry in a few seconds.",
      503
    );
  }

  try {
    if (!response.ok || !response.body) {
      const retryHeader = response.headers.get("Retry-After");
      const retryAfter = retryHeader ? Number.parseInt(retryHeader, 10) : undefined;
      const data = await response.json().catch(() => ({}));
      const msg =
        response.status === 502 || response.status === 503
          ? data.detail ||
            "Backend service is warming up or temporarily unavailable. Please retry in a moment."
          : data.detail || "Failed to connect to the streaming endpoint.";
      throw new ApiRequestError(
        msg,
        response.status,
        Number.isFinite(retryAfter) ? retryAfter : undefined
      );
    }

    const reader = response.body.getReader();
    const decoder = new TextDecoder("utf-8");
    let buffer = "";
    let doneReceived = false;

    const processBlock = (rawBlock: string) => {
      const lines = rawBlock.split(/\r?\n/);
      let eventName = "message";
      const dataLines: string[] = [];

      for (const line of lines) {
        if (line.startsWith("event:")) {
          eventName = line.slice(6).trim();
        } else if (line.startsWith("data:")) {
          dataLines.push(line.slice(5).trim());
        }
      }

      if (dataLines.length === 0) return;
      const parsed = JSON.parse(dataLines.join("\n"));

      if (eventName === "metadata") {
        handlers.onMetadata?.(parsed.sources || [], parsed.retrieval_info);
      } else if (eventName === "token") {
        handlers.onToken?.(parsed.text || "");
      } else if (eventName === "done") {
        doneReceived = true;
        handlers.onDone?.({
          answer: parsed.answer || "",
          sources: parsed.sources || [],
          retrieval_info: parsed.retrieval_info,
        });
      } else if (eventName === "error") {
        throw new ApiRequestError(
          parsed.detail || "Streaming error occurred.",
          Number(parsed.code) || 500,
          typeof parsed.retry_after === "number" ? parsed.retry_after : undefined
        );
      }
    };

    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });

      const parts = buffer.split(/\r?\n\r?\n/);
      buffer = parts.pop() || "";
      for (const part of parts) {
        if (part.trim()) {
          processBlock(part);
        }
      }
    }

    if (buffer.trim()) {
      processBlock(buffer);
    }

    if (!doneReceived) {
      throw new ApiRequestError(
        "Response stream ended unexpectedly before completion.",
        502
      );
    }
  } finally {
    clearTimeout(coldStartTimeout);
    signal?.removeEventListener("abort", forwardAbort);
  }
}
