import type {
  HealthStatus,
  IngestResponse,
  KnowledgeStats,
  MessageRole,
  RetrievalInfo,
  SourceReference,
} from "@/types/chat";

const API_BASE_URL = (
  process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000"
).replace(/\/+$/, "");

export interface HistoryPayloadItem {
  role: MessageRole;
  content: string;
}

export interface ChatApiResult {
  answer: string;
  sources: SourceReference[];
  retrieval_info: RetrievalInfo;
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

export async function fetchHealth(): Promise<HealthStatus> {
  const response = await fetch(`${API_BASE_URL}/health`, {
    method: "GET",
    cache: "no-store",
  });
  if (!response.ok) {
    throw new ApiRequestError("Backend health check failed.", response.status);
  }
  return response.json();
}

export async function fetchStats(): Promise<KnowledgeStats> {
  const response = await fetch(`${API_BASE_URL}/stats`, {
    method: "GET",
    cache: "no-store",
  });
  if (!response.ok) {
    throw new ApiRequestError("Unable to load knowledge statistics.", response.status);
  }
  return response.json();
}

export async function triggerIngest(rebuild = false): Promise<IngestResponse> {
  const response = await fetch(`${API_BASE_URL}/ingest`, {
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
  const response = await fetch(`${API_BASE_URL}/chat`, {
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
  const response = await fetch(`${API_BASE_URL}/chat/stream`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ question, history }),
    signal,
  });

  if (!response.ok || !response.body) {
    const retryHeader = response.headers.get("Retry-After");
    const retryAfter = retryHeader ? Number.parseInt(retryHeader, 10) : undefined;
    const data = await response.json().catch(() => ({}));
    throw new ApiRequestError(
      data.detail || "Failed to connect to the streaming endpoint.",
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
}
