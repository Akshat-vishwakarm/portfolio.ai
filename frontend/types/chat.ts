export type MessageRole = "user" | "assistant";

export interface SourceReference {
  document_name: string;
  source_path: string;
  heading: string;
  category?: string;
  project?: string;
  score: number;
}

export interface RetrievalInfo {
  chunks_retrieved: number;
  min_relevance_score: number;
  model: string;
  fallback_triggered: boolean;
  index_empty: boolean;
}

export interface ChatMessageItem {
  id: string;
  role: MessageRole;
  content: string;
  createdAt: string;
  sources?: SourceReference[];
  retrievalInfo?: RetrievalInfo;
  isStreaming?: boolean;
  isError?: boolean;
  retryQuestion?: string;
}

export interface ConversationThread {
  id: string;
  title: string;
  createdAt: string;
  updatedAt: string;
  messages: ChatMessageItem[];
}

export interface HealthStatus {
  status: "ok" | "degraded";
  service: string;
  vector_db_ready: boolean;
  total_chunks: number;
  knowledge_files: number;
  gemini_configured: boolean;
  gemini_model: string;
}

export interface DocumentStat {
  source_path: string;
  document_name: string;
  category: string;
  chunks: number;
}

export interface KnowledgeStats {
  total_files: number;
  total_chunks: number;
  categories: Record<string, number>;
  documents: DocumentStat[];
  embedding_model: string;
  llm_model: string;
  gemini_configured: boolean;
}

export interface IngestResponse {
  status: "ok";
  files_discovered: number;
  files_added: number;
  files_updated: number;
  files_unchanged: number;
  files_deleted: number;
  total_chunks_indexed: number;
  duration_ms: number;
}
