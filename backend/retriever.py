"""Hybrid semantic + BM25 retrieval, alias expansion, and debug tracing."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
import json
import math
import re

from backend.config import Settings, get_settings
from backend.ingest import KnowledgeIndexer, TextEmbedder
from backend.prompts import PromptChunk, format_retrieved_context
from backend.schemas import ChatMessage, DebugChunkScore, SourceReference
from backend.utils import estimate_tokens

_FOLLOWUP_TOKENS = {
    "it",
    "its",
    "this",
    "that",
    "those",
    "these",
    "they",
    "their",
    "them",
    "he",
    "his",
    "him",
    "same",
    "more",
    "else",
    "details",
    "elaborate",
    "explain",
    "above",
}

_STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "can",
    "could",
    "did",
    "do",
    "does",
    "for",
    "from",
    "had",
    "has",
    "have",
    "he",
    "her",
    "him",
    "his",
    "how",
    "i",
    "in",
    "is",
    "it",
    "its",
    "many",
    "me",
    "much",
    "my",
    "of",
    "on",
    "or",
    "someone",
    "tell",
    "that",
    "the",
    "their",
    "them",
    "these",
    "they",
    "this",
    "those",
    "to",
    "was",
    "what",
    "when",
    "where",
    "which",
    "who",
    "why",
    "with",
    "you",
    "your",
    "yourself",
}

_TOKEN_PATTERN = re.compile(r"[a-z0-9][a-z0-9_+.#-]*")
_WORD_PATTERN = re.compile(r"[a-zA-Z]+")

# Declarative domain alias/synonym expansions (retrieval query enrichment only).
_ALIAS_RULES: tuple[tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(r"\b(?:fit\s*track|fittrack)\b", re.IGNORECASE),
        "Radioactive Personal Fitness OS workout nutrition habit MCP",
    ),
    (
        re.compile(r"\bradioactive\b", re.IGNORECASE),
        "FitTrack AI Personal Fitness OS workout nutrition habit MCP Firebase Dexie",
    ),
    (
        re.compile(r"\b(?:gene\s*guard|geneguard)\b", re.IGNORECASE),
        "GeneGuard 2.0 genetic risk healthcare Random Forest Medical RAG Pinecone",
    ),
    (
        re.compile(r"\b(?:supply\s*guard|supplyguard)\b", re.IGNORECASE),
        "Supply Guard 2.0 supply chain risk intelligence LightGBM shipping corridor",
    ),
    (
        re.compile(r"\bhackathons?\b", re.IGNORECASE),
        "hackathon participant national-level international rapid prototyping",
    ),
    (
        re.compile(r"\bfreelance\b", re.IGNORECASE),
        "freelance developer project-based web AI solutions frontend backend",
    ),
    (
        re.compile(r"\b(?:contact|reach|connect|email|phone|github|linkedin|instagram|social)\b", re.IGNORECASE),
        "Connect With Me Contact Information GitHub LinkedIn Instagram Email Phone",
    ),
    (
        re.compile(r"\b(?:frameworks?|libraries|ai/ml|ml|technologies|tech\s*stack)\b", re.IGNORECASE),
        "Python Scikit-learn TensorFlow Keras LightGBM Random Forest Extra Trees LangChain Pinecone Hugging Face Pandas NumPy",
    ),
    (
        re.compile(r"\b(?:rag|retrieval)\b", re.IGNORECASE),
        "Retrieval-Augmented Generation Medical RAG embeddings Pinecone all-MiniLM-L6-v2 LangChain vector",
    ),
    (
        re.compile(r"\bbackend\b", re.IGNORECASE),
        "Python FastAPI Flask Node.js Express REST API Firebase Firestore",
    ),
    (
        re.compile(r"\b(?:strongest|best|favorite|favourite|impressive|technically\s+interesting)\b", re.IGNORECASE),
        "GeneGuard 2.0 Radioactive FitTrack Supply Guard 2.0 architecture technical challenges MCP LightGBM RAG",
    ),
    (
        re.compile(r"\binternships?\b", re.IGNORECASE),
        "formal internship opportunities industry experience",
    ),
)

_PRONOUN_SUBS = (
    (re.compile(r"\bhis\b", re.IGNORECASE), "my"),
    (re.compile(r"\b(?:he|him)\b", re.IGNORECASE), "I"),
)


def _normalize_token(token: str) -> str:
    """Apply lightweight suffix normalization for lexical matching."""
    tok = token.lower().strip("._-")
    if len(tok) > 4 and tok.endswith("ies"):
        return tok[:-3] + "y"
    if len(tok) > 4 and tok.endswith("es") and not tok.endswith(("ses", "xes")):
        return tok[:-2]
    if len(tok) > 3 and tok.endswith("s") and not tok.endswith(("ss", "us", "is")):
        return tok[:-1]
    return tok


def _tokenize_for_bm25(text: str, remove_stopwords: bool = True) -> list[str]:
    """Extract normalized lexical tokens suitable for BM25 scoring."""
    raw_tokens = _TOKEN_PATTERN.findall(text.lower())
    tokens: list[str] = []
    for raw in raw_tokens:
        norm = _normalize_token(raw)
        if not norm:
            continue
        if remove_stopwords and norm in _STOPWORDS:
            continue
        tokens.append(norm)
    return tokens


@dataclass(frozen=True)
class RetrievedChunk:
    """Ranked chunk returned from hybrid retrieval."""

    chunk_id: str
    source_path: str
    document_name: str
    doc_title: str
    heading: str
    content: str
    score: float
    vector_score: float = 0.0
    lexical_score: float = 0.0

    def to_prompt_chunk(self) -> PromptChunk:
        """Convert to prompt-formatting representation."""
        return PromptChunk(
            source_path=self.source_path,
            document_name=self.document_name,
            heading=self.heading,
            content=self.content,
            score=self.score,
        )

    def to_source_reference(self) -> SourceReference:
        """Convert to public API attribution schema."""
        return SourceReference(
            document_name=self.document_name,
            source_path=self.source_path,
            heading=self.heading,
            score=round(self.score, 4),
            chunk_id=self.chunk_id,
        )

    def to_debug_score(self) -> DebugChunkScore:
        """Convert score breakdown to debug schema."""
        return DebugChunkScore(
            source_path=self.source_path,
            heading=self.heading,
            vector_score=round(self.vector_score, 4),
            lexical_score=round(self.lexical_score, 4),
            combined_score=round(self.score, 4),
        )


@dataclass(frozen=True)
class RetrievalResult:
    """Outcome of hybrid retrieval including debug telemetry."""

    chunks: list[RetrievedChunk]
    index_empty: bool
    query_used: str
    rewritten_query: str | None = None
    final_context: str = ""
    context_truncated: bool = False


class KnowledgeRetriever:
    """Retrieves relevant portfolio chunks via hybrid cosine + BM25 scoring."""

    def __init__(
        self,
        settings: Settings | None = None,
        indexer: KnowledgeIndexer | None = None,
        embedder: TextEmbedder | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.indexer = indexer or KnowledgeIndexer(settings=self.settings, embedder=embedder)

    @staticmethod
    def _needs_context_expansion(question: str, history: list[ChatMessage]) -> bool:
        """Detect follow-up questions that likely rely on prior conversation turns."""
        user_turns = [msg for msg in history if msg.role == "user"]
        if not user_turns:
            return False

        words = [w.lower() for w in _WORD_PATTERN.findall(question)]
        if len(words) <= 6:
            return True
        return any(word in _FOLLOWUP_TOKENS for word in words)

    @staticmethod
    def _build_followup_query(question: str, history: list[ChatMessage]) -> str:
        """Combine recent user turn(s) with the follow-up question for lookup."""
        recent_user_turns = [msg.content.strip() for msg in history if msg.role == "user"][-2:]
        if not recent_user_turns:
            return question
        context_prefix = " | ".join(recent_user_turns)
        return f"{context_prefix} | {question}"

    @staticmethod
    def _expand_aliases(question: str) -> str | None:
        """Append domain alias terms when query mentions known project/topic concepts."""
        expansions: list[str] = []
        for pattern, extra_terms in _ALIAS_RULES:
            if pattern.search(question):
                expansions.append(extra_terms)
        if not expansions:
            return None
        return f"{question} {' '.join(expansions)}"

    @staticmethod
    def _normalize_third_person(question: str) -> str:
        """Translate third-person visitor pronouns (he/his) gently toward portfolio phrasing."""
        updated = question
        for pattern, replacement in _PRONOUN_SUBS:
            updated = pattern.sub(replacement, updated)
        return updated

    def _query_collection_vectors(
        self,
        query_text: str,
        n_results: int,
    ) -> dict[str, tuple[str, dict, float]]:
        """Run a vector query against ChromaDB and return chunk_id -> (doc, meta, cosine)."""
        collection = self.indexer.get_collection()
        query_vector = self.indexer.embedder.embed_query(query_text)

        raw = collection.query(
            query_embeddings=[query_vector],
            n_results=n_results,
            include=["documents", "metadatas", "distances"],
        )

        ids_list = (raw.get("ids") or [[]])[0]
        docs_list = (raw.get("documents") or [[]])[0]
        metas_list = (raw.get("metadatas") or [[]])[0]
        distances_list = (raw.get("distances") or [[]])[0]

        hits: dict[str, tuple[str, dict, float]] = {}
        for chunk_id, doc_text, meta, distance in zip(
            ids_list, docs_list, metas_list, distances_list
        ):
            similarity = max(0.0, min(1.0, 1.0 - float(distance)))
            hits[str(chunk_id)] = (str(doc_text or ""), dict(meta or {}), similarity)
        return hits

    @staticmethod
    def _compute_bm25_scores(
        primary_query: str,
        alias_query: str | None,
        all_ids: list[str],
        all_docs: list[str],
        all_metas: list[dict],
    ) -> dict[str, float]:
        """Score every indexed chunk using BM25 + original query term coverage."""
        if not all_ids:
            return {}

        primary_tokens = list(dict.fromkeys(_tokenize_for_bm25(primary_query)))
        if not primary_tokens:
            return {}

        alias_tokens_only: list[str] = []
        if alias_query:
            primary_set = set(primary_tokens)
            for tok in _tokenize_for_bm25(alias_query):
                if tok not in primary_set and tok not in alias_tokens_only:
                    alias_tokens_only.append(tok)

        corpus_tfs: list[Counter[str]] = []
        doc_lengths: list[int] = []
        df: Counter[str] = Counter()

        for doc_text, meta in zip(all_docs, all_metas):
            heading = str((meta or {}).get("heading", ""))
            source_path = str((meta or {}).get("source_path", ""))
            # Weight heading & filename tokens lightly extra by repeating once.
            combined_text = f"{heading} {source_path} {doc_text}"
            toks = _tokenize_for_bm25(combined_text)
            tf = Counter(toks)
            corpus_tfs.append(tf)
            doc_lengths.append(max(1, len(toks)))
            for unique_tok in tf.keys():
                df[unique_tok] += 1

        num_docs = len(corpus_tfs)
        avg_dl = sum(doc_lengths) / max(1, num_docs)
        k1 = 1.4
        b = 0.65

        def idf(term: str) -> float:
            freq = df.get(term, 0)
            return math.log(1.0 + (num_docs - freq + 0.5) / (freq + 0.5))

        scores: dict[str, float] = {}
        for chunk_id, tf, dl in zip(all_ids, corpus_tfs, doc_lengths):
            primary_bm25 = 0.0
            matched_primary = 0
            for term in primary_tokens:
                freq = tf.get(term, 0)
                if freq > 0:
                    matched_primary += 1
                    denom = freq + k1 * (1.0 - b + b * (dl / avg_dl))
                    primary_bm25 += idf(term) * ((freq * (k1 + 1.0)) / denom)

            alias_bm25 = 0.0
            for term in alias_tokens_only:
                freq = tf.get(term, 0)
                if freq > 0:
                    denom = freq + k1 * (1.0 - b + b * (dl / avg_dl))
                    alias_bm25 += 0.35 * idf(term) * ((freq * (k1 + 1.0)) / denom)

            if matched_primary == 0 and alias_bm25 == 0.0:
                scores[chunk_id] = 0.0
                continue

            coverage = matched_primary / len(primary_tokens)
            # Require primary query coverage or strong multi-term alias alignment.
            raw_score = (primary_bm25 * (0.45 + 0.55 * coverage)) + (
                alias_bm25 * (0.35 + 0.65 * coverage if matched_primary > 0 else 0.45)
            )
            normalized = raw_score / (raw_score + 2.6)
            scores[chunk_id] = min(1.0, max(0.0, normalized))

        return scores

    @staticmethod
    def _is_comprehensive_summary_query(question: str) -> bool:
        """Detect broad profile-summary queries spanning 4+ portfolio domains."""
        lowered = question.lower()
        if "complete summary" in lowered or "comprehensive overview" in lowered or "profile summary" in lowered:
            return True
        topic_markers = (
            ("background", "about", "introduction"),
            ("education", "college", "degree", "university"),
            ("skill", "technologies", "languages"),
            ("project", "architecture"),
            ("experience", "hackathon", "freelance"),
            ("career", "goal", "interest"),
            ("contact", "connect", "reach"),
        )
        matched_topics = sum(
            1 for group in topic_markers if any(word in lowered for word in group)
        )
        return matched_topics >= 4

    def _pack_context_with_budget(
        self,
        chunks: list[RetrievedChunk],
        max_tokens: int | None = None,
    ) -> tuple[list[RetrievedChunk], str, bool]:
        """Pack top chunks into <retrieved_context> respecting max_context_tokens."""
        if not chunks:
            return [], format_retrieved_context([]), False

        budget = max_tokens if max_tokens is not None else self.settings.max_context_tokens
        packed: list[RetrievedChunk] = []
        used_tokens = 0
        truncated = False

        for chunk in chunks:
            chunk_tokens = estimate_tokens(chunk.content) + 25
            if packed and used_tokens + chunk_tokens > budget:
                truncated = True
                break
            packed.append(chunk)
            used_tokens += chunk_tokens

        formatted = format_retrieved_context([c.to_prompt_chunk() for c in packed])
        return packed, formatted, truncated

    def retrieve(
        self,
        question: str,
        history: list[ChatMessage] | None = None,
        top_k: int | None = None,
        min_score: float | None = None,
    ) -> RetrievalResult:
        """Retrieve top relevant chunks via hybrid semantic + lexical scoring."""
        if self.settings.auto_sync_on_query:
            self.indexer.sync_if_stale()

        history_list = history or []
        is_summary = self._is_comprehensive_summary_query(question)
        k = top_k if top_k is not None else (max(self.settings.top_k_results, 12) if is_summary else self.settings.top_k_results)
        threshold = (
            min_score if min_score is not None else self.settings.min_relevance_score
        )
        context_budget = max(self.settings.max_context_tokens, 4200) if is_summary else self.settings.max_context_tokens
        max_per_doc = 2 if (is_summary or "projects" in question.lower()) else 3

        collection = self.indexer.get_collection()
        total_count = collection.count()
        if total_count == 0:
            return RetrievalResult(
                chunks=[],
                index_empty=True,
                query_used=question,
                rewritten_query=None,
                final_context=format_retrieved_context([]),
                context_truncated=False,
            )

        candidate_limit = min(max(k * 4, 24), total_count)

        # Build clean rewritten query variants without stuffing owner name noise.
        normalized_q = self._normalize_third_person(question)
        alias_expanded = self._expand_aliases(normalized_q)
        is_followup = self._needs_context_expansion(question, history_list)
        followup_query = (
            self._build_followup_query(normalized_q, history_list)
            if is_followup
            else None
        )

        rewritten_parts: list[str] = []
        if alias_expanded:
            rewritten_parts.append(alias_expanded)
        elif normalized_q != question:
            rewritten_parts.append(normalized_q)
        if followup_query:
            rewritten_parts.append(followup_query)
        rewritten_query = " || ".join(rewritten_parts) if rewritten_parts else None

        # 1. Dense semantic search across raw question + optional rewritten variants.
        vector_hits = self._query_collection_vectors(question, n_results=candidate_limit)
        for variant in (alias_expanded, followup_query):
            if variant and variant != question:
                variant_hits = self._query_collection_vectors(
                    variant, n_results=candidate_limit
                )
                for cid, (doc_text, meta, sim) in variant_hits.items():
                    existing = vector_hits.get(cid)
                    if existing is None or sim > existing[2]:
                        vector_hits[cid] = (doc_text, meta, sim)

        # 2. BM25 lexical scoring across all indexed chunks in collection.
        all_records = collection.get(include=["documents", "metadatas"])
        all_ids: list[str] = [str(cid) for cid in (all_records.get("ids") or [])]
        all_docs: list[str] = [str(d or "") for d in (all_records.get("documents") or [])]
        all_metas: list[dict] = [dict(m or {}) for m in (all_records.get("metadatas") or [])]

        bm25_primary = followup_query or normalized_q
        bm25_scores = self._compute_bm25_scores(
            primary_query=bm25_primary,
            alias_query=alias_expanded,
            all_ids=all_ids,
            all_docs=all_docs,
            all_metas=all_metas,
        )

        # 3. Combine dense semantic and lexical BM25 scores cleanly.
        doc_lookup: dict[str, tuple[str, dict]] = {
            cid: (doc_text, meta)
            for cid, doc_text, meta in zip(all_ids, all_docs, all_metas)
        }
        candidates: list[RetrievedChunk] = []
        for cid, (doc_text, meta) in doc_lookup.items():
            v_score = vector_hits[cid][2] if cid in vector_hits else 0.0
            l_score = bm25_scores.get(cid, 0.0)
            combined = min(1.0, (0.62 * v_score) + (0.38 * l_score))

            if combined >= threshold and v_score >= 0.09 and (v_score >= 0.16 or l_score >= 0.42):
                candidates.append(
                    RetrievedChunk(
                        chunk_id=cid,
                        source_path=str(meta.get("source_path", "unknown")),
                        document_name=str(meta.get("document_name", "unknown")),
                        doc_title=str(meta.get("doc_title", "")),
                        heading=str(meta.get("heading", "")),
                        content=doc_text,
                        score=combined,
                        vector_score=v_score,
                        lexical_score=l_score,
                    )
                )

        candidates.sort(key=lambda item: item.score, reverse=True)

        # 4. Select top-k with balanced per-document cap (up to 3 per doc first)
        # so multi-section docs (e.g. EXPERIENCE.MD, RADIOACTIVE.MD) keep all matching sections
        # while still leaving room for complementary sources.
        selected: list[RetrievedChunk] = []
        overflow: list[RetrievedChunk] = []
        doc_counts: dict[str, int] = {}

        if is_summary:
            # Ensure every matching portfolio file contributes at least 1 top chunk first.
            seen_ids: set[str] = set()
            for chunk in candidates:
                if chunk.source_path not in doc_counts:
                    selected.append(chunk)
                    seen_ids.add(chunk.chunk_id)
                    doc_counts[chunk.source_path] = 1
                if len(selected) >= k:
                    break
            remaining = [c for c in candidates if c.chunk_id not in seen_ids]
        else:
            remaining = candidates

        for chunk in remaining:
            count = doc_counts.get(chunk.source_path, 0)
            if count < max_per_doc:
                selected.append(chunk)
                doc_counts[chunk.source_path] = count + 1
            else:
                overflow.append(chunk)
            if len(selected) >= k:
                break

        if len(selected) < k and overflow:
            selected.extend(overflow[: k - len(selected)])

        packed_chunks, final_context, context_truncated = self._pack_context_with_budget(
            selected[:k],
            max_tokens=context_budget,
        )

        return RetrievalResult(
            chunks=packed_chunks,
            index_empty=False,
            query_used=rewritten_query or question,
            rewritten_query=rewritten_query,
            final_context=final_context,
            context_truncated=context_truncated,
        )


def main() -> None:
    """CLI debug helper to inspect retrieval scores and final LLM context."""
    parser = argparse.ArgumentParser(description="Debug hybrid RAG retrieval.")
    parser.add_argument("--query", required=True, help="Visitor question to inspect.")
    parser.add_argument("--top-k", type=int, default=None, help="Override top-k.")
    args = parser.parse_args()

    retriever = KnowledgeRetriever()
    result = retriever.retrieve(args.query, top_k=args.top_k)
    payload = {
        "user_query": args.query,
        "rewritten_query": result.rewritten_query,
        "index_empty": result.index_empty,
        "chunks_retrieved": len(result.chunks),
        "context_truncated": result.context_truncated,
        "chunks": [c.to_debug_score().model_dump() for c in result.chunks],
        "final_context_preview": result.final_context[:800],
    }
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
