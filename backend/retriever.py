"""Query understanding, metadata-filtered ChromaDB + BM25 hybrid retrieval, and debug tracing."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
import json
import logging
import math
import re

from backend.config import Settings, get_settings
from backend.embeddings import TextEmbedder
from backend.ingest import KnowledgeIndexer
from backend.prompts import PromptChunk, format_retrieved_context
from backend.schemas import ChatMessage, DebugChunkScore, SourceReference
from backend.utils import estimate_tokens

logger = logging.getLogger("akshat_ai.retriever")

_TOKEN_PATTERN = re.compile(r"[a-z0-9][a-z0-9_+.#-]*")
_WORD_PATTERN = re.compile(r"[a-zA-Z]+")

# Canonical project detectors (checked before retrieval for precise metadata scoping).
_PROJECT_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "GeneGuard",
        re.compile(
            r"\b(?:gene\s*guard|geneguard|gale\s+encyclopedia|family\s+risk\s+engine)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "Radioactive",
        re.compile(
            r"\b(?:radioactive|fit\s*track|fittrack|personal\s+fitness\s+os|ft_live)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "SupplyGuard",
        re.compile(
            r"\b(?:supply\s*guard|supplyguard|supply\s+chain|ripple\s+risk|freight\s+cost|delivery\s+delays?)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "RAG Portfolio AI",
        re.compile(
            r"\b(?:portfolio\.?ai|akshat\s+ai|rag\s+portfolio)\b",
            re.IGNORECASE,
        ),
    ),
)

_ALL_FLAGSHIP_PROJECTS: tuple[str, ...] = (
    "Radioactive",
    "GeneGuard",
    "SupplyGuard",
    "RAG Portfolio AI",
)

_ALL_PROJECTS_PATTERN = re.compile(
    r"\b(?:flagship\s+projects?|all\s+(?:my\s+|your\s+)?projects?|"
    r"what\s+projects?\s+(?:have|did|do)\s+(?:i|you)|"
    r"(?:explain|list|summarize|describe|tell\s+me\s+about)\s+(?:my\s+|your\s+|all\s+)?projects?)\b",
    re.IGNORECASE,
)

_COMPREHENSIVE_SUMMARY_PATTERN = re.compile(
    r"\b(?:complete\s+summary|comprehensive\s+overview|profile\s+summary)\b",
    re.IGNORECASE,
)

_SKILLS_PATTERN = re.compile(
    r"\b(?:skill\s*set|technical\s+skills?|programming\s+languages?|tech\s*stack|"
    r"frameworks?|libraries|ai/ml\s+(?:skills?|stack|tools?|frameworks?)|"
    r"technologies(?:\s+do\s+(?:i|you)\s+use)?)\b",
    re.IGNORECASE,
)

_EXPERIENCE_PATTERN = re.compile(
    r"\b(?:experience|hackathons?|freelance|internships?|intern)\b",
    re.IGNORECASE,
)

_EDUCATION_PATTERN = re.compile(
    r"\b(?:education|college|university|degree|b\.?tech|sanjivani|graduation|cgpa|gpa|coursework|studying)\b",
    re.IGNORECASE,
)

_CONTACT_PATTERN = re.compile(
    r"\b(?:contact|reach\s+(?:you|me|out)|connect\s+with|email|phone|github|linkedin|instagram)\b",
    re.IGNORECASE,
)

_ACHIEVEMENTS_OR_GAPS_PATTERN = re.compile(
    r"\b(?:achievements?|awards?|wins?|accomplishments?|not\s+in\s+(?:my|your)\s+knowledge\s+base|"
    r"missing\s+information|gaps?|unavailable)\b",
    re.IGNORECASE,
)

_PERSONAL_PATTERN = re.compile(
    r"\b(?:about\s+(?:yourself|me|akshat)|who\s+(?:is|are)\s+(?:you|akshat)|hobbies|outside\s+the\s+code|career\s+goals?)\b",
    re.IGNORECASE,
)

_FOLLOWUP_ANAPHORA = {
    "it",
    "its",
    "this",
    "that",
    "those",
    "these",
    "they",
    "them",
    "their",
    "there",
    "limitations",
    "limitation",
    "challenges",
    "architecture",
    "pipeline",
    "models",
    "model",
    "features",
    "stack",
    "more",
    "elaborate",
    "explain",
    "else",
}

_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "could", "did", "do",
    "does", "for", "from", "had", "has", "have", "he", "her", "him", "his", "how",
    "i", "in", "is", "it", "its", "many", "me", "much", "my", "of", "on", "or",
    "someone", "tell", "that", "the", "their", "them", "these", "they", "this",
    "those", "to", "was", "what", "when", "where", "which", "who", "why", "with",
    "you", "your", "yourself", "about", "something",
}

# Retrieval alias expansions (never alters user prompt sent to Gemini — retrieval only).
_ALIAS_RULES: tuple[tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(r"\b(?:fit\s*track|fittrack)\b", re.IGNORECASE),
        "Radioactive Personal Fitness OS workout nutrition habit MCP ft_live",
    ),
    (
        re.compile(r"\bradioactive\b", re.IGNORECASE),
        "FitTrack AI Personal Fitness OS Express Firestore Dexie MCP 41 tools ft_live",
    ),
    (
        re.compile(r"\bmcp\b", re.IGNORECASE),
        "Radioactive Model Context Protocol ChatGPT MCP server 41 tools SSE openapi",
    ),
    (
        re.compile(r"\b(?:gene\s*guard|geneguard)\b", re.IGNORECASE),
        "GeneGuard 2.0 Random Forest Cardiovascular Thyroid Metabolic Hypertension Hereditary Cancer Medical RAG Pinecone",
    ),
    (
        re.compile(r"\b(?:supply\s*guard|supplyguard)\b", re.IGNORECASE),
        "Supply Guard 2.0 LightGBM LGBMClassifier LGBMRegressor disruption delay freight shipping corridor ripple simulator",
    ),
    (
        re.compile(r"\bthree\s+(?:prediction\s+)?models\b", re.IGNORECASE),
        "Supply Guard Disruption Classifier LGBMClassifier Delay Prediction Freight Cost Prediction LGBMRegressor Joblib",
    ),
    (
        re.compile(r"\b(?:chromadb|chroma\s*db)\b", re.IGNORECASE),
        "RAG Portfolio AI Akshat AI Portfolio.AI ChromaDB gemini-embedding-001 Gemini embeddings vector store",
    ),
    (
        re.compile(r"\b(?:burger\s+lab)\b", re.IGNORECASE),
        "The Burger Lab creative frontend UI animations about",
    ),
    (
        re.compile(r"\bhackathons?\b", re.IGNORECASE),
        "7+ national-level hackathons 1 international hackathon rapid prototyping",
    ),
    (
        re.compile(r"\bfreelance\b", re.IGNORECASE),
        "project-based freelance web AI solutions frontend backend",
    ),
    (
        re.compile(r"\binternships?\b", re.IGNORECASE),
        "formal industry internship target roles active search",
    ),
    (
        re.compile(r"\b(?:contact|reach|connect|email|phone|github|linkedin|instagram)\b", re.IGNORECASE),
        "Connect Contact Email Phone GitHub LinkedIn Instagram",
    ),
    (
        re.compile(r"\b(?:not\s+in\s+(?:my|your)\s+knowledge\s+base|missing\s+information|gaps?)\b", re.IGNORECASE),
        "Information Not Documented Gaps CGPA missing details recruiter_questions achievements",
    ),
)

_PRONOUN_SUBS = (
    (re.compile(r"\bhis\b", re.IGNORECASE), "my"),
    (re.compile(r"\b(?:he|him)\b", re.IGNORECASE), "I"),
)


def _normalize_token(token: str) -> str:
    """Apply lightweight stemming for lexical BM25 matching."""
    tok = token.lower().strip("._-")
    if len(tok) > 4 and tok.endswith("ies"):
        return tok[:-3] + "y"
    if len(tok) > 4 and tok.endswith("es") and not tok.endswith(("ses", "xes")):
        return tok[:-2]
    if len(tok) > 3 and tok.endswith("s") and not tok.endswith(("ss", "us", "is")):
        return tok[:-1]
    return tok


def _tokenize_for_bm25(text: str, remove_stopwords: bool = True) -> list[str]:
    """Extract normalized lexical tokens suitable for BM25 and overlap checks."""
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


def _token_jaccard(text_a: str, text_b: str) -> float:
    """Compute token Jaccard similarity to eliminate near-duplicate chunks."""
    set_a = set(_tokenize_for_bm25(text_a))
    set_b = set(_tokenize_for_bm25(text_b))
    if not set_a or not set_b:
        return 0.0
    return len(set_a & set_b) / len(set_a | set_b)


@dataclass(frozen=True)
class QueryPlan:
    """Structured interpretation of the visitor query and active conversation focus."""

    raw_query: str
    effective_query: str
    rewritten_query: str | None
    intent: str
    target_projects: tuple[str, ...]
    target_categories: tuple[str, ...]
    alias_expansion: str | None
    is_summary: bool
    followup_resolved: bool


@dataclass(frozen=True)
class RetrievedChunk:
    """Ranked chunk returned from hybrid retrieval."""

    chunk_id: str
    source_path: str
    document_name: str
    doc_title: str
    project: str
    category: str
    heading: str
    chunk_index: int
    content: str
    score: float
    vector_score: float = 0.0
    lexical_score: float = 0.0

    def to_prompt_chunk(self) -> PromptChunk:
        """Convert to XML prompt-formatting representation."""
        return PromptChunk(
            source_path=self.source_path,
            document_name=self.document_name,
            project=self.project,
            category=self.category,
            heading=self.heading,
            content=self.content,
            score=self.score,
        )

    def to_source_reference(self) -> SourceReference:
        """Convert to public source attribution without leaking internal DB IDs."""
        return SourceReference(
            document_name=self.document_name,
            filename=self.document_name,
            source_path=self.source_path,
            heading=self.heading,
            category=self.category,
            project=self.project,
            score=round(self.score, 4),
        )

    def to_debug_score(self) -> DebugChunkScore:
        """Convert internal score breakdown for development debug mode."""
        return DebugChunkScore(
            source_path=self.source_path,
            heading=self.heading,
            vector_score=round(self.vector_score, 4),
            lexical_score=round(self.lexical_score, 4),
            combined_score=round(self.score, 4),
        )


@dataclass(frozen=True)
class RetrievalResult:
    """Outcome of hybrid retrieval including telemetry for debugging."""

    chunks: list[RetrievedChunk]
    index_empty: bool
    query_used: str
    rewritten_query: str | None = None
    final_context: str = ""
    context_truncated: bool = False
    query_plan: QueryPlan | None = None


class KnowledgeRetriever:
    """Retrieves relevant portfolio chunks via query-aware metadata + cosine + BM25 search."""

    def __init__(
        self,
        settings: Settings | None = None,
        indexer: KnowledgeIndexer | None = None,
        embedder: TextEmbedder | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.indexer = indexer or KnowledgeIndexer(settings=self.settings, embedder=embedder)

    @staticmethod
    def _extract_projects(text: str) -> list[str]:
        """Extract canonical project names mentioned in a piece of text."""
        matched: list[str] = []
        for canonical, pattern in _PROJECT_PATTERNS:
            if pattern.search(text) and canonical not in matched:
                matched.append(canonical)
        return matched

    @staticmethod
    def _normalize_third_person(question: str) -> str:
        """Normalize third-person pronouns (he/his) gently for embedding alignment."""
        updated = question
        for pattern, replacement in _PRONOUN_SUBS:
            updated = pattern.sub(replacement, updated)
        return updated

    @staticmethod
    def _expand_aliases(question: str) -> str | None:
        """Append retrieval synonyms for known project aliases and technical concepts."""
        expansions: list[str] = []
        for pattern, extra_terms in _ALIAS_RULES:
            if pattern.search(question):
                expansions.append(extra_terms)
        if not expansions:
            return None
        return f"{question} {' '.join(expansions)}"

    @staticmethod
    def _is_comprehensive_summary_query(question: str) -> bool:
        """Detect broad profile-summary queries spanning 4+ portfolio domains."""
        lowered = question.lower()
        if _COMPREHENSIVE_SUMMARY_PATTERN.search(lowered):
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

    def analyze_query(
        self,
        question: str,
        history: list[ChatMessage] | None = None,
    ) -> QueryPlan:
        """Classify intent, target project/category filters, and follow-up references."""
        history_list = history or []
        normalized = self._normalize_third_person(question)
        is_summary = self._is_comprehensive_summary_query(question)

        explicit_projects = self._extract_projects(question)
        asks_mcp = bool(re.search(r"\bmcp\b", question, re.IGNORECASE))
        if asks_mcp and "Radioactive" not in explicit_projects and not explicit_projects:
            # MCP tool integration uniquely belongs to Radioactive when no other project is named.
            explicit_projects = ["Radioactive"]

        if is_summary:
            alias_exp = self._expand_aliases(normalized)
            return QueryPlan(
                raw_query=question,
                effective_query=normalized,
                rewritten_query=alias_exp or (normalized if normalized != question else None),
                intent="summary",
                target_projects=(),
                target_categories=(),
                alias_expansion=alias_exp,
                is_summary=True,
                followup_resolved=False,
            )

        if len(explicit_projects) == 1:
            proj = explicit_projects[0]
            alias_exp = self._expand_aliases(f"{proj} {normalized}")
            return QueryPlan(
                raw_query=question,
                effective_query=normalized,
                rewritten_query=alias_exp,
                intent="project_specific",
                target_projects=(proj,),
                target_categories=("projects",),
                alias_expansion=alias_exp,
                is_summary=False,
                followup_resolved=False,
            )

        if len(explicit_projects) >= 2 or _ALL_PROJECTS_PATTERN.search(question):
            return QueryPlan(
                raw_query=question,
                effective_query=normalized,
                rewritten_query=f"{normalized} Radioactive FitTrack GeneGuard SupplyGuard RAG Portfolio AI",
                intent="all_projects",
                target_projects=tuple(explicit_projects) if len(explicit_projects) >= 2 else _ALL_FLAGSHIP_PROJECTS,
                target_categories=("projects",),
                alias_expansion=self._expand_aliases(normalized),
                is_summary=False,
                followup_resolved=False,
            )

        # Explicit non-project portfolio domain intents (prevent stale history topic bleed).
        if _CONTACT_PATTERN.search(question):
            alias_exp = self._expand_aliases(normalized)
            return QueryPlan(
                raw_query=question,
                effective_query=normalized,
                rewritten_query=alias_exp,
                intent="contact",
                target_projects=(),
                target_categories=("personal", "faq"),
                alias_expansion=alias_exp,
                is_summary=False,
                followup_resolved=False,
            )

        if _EDUCATION_PATTERN.search(question):
            return QueryPlan(
                raw_query=question,
                effective_query=normalized,
                rewritten_query=None if normalized == question else normalized,
                intent="education",
                target_projects=(),
                target_categories=("personal", "achievements"),
                alias_expansion=None,
                is_summary=False,
                followup_resolved=False,
            )

        if _EXPERIENCE_PATTERN.search(question):
            alias_exp = self._expand_aliases(normalized)
            return QueryPlan(
                raw_query=question,
                effective_query=normalized,
                rewritten_query=alias_exp,
                intent="experience",
                target_projects=(),
                target_categories=("experience", "achievements", "faq"),
                alias_expansion=alias_exp,
                is_summary=False,
                followup_resolved=False,
            )

        if _SKILLS_PATTERN.search(question):
            ml_models_cross = bool(re.search(r"\bmodels?\b", question, re.IGNORECASE))
            target_cats = ("skills", "projects") if ml_models_cross else ("skills",)
            alias_exp = self._expand_aliases(normalized)
            return QueryPlan(
                raw_query=question,
                effective_query=normalized,
                rewritten_query=alias_exp,
                intent="skills",
                target_projects=(),
                target_categories=target_cats,
                alias_expansion=alias_exp,
                is_summary=False,
                followup_resolved=False,
            )

        if _ACHIEVEMENTS_OR_GAPS_PATTERN.search(question):
            alias_exp = self._expand_aliases(normalized)
            return QueryPlan(
                raw_query=question,
                effective_query=normalized,
                rewritten_query=alias_exp,
                intent="achievements",
                target_projects=(),
                target_categories=("achievements", "experience", "faq"),
                alias_expansion=alias_exp,
                is_summary=False,
                followup_resolved=False,
            )

        if _PERSONAL_PATTERN.search(question):
            return QueryPlan(
                raw_query=question,
                effective_query=normalized,
                rewritten_query=None if normalized == question else normalized,
                intent="personal",
                target_projects=(),
                target_categories=("personal",),
                alias_expansion=None,
                is_summary=False,
                followup_resolved=False,
            )

        # Follow-up reference detection (only when current question lacks a clear standalone entity).
        words = [w.lower() for w in _WORD_PATTERN.findall(question)]
        has_anaphora = any(w in _FOLLOWUP_ANAPHORA for w in words)
        if history_list and (has_anaphora or len(words) <= 6):
            # Look backward for the most recent active project topic in conversation history.
            recent_window = history_list[-6:]
            for msg in reversed(recent_window):
                prior_projects = self._extract_projects(msg.content)
                if len(prior_projects) == 1:
                    active_project = prior_projects[0]
                    expanded_q = f"{active_project} {normalized}"
                    alias_exp = self._expand_aliases(expanded_q) or expanded_q
                    return QueryPlan(
                        raw_query=question,
                        effective_query=expanded_q,
                        rewritten_query=alias_exp,
                        intent="project_specific",
                        target_projects=(active_project,),
                        target_categories=("projects",),
                        alias_expansion=alias_exp,
                        is_summary=False,
                        followup_resolved=True,
                    )
                elif len(prior_projects) >= 2:
                    break

            # Non-project anaphoric follow-up (e.g. "Did you win any?" after hackathon turn).
            if has_anaphora:
                recent_users = [m.content.strip() for m in history_list if m.role == "user"]
                if recent_users:
                    combined_q = f"{recent_users[-1]} {normalized}"
                    return QueryPlan(
                        raw_query=question,
                        effective_query=combined_q,
                        rewritten_query=combined_q,
                        intent="general",
                        target_projects=(),
                        target_categories=(),
                        alias_expansion=self._expand_aliases(combined_q),
                        is_summary=False,
                        followup_resolved=True,
                    )

        # General cross-cutting question (e.g. "Which project uses ChromaDB?", "What ML models did I use?", "What is the weather?").
        alias_exp = self._expand_aliases(normalized)
        return QueryPlan(
            raw_query=question,
            effective_query=normalized,
            rewritten_query=alias_exp or (normalized if normalized != question else None),
            intent="general",
            target_projects=(),
            target_categories=(),
            alias_expansion=alias_exp,
            is_summary=False,
            followup_resolved=False,
        )

    def _query_collection_vectors(
        self,
        query_text: str,
        n_results: int,
        where: dict | None = None,
    ) -> dict[str, tuple[str, dict, float]]:
        """Run a ChromaDB cosine similarity query with optional metadata filtering."""
        query_vector = self.indexer.embedder.embed_query(query_text)

        kwargs: dict = {
            "query_embeddings": [query_vector],
            "n_results": n_results,
            "include": ["documents", "metadatas", "distances"],
        }
        if where is not None:
            kwargs["where"] = where

        with self.indexer.lock:
            collection = self.indexer.get_collection()
            raw = collection.query(**kwargs)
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
        """Score candidate chunks using BM25 + query coverage + light heading bonus."""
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
        heading_token_sets: list[set[str]] = []
        doc_lengths: list[int] = []
        df: Counter[str] = Counter()

        for doc_text, meta in zip(all_docs, all_metas):
            meta_dict = meta or {}
            heading = str(meta_dict.get("heading", ""))
            source_path = str(meta_dict.get("source_path", ""))
            project = str(meta_dict.get("project", ""))
            heading_toks = _tokenize_for_bm25(f"{heading} {project} {source_path}")
            heading_token_sets.append(set(heading_toks))

            combined_text = f"{heading} {project} {source_path} {doc_text}"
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
        for chunk_id, tf, dl, head_set in zip(all_ids, corpus_tfs, doc_lengths, heading_token_sets):
            primary_bm25 = 0.0
            matched_primary = 0
            heading_hits = 0
            for term in primary_tokens:
                freq = tf.get(term, 0)
                if freq > 0:
                    matched_primary += 1
                    denom = freq + k1 * (1.0 - b + b * (dl / avg_dl))
                    primary_bm25 += idf(term) * ((freq * (k1 + 1.0)) / denom)
                    if term in head_set:
                        heading_hits += 1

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
            heading_bonus = 1.0 + 0.15 * min(3, heading_hits)
            raw_score = (
                primary_bm25 * heading_bonus * (0.45 + 0.55 * coverage)
            ) + (alias_bm25 * (0.35 + 0.65 * coverage if matched_primary > 0 else 0.45))
            normalized = raw_score / (raw_score + 2.5)
            scores[chunk_id] = min(1.0, max(0.0, normalized))

        return scores

    def _rank_candidates(
        self,
        *,
        plan: QueryPlan,
        all_ids: list[str],
        all_docs: list[str],
        all_metas: list[dict],
        where: dict | None,
        candidate_limit: int,
        threshold: float,
    ) -> list[RetrievedChunk]:
        """Execute vector + BM25 hybrid scoring over the scoped subset and rank chunks."""
        if not all_ids:
            return []

        n_vec = min(candidate_limit, len(all_ids))
        query_to_embed = (
            plan.alias_expansion
            if (plan.alias_expansion and plan.alias_expansion != plan.effective_query)
            else plan.effective_query
        )
        vector_hits = self._query_collection_vectors(
            query_to_embed, n_results=n_vec, where=where
        )

        bm25_scores = self._compute_bm25_scores(
            primary_query=plan.effective_query,
            alias_query=plan.alias_expansion,
            all_ids=all_ids,
            all_docs=all_docs,
            all_metas=all_metas,
        )

        # Slightly boost documents directly matching intended category or project metadata.
        is_gemini_embedder = "gemini-embedding" in str(
            getattr(self.indexer.embedder, "model_name", self.settings.embedding_model)
        ).lower()
        min_vec_gate = 0.55 if is_gemini_embedder else 0.20

        candidates: list[RetrievedChunk] = []
        for cid, doc_text, meta in zip(all_ids, all_docs, all_metas):
            meta_dict = meta or {}
            v_score = vector_hits[cid][2] if cid in vector_hits else 0.0
            l_score = bm25_scores.get(cid, 0.0)
            proj = str(meta_dict.get("project", "general"))
            cat = str(meta_dict.get("category", "general"))
            meta_bonus = 0.0
            if plan.target_projects and proj in plan.target_projects:
                meta_bonus += 0.06
            elif plan.target_categories and cat in plan.target_categories:
                meta_bonus += 0.04

            combined = min(1.0, (0.62 * v_score) + (0.38 * l_score) + meta_bonus)

            if plan.intent == "all_projects" or plan.is_summary:
                is_overview = "overview" in str(meta_dict.get("heading", "")).lower() or int(meta_dict.get("chunk_index", 9)) == 0
                score_with_boost = min(1.0, combined + (0.08 if is_overview else 0.0))
                if v_score >= 0.09 and score_with_boost >= min(threshold, 0.16):
                    candidates.append(
                        RetrievedChunk(
                            chunk_id=cid,
                            source_path=str(meta_dict.get("source_path", "unknown")),
                            document_name=str(meta_dict.get("document_name", "unknown")),
                            doc_title=str(meta_dict.get("doc_title", "")),
                            project=proj,
                            category=cat,
                            heading=str(meta_dict.get("heading", "")),
                            chunk_index=int(meta_dict.get("chunk_index", 0)),
                            content=doc_text,
                            score=score_with_boost,
                            vector_score=v_score,
                            lexical_score=l_score,
                        )
                    )
            elif combined >= threshold and v_score >= min_vec_gate:
                candidates.append(
                    RetrievedChunk(
                        chunk_id=cid,
                        source_path=str(meta_dict.get("source_path", "unknown")),
                        document_name=str(meta_dict.get("document_name", "unknown")),
                        doc_title=str(meta_dict.get("doc_title", "")),
                        project=proj,
                        category=cat,
                        heading=str(meta_dict.get("heading", "")),
                        chunk_index=int(meta_dict.get("chunk_index", 0)),
                        content=doc_text,
                        score=combined,
                        vector_score=v_score,
                        lexical_score=l_score,
                    )
                )

        candidates.sort(key=lambda item: item.score, reverse=True)
        return candidates

    def _pack_context_with_budget(
        self,
        chunks: list[RetrievedChunk],
        max_tokens: int | None = None,
    ) -> tuple[list[RetrievedChunk], str, bool]:
        """Pack deduplicated chunks in reading order respecting max_context_tokens."""
        if not chunks:
            return [], format_retrieved_context([]), False

        budget = max_tokens if max_tokens is not None else self.settings.max_context_tokens
        deduped: list[RetrievedChunk] = []
        for chunk in chunks:
            if any(_token_jaccard(chunk.content, kept.content) >= 0.80 for kept in deduped):
                continue
            deduped.append(chunk)

        # Preserve overall document ranking order, while sorting chunks inside the same doc cleanly.
        doc_first_rank: dict[str, int] = {}
        for pos, ch in enumerate(deduped):
            if ch.source_path not in doc_first_rank:
                doc_first_rank[ch.source_path] = pos
        ordered = sorted(
            deduped,
            key=lambda ch: (doc_first_rank[ch.source_path], ch.chunk_index),
        )

        packed: list[RetrievedChunk] = []
        used_tokens = 0
        truncated = False

        for chunk in ordered:
            chunk_tokens = estimate_tokens(chunk.content) + 28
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
        """Retrieve top relevant chunks with query routing, metadata filtering, and hybrid scoring."""
        if self.settings.auto_sync_on_query:
            self.indexer.sync_if_stale()

        history_list = history or []
        plan = self.analyze_query(question, history_list)

        k = (
            top_k
            if top_k is not None
            else (
                max(self.settings.top_k_results, 16)
                if plan.is_summary
                else (
                    max(self.settings.top_k_results, 8)
                    if plan.intent == "all_projects"
                    else self.settings.top_k_results
                )
            )
        )
        threshold = min_score if min_score is not None else self.settings.min_relevance_score
        context_budget = (
            max(self.settings.max_context_tokens, 5600)
            if (plan.is_summary or plan.intent == "all_projects")
            else self.settings.max_context_tokens
        )

        with self.indexer.lock:
            collection = self.indexer.get_collection()
            total_count = collection.count()
            if total_count == 0:
                return RetrievalResult(
                    chunks=[],
                    index_empty=True,
                    query_used=question,
                    rewritten_query=plan.rewritten_query,
                    final_context=format_retrieved_context([]),
                    context_truncated=False,
                    query_plan=plan,
                )

            # Build optional ChromaDB metadata filter ONLY when project/category classification is confident.
            where_filter: dict | None = None
            if plan.intent == "project_specific" and len(plan.target_projects) == 1:
                where_filter = {"project": plan.target_projects[0]}
            elif plan.intent == "all_projects":
                where_filter = {"category": "projects"}
            elif plan.target_categories and plan.intent in ("skills", "experience", "education", "contact", "achievements", "personal"):
                if len(plan.target_categories) == 1:
                    where_filter = {"category": plan.target_categories[0]}
                else:
                    where_filter = {"category": {"$in": list(plan.target_categories)}}

            scoped_records = (
                collection.get(where=where_filter, include=["documents", "metadatas"])
                if where_filter is not None
                else collection.get(include=["documents", "metadatas"])
            )
            scoped_ids = [str(cid) for cid in (scoped_records.get("ids") or [])]

            # Fall back cleanly to full collection if filter yields 0 records (e.g. minimal unit-test fixtures).
            if not scoped_ids and where_filter is not None:
                where_filter = None
                scoped_records = collection.get(include=["documents", "metadatas"])
                scoped_ids = [str(cid) for cid in (scoped_records.get("ids") or [])]

            scoped_docs = [str(d or "") for d in (scoped_records.get("documents") or [])]
            scoped_metas = [dict(m or {}) for m in (scoped_records.get("metadatas") or [])]
            candidate_limit = min(max(k * 4, 24), len(scoped_ids))

            candidates = self._rank_candidates(
                plan=plan,
                all_ids=scoped_ids,
                all_docs=scoped_docs,
                all_metas=scoped_metas,
                where=where_filter,
                candidate_limit=candidate_limit,
                threshold=threshold,
            )

            # If metadata filter produced zero relevant hits for an unexpected phrasing, try global fallback safely.
            if not candidates and where_filter is not None and plan.intent not in ("project_specific",):
                all_records = collection.get(include=["documents", "metadatas"])
                all_ids = [str(cid) for cid in (all_records.get("ids") or [])]
                candidates = self._rank_candidates(
                    plan=plan,
                    all_ids=all_ids,
                    all_docs=[str(d or "") for d in (all_records.get("documents") or [])],
                    all_metas=[dict(m or {}) for m in (all_records.get("metadatas") or [])],
                    where=None,
                    candidate_limit=min(max(k * 4, 24), len(all_ids)),
                    threshold=threshold,
                )

            # Relative score-gap pruning to keep unrelated low-scoring tail noise out of context & citations.
            if candidates and not plan.is_summary and plan.intent != "all_projects":
                top_score = candidates[0].score
                if top_score >= 0.55:
                    relative_floor = max(threshold, top_score * 0.72)
                    candidates = [c for c in candidates if c.score >= relative_floor]
                elif top_score >= 0.45:
                    relative_floor = max(threshold, top_score * 0.56)
                    candidates = [c for c in candidates if c.score >= relative_floor]

            selected: list[RetrievedChunk] = []
            if plan.intent == "all_projects":
                # Query per flagship project cleanly so every project contributes its overview & key stack.
                seen_ids: set[str] = set()
                project_counts: dict[str, int] = {}
                target_order = list(plan.target_projects)

                per_project_pools: dict[str, list[RetrievedChunk]] = {}
                for proj in target_order:
                    proj_pool = [c for c in candidates if c.project == proj]
                    if not proj_pool:
                        proj_records = collection.get(
                            where={"project": proj},
                            include=["documents", "metadatas"],
                        )
                        proj_ids = [str(cid) for cid in (proj_records.get("ids") or [])]
                        if proj_ids:
                            # Reuse the already-cached query embedding without making new API calls.
                            proj_hits = self._query_collection_vectors(
                                query_to_embed := (
                                    plan.alias_expansion
                                    if (plan.alias_expansion and plan.alias_expansion != plan.effective_query)
                                    else plan.effective_query
                                ),
                                n_results=min(8, len(proj_ids)),
                                where={"project": proj},
                            )
                            proj_pool = [
                                RetrievedChunk(
                                    chunk_id=cid,
                                    source_path=str((meta or {}).get("source_path", "unknown")),
                                    document_name=str((meta or {}).get("document_name", "unknown")),
                                    doc_title=str((meta or {}).get("doc_title", "")),
                                    project=str((meta or {}).get("project", proj)),
                                    category=str((meta or {}).get("category", "projects")),
                                    heading=str((meta or {}).get("heading", "")),
                                    chunk_index=int((meta or {}).get("chunk_index", 0)),
                                    content=doc_text,
                                    score=sim,
                                    vector_score=sim,
                                    lexical_score=0.0,
                                )
                                for cid, (doc_text, meta, sim) in proj_hits.items()
                            ]
                    # Prefer chunk_index == 0 / Overview chunk first within each project pool.
                    proj_pool.sort(
                        key=lambda ch: (
                            0 if (ch.chunk_index == 0 or "overview" in ch.heading.lower()) else 1,
                            -ch.score,
                        )
                    )
                    per_project_pools[proj] = proj_pool

                # Round 1: pick best overview chunk from every flagship project.
                for proj in target_order:
                    for chunk in per_project_pools.get(proj, []):
                        if chunk.chunk_id not in seen_ids:
                            selected.append(chunk)
                            seen_ids.add(chunk.chunk_id)
                            project_counts[proj] = 1
                            break
                # Round 2: pick one additional complementary chunk per flagship project up to k.
                for proj in target_order:
                    if len(selected) >= k:
                        break
                    for chunk in per_project_pools.get(proj, []):
                        if chunk.chunk_id not in seen_ids and project_counts.get(proj, 0) < 2:
                            selected.append(chunk)
                            seen_ids.add(chunk.chunk_id)
                            project_counts[proj] = project_counts.get(proj, 0) + 1
                            break
            elif plan.is_summary or plan.intent in ("skills", "experience"):
                seen_ids = set()
                doc_counts: dict[str, int] = {}
                # Prefer core implemented/first-section chunks cleanly on round 1 across each distinct file.
                prioritized_candidates = sorted(
                    candidates,
                    key=lambda ch: (
                        1 if "exploring" in ch.heading.lower() else 0,
                        -ch.score,
                    ),
                )
                for chunk in prioritized_candidates:
                    if chunk.source_path not in doc_counts:
                        selected.append(chunk)
                        seen_ids.add(chunk.chunk_id)
                        doc_counts[chunk.source_path] = 1
                    if len(selected) >= k:
                        break
                for chunk in candidates:
                    if len(selected) >= k:
                        break
                    if chunk.chunk_id not in seen_ids and doc_counts.get(chunk.source_path, 0) < 2:
                        selected.append(chunk)
                        seen_ids.add(chunk.chunk_id)
                        doc_counts[chunk.source_path] = doc_counts.get(chunk.source_path, 0) + 1
            else:
                max_per_doc = k if plan.intent == "project_specific" else 3
                overflow: list[RetrievedChunk] = []
                doc_counts = {}
                for chunk in candidates:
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

        logger.debug(
            "Retrieval intent=%s target_projects=%s target_cats=%s chunks=%d",
            plan.intent,
            plan.target_projects,
            plan.target_categories,
            len(packed_chunks),
        )

        return RetrievalResult(
            chunks=packed_chunks,
            index_empty=False,
            query_used=plan.rewritten_query or plan.effective_query,
            rewritten_query=plan.rewritten_query,
            final_context=final_context,
            context_truncated=context_truncated,
            query_plan=plan,
        )


def main() -> None:
    """CLI debug helper to inspect retrieval scores, query plan, and final LLM context."""
    parser = argparse.ArgumentParser(description="Debug hybrid RAG retrieval.")
    parser.add_argument("--query", required=True, help="Visitor question to inspect.")
    parser.add_argument("--top-k", type=int, default=None, help="Override top-k.")
    args = parser.parse_args()

    retriever = KnowledgeRetriever()
    result = retriever.retrieve(args.query, top_k=args.top_k)
    payload = {
        "user_query": args.query,
        "intent": result.query_plan.intent if result.query_plan else None,
        "target_projects": list(result.query_plan.target_projects) if result.query_plan else [],
        "target_categories": list(result.query_plan.target_categories) if result.query_plan else [],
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
