"""
Keyword Extraction for Story Clustering.

Hybrid approach combining:
1. Entity extraction (Phase 1): Extract top entities from cluster articles
2. Centroid projection (Phase 2): Project cluster centroid to vocabulary space

Based on Statistical Analysis findings:
- Entities capture concrete actors (who/what/where)
- Centroid projection captures semantic themes (abstract concepts)
- Combined approach provides balanced topic representation

Target: 7 keywords per cluster (3-5 entities + 2-5 semantic terms)
"""

import os

import numpy as np

from taranis_base_bot.log import logger
from story_clustering.online_clustering import MicroCluster

try:
    from story_clustering.embeddings import EmbeddingService
except ImportError:
    EmbeddingService = None  # API-first mode: no local models


# Default vocabulary: domain-specific geopolitical and news terms
# Excludes generic stopwords ("report", "says", "according")
DEFAULT_VOCABULARY = [
    # Geopolitical concepts
    "conflict", "diplomacy", "alliance", "sanctions", "treaty", "agreement",
    "military", "defense", "security", "intelligence", "strategy", "policy",
    "war", "peace", "negotiation", "ceasefire", "truce", "escalation",
    "invasion", "occupation", "annexation", "sovereignty", "territory",

    # Political concepts
    "election", "government", "parliament", "president", "minister", "legislation",
    "democracy", "authoritarian", "regime", "opposition", "coalition", "reform",
    "protest", "demonstration", "uprising", "revolution", "coup", "crisis",

    # Economic concepts
    "economy", "trade", "tariff", "embargo", "investment", "market", "currency",
    "inflation", "recession", "growth", "finance", "banking", "energy", "oil",

    # Social concepts
    "human rights", "refugee", "migration", "asylum", "displacement", "humanitarian",
    "terrorism", "extremism", "radicalization", "violence", "attack", "incident",

    # International relations
    "bilateral", "multilateral", "summit", "meeting", "conference", "dialogue",
    "cooperation", "partnership", "tension", "dispute", "rivalry", "competition",

    # Technology & information
    "cyberattack", "hacking", "disinformation", "propaganda", "surveillance",
    "technology", "weapon", "nuclear", "missile", "drone", "cyber",

    # Legal concepts
    "lawsuit", "court", "judge", "verdict", "trial", "investigation", "indictment",
    "law", "regulation", "compliance", "violation", "penalty", "justice",
]

# Stopwords to filter from vocabulary matches
STOPWORDS = {
    "report", "says", "said", "according", "news", "article", "story", "item",
    "update", "breaking", "latest", "today", "yesterday", "new", "recent",
    "sources", "officials", "spokesman", "statement", "announced", "confirmed",
}

# Configuration
TOP_ENTITY_COUNT = int(os.getenv("KEYWORD_TOP_ENTITIES", "5"))
TOP_VOCAB_COUNT = int(os.getenv("KEYWORD_TOP_VOCAB", "5"))
MAX_KEYWORDS = int(os.getenv("KEYWORD_MAX_TOTAL", "7"))


class KeywordExtractor:
    """
    Extract topic keywords from story clusters using hybrid approach.

    Combines entity-based keywords (concrete actors) with semantic
    keywords (abstract concepts) via centroid projection.
    """

    def __init__(
        self,
        vocabulary: list[str] | None = None,
        top_entity_count: int = TOP_ENTITY_COUNT,
        top_vocab_count: int = TOP_VOCAB_COUNT,
        max_keywords: int = MAX_KEYWORDS
    ):
        """
        Initialize keyword extractor.

        Args:
            vocabulary: List of candidate terms for semantic keywords
            top_entity_count: Number of top entities to extract
            top_vocab_count: Number of top vocabulary terms to extract
            max_keywords: Maximum total keywords to return
        """
        self.vocabulary = DEFAULT_VOCABULARY if vocabulary is None else vocabulary
        self.top_entity_count = top_entity_count
        self.top_vocab_count = top_vocab_count
        self.max_keywords = max_keywords

        # Initialize embedding service (requires sentence_transformers)
        if EmbeddingService is None:
            raise ImportError(
                "sentence_transformers is not installed. "
                "KeywordExtractor requires local BGE-M3 model. "
                "Install with: uv sync --extra local-models  "
                "(or set KEYWORD_EXTRACTION_ENABLED=false in api-first mode)"
            )
        self.embedding_service = EmbeddingService()

        # Pre-compute and cache vocabulary embeddings
        self._vocab_embeddings = None
        self._compute_vocabulary_embeddings()

        logger.info(
            f"KeywordExtractor initialized: vocabulary={len(self.vocabulary)} terms, "
            f"top_entities={top_entity_count}, top_vocab={top_vocab_count}, "
            f"max_keywords={max_keywords}"
        )

    def _compute_vocabulary_embeddings(self):
        """Pre-compute embeddings for vocabulary terms (cached)."""
        logger.info(f"Computing embeddings for {len(self.vocabulary)} vocabulary terms...")
        self._vocab_embeddings = self.embedding_service.embed_texts(
            self.vocabulary,
            batch_size=32  # Larger batch for vocabulary
        )
        logger.info("Vocabulary embeddings cached")

    def extract_keywords(
        self,
        cluster: MicroCluster,
        entity_frequency: dict[str, int] | None = None
    ) -> list[str]:
        """
        Extract keywords for a cluster using hybrid approach.

        Args:
            cluster: MicroCluster instance with centroid and entities
            entity_frequency: Optional dict of entity -> occurrence count
                            (for ranking entities by frequency)

        Returns:
            List of keyword strings (max_keywords length)
        """
        if cluster.article_count == 0:
            logger.debug(f"Cluster {cluster.id} has no articles, returning empty keywords")
            return []

        # Phase 1: Extract top entities
        entity_keywords = self._extract_entity_keywords(cluster, entity_frequency)

        # Phase 2: Project centroid to vocabulary
        vocab_keywords = self._extract_vocab_keywords(cluster)

        # Phase 3: Combine and deduplicate
        combined = self._combine_keywords(entity_keywords, vocab_keywords)

        logger.debug(
            f"Cluster {cluster.id} keywords: {len(combined)} total "
            f"({len(entity_keywords)} entities + {len(vocab_keywords)} vocab)"
        )

        return combined[:self.max_keywords]

    def _extract_entity_keywords(
        self,
        cluster: MicroCluster,
        entity_frequency: dict[str, int] | None = None
    ) -> list[str]:
        """
        Extract top entities from cluster.

        Args:
            cluster: MicroCluster with entities set
            entity_frequency: Optional frequency counts for ranking

        Returns:
            List of entity strings (top_entity_count length)
        """
        if not cluster.entities:
            return []

        # Sort entities by frequency if available, otherwise alphabetically
        if entity_frequency:
            sorted_entities = sorted(
                cluster.entities,
                key=lambda e: entity_frequency.get(e, 0),
                reverse=True
            )
        else:
            # No frequency data, sort alphabetically for determinism
            sorted_entities = sorted(cluster.entities)

        # Filter out stopwords
        filtered = [
            e for e in sorted_entities
            if e.lower() not in STOPWORDS
        ]

        return filtered[:self.top_entity_count]

    def _extract_vocab_keywords(self, cluster: MicroCluster) -> list[str]:
        """
        Project cluster centroid to vocabulary space.

        Args:
            cluster: MicroCluster with centroid embedding

        Returns:
            List of vocabulary terms (top_vocab_count length)
        """
        if not self.vocabulary or not np.any(cluster.centroid) or self._vocab_embeddings is None:
            return []

        # Compute cosine similarities to all vocabulary terms
        similarities = self._compute_vocab_similarities(cluster.centroid)

        # Get top-k vocabulary terms
        top_indices = np.argsort(similarities)[::-1][:self.top_vocab_count]

        vocab_keywords = [self.vocabulary[idx] for idx in top_indices]

        # Filter stopwords
        filtered = [
            kw for kw in vocab_keywords
            if kw.lower() not in STOPWORDS
        ]

        return filtered[:self.top_vocab_count]

    def _compute_vocab_similarities(self, centroid: np.ndarray) -> np.ndarray:
        """
        Compute cosine similarities between centroid and vocabulary embeddings.

        Args:
            centroid: Cluster centroid embedding (1024,)

        Returns:
            Array of similarities (len(vocabulary),)
        """
        # Normalize centroid
        centroid_norm = np.linalg.norm(centroid)
        if centroid_norm == 0:
            return np.zeros(len(self.vocabulary))

        centroid_normalized = centroid / centroid_norm

        # Compute dot products (cosine similarity for normalized vectors)
        # vocab_embeddings shape: (n_vocab, 1024)
        # centroid shape: (1024,)
        similarities = np.dot(self._vocab_embeddings, centroid_normalized)

        return similarities

    def _combine_keywords(
        self,
        entity_keywords: list[str],
        vocab_keywords: list[str]
    ) -> list[str]:
        """
        Combine and deduplicate entity and vocabulary keywords.

        Prioritizes entities (more concrete) over vocabulary terms (more abstract).

        Args:
            entity_keywords: List of entity keywords
            vocab_keywords: List of vocabulary keywords

        Returns:
            Deduplicated list of keywords
        """
        # Use case-insensitive deduplication
        seen_lower = set()
        combined = []

        # Add entities first (higher priority)
        for kw in entity_keywords:
            kw_lower = kw.lower()
            if kw_lower not in seen_lower:
                combined.append(kw)
                seen_lower.add(kw_lower)

        # Add vocabulary terms (fill remaining slots)
        for kw in vocab_keywords:
            kw_lower = kw.lower()
            if kw_lower not in seen_lower:
                combined.append(kw)
                seen_lower.add(kw_lower)

        return combined

    def extract_keywords_batch(
        self,
        clusters: list[MicroCluster],
        entity_frequencies: dict[str, dict[str, int]] | None = None
    ) -> dict[str, list[str]]:
        """
        Extract keywords for multiple clusters (batch processing).

        Args:
            clusters: List of MicroCluster instances
            entity_frequencies: Optional dict of {cluster_id: {entity: count}}

        Returns:
            Dict mapping cluster_id -> keywords list
        """
        result = {}

        for cluster in clusters:
            entity_freq = None
            if entity_frequencies and cluster.id in entity_frequencies:
                entity_freq = entity_frequencies[cluster.id]

            keywords = self.extract_keywords(cluster, entity_freq)
            result[cluster.id] = keywords

        logger.info(f"Extracted keywords for {len(result)} clusters")
        return result

    def compute_keyword_quality_score(
        self,
        cluster: MicroCluster,
        keywords: list[str]
    ) -> dict[str, float]:
        """
        Compute quality metrics for extracted keywords.

        Metrics:
        - coherence: Average similarity between keywords and cluster centroid
        - entity_dominance: Ratio of entity keywords to total keywords

        Args:
            cluster: MicroCluster instance
            keywords: List of extracted keywords

        Returns:
            Dict with quality scores
        """
        if not keywords or len(cluster.centroid) == 0:
            return {
                "coherence": 0.0,
                "entity_dominance": 0.0,
            }

        # Compute coherence
        keyword_embeddings = self.embedding_service.embed_texts(keywords)
        similarities = []

        for kw_emb in keyword_embeddings:
            sim = self.embedding_service.cosine_similarity(kw_emb, cluster.centroid)
            similarities.append(sim)

        coherence = float(np.mean(similarities)) if similarities else 0.0

        # Compute entity dominance
        entity_count = sum(
            1 for kw in keywords
            if kw in cluster.entities
        )
        entity_dominance = entity_count / len(keywords) if keywords else 0.0

        return {
            "coherence": coherence,
            "entity_dominance": entity_dominance,
        }
