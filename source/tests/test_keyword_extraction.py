"""
Tests for keyword extraction module.

Tests cover:
1. Entity extraction
2. Centroid projection to vocabulary
3. Keyword deduplication
4. Edge cases (empty clusters, no entities, zero centroid)
5. Quality metrics
"""

import numpy as np
import pytest

from story_clustering.keyword_extraction import KeywordExtractor
from story_clustering.online_clustering import MicroCluster


class TestKeywordExtractor:
    """Test suite for KeywordExtractor class."""

    @pytest.fixture
    def extractor(self):
        """Create extractor with small test vocabulary."""
        vocabulary = [
            "conflict", "diplomacy", "military", "sanctions", "treaty",
            "election", "government", "policy", "security", "alliance"
        ]
        return KeywordExtractor(
            vocabulary=vocabulary,
            top_entity_count=3,
            top_vocab_count=3,
            max_keywords=5
        )

    @pytest.fixture
    def sample_cluster(self):
        """Create a sample cluster with entities and centroid."""
        cluster = MicroCluster(
            id="test-cluster-1",
            centroid=np.random.randn(1024).astype(np.float32),
            article_count=10,
            entities={"Ukraine", "NATO", "Biden", "Putin", "Russia"}
        )
        # Normalize centroid
        norm = np.linalg.norm(cluster.centroid)
        if norm > 0:
            cluster.centroid = cluster.centroid / norm
        return cluster

    def test_extract_keywords_basic(self, extractor, sample_cluster):
        """Test basic keyword extraction."""
        keywords = extractor.extract_keywords(sample_cluster)

        assert isinstance(keywords, list)
        assert len(keywords) > 0
        assert len(keywords) <= extractor.max_keywords
        assert all(isinstance(kw, str) for kw in keywords)

    def test_extract_entity_keywords(self, extractor, sample_cluster):
        """Test entity keyword extraction."""
        entity_keywords = extractor._extract_entity_keywords(sample_cluster)

        assert isinstance(entity_keywords, list)
        assert len(entity_keywords) <= extractor.top_entity_count
        # All returned keywords should be from cluster entities
        assert all(kw in sample_cluster.entities for kw in entity_keywords)

    def test_extract_entity_keywords_with_frequency(self, extractor, sample_cluster):
        """Test entity extraction with frequency ranking."""
        entity_freq = {
            "Ukraine": 50,
            "NATO": 30,
            "Biden": 20,
            "Putin": 40,
            "Russia": 35
        }

        entity_keywords = extractor._extract_entity_keywords(
            sample_cluster,
            entity_frequency=entity_freq
        )

        # Should return top entities by frequency
        assert len(entity_keywords) <= extractor.top_entity_count
        # "Ukraine" should be first (highest frequency)
        if entity_keywords:
            assert entity_keywords[0] == "Ukraine"

    def test_extract_vocab_keywords(self, extractor, sample_cluster):
        """Test vocabulary keyword extraction via centroid projection."""
        vocab_keywords = extractor._extract_vocab_keywords(sample_cluster)

        assert isinstance(vocab_keywords, list)
        assert len(vocab_keywords) <= extractor.top_vocab_count
        # All returned keywords should be from vocabulary
        assert all(kw in extractor.vocabulary for kw in vocab_keywords)

    def test_combine_keywords_deduplication(self, extractor):
        """Test keyword combination with deduplication."""
        entity_kws = ["Ukraine", "NATO", "Biden"]
        vocab_kws = ["conflict", "nato", "military"]  # "nato" is duplicate (case-insensitive)

        combined = extractor._combine_keywords(entity_kws, vocab_kws)

        # Should deduplicate "nato" (case-insensitive)
        assert len(combined) == 5  # 3 entities + 2 vocab (nato deduplicated)
        assert "NATO" in combined  # Entity version preserved
        assert "nato" not in combined  # Vocab duplicate removed

    def test_empty_cluster(self, extractor):
        """Test keyword extraction for empty cluster."""
        empty_cluster = MicroCluster(
            id="empty-cluster",
            article_count=0,
            entities=set(),
            centroid=np.array([])
        )

        keywords = extractor.extract_keywords(empty_cluster)

        assert keywords == []

    def test_cluster_with_no_entities(self, extractor):
        """Test keyword extraction for cluster with no entities."""
        cluster = MicroCluster(
            id="no-entities",
            article_count=5,
            centroid=np.random.randn(1024).astype(np.float32),
            entities=set()
        )
        # Normalize centroid
        norm = np.linalg.norm(cluster.centroid)
        if norm > 0:
            cluster.centroid = cluster.centroid / norm

        keywords = extractor.extract_keywords(cluster)

        # Should still extract vocabulary keywords
        assert len(keywords) > 0
        assert all(kw in extractor.vocabulary for kw in keywords)

    def test_cluster_with_zero_centroid(self, extractor):
        """Test keyword extraction for cluster with zero centroid."""
        cluster = MicroCluster(
            id="zero-centroid",
            article_count=5,
            centroid=np.zeros(1024, dtype=np.float32),
            entities={"Ukraine", "NATO"}
        )

        keywords = extractor.extract_keywords(cluster)

        # Should still extract entity keywords
        assert len(keywords) > 0
        assert all(kw in cluster.entities for kw in keywords)

    def test_stopword_filtering(self, extractor):
        """Test that stopwords are filtered from keywords."""
        cluster = MicroCluster(
            id="stopword-test",
            article_count=5,
            centroid=np.random.randn(1024).astype(np.float32),
            entities={"Ukraine", "report", "says", "NATO"}  # "report", "says" are stopwords
        )
        norm = np.linalg.norm(cluster.centroid)
        if norm > 0:
            cluster.centroid = cluster.centroid / norm

        keywords = extractor.extract_keywords(cluster)

        # Stopwords should be filtered
        assert "report" not in keywords
        assert "says" not in keywords
        # Valid entities should be present
        assert "Ukraine" in keywords or "NATO" in keywords

    def test_batch_extraction(self, extractor, sample_cluster):
        """Test batch keyword extraction."""
        clusters = [
            sample_cluster,
            MicroCluster(
                id="cluster-2",
                article_count=5,
                centroid=np.random.randn(1024).astype(np.float32),
                entities={"China", "Taiwan", "USA"}
            ),
            MicroCluster(
                id="cluster-3",
                article_count=8,
                centroid=np.random.randn(1024).astype(np.float32),
                entities={"Iran", "Israel", "Syria"}
            )
        ]

        # Normalize centroids
        for cluster in clusters:
            norm = np.linalg.norm(cluster.centroid)
            if norm > 0:
                cluster.centroid = cluster.centroid / norm

        result = extractor.extract_keywords_batch(clusters)

        assert isinstance(result, dict)
        assert len(result) == 3
        assert all(cluster.id in result for cluster in clusters)
        assert all(isinstance(keywords, list) for keywords in result.values())

    def test_quality_score_coherence(self, extractor, sample_cluster):
        """Test keyword quality score computation."""
        keywords = extractor.extract_keywords(sample_cluster)

        quality = extractor.compute_keyword_quality_score(sample_cluster, keywords)

        assert isinstance(quality, dict)
        assert "coherence" in quality
        assert "entity_dominance" in quality
        assert 0.0 <= quality["coherence"] <= 1.0
        assert 0.0 <= quality["entity_dominance"] <= 1.0

    def test_quality_score_empty_keywords(self, extractor, sample_cluster):
        """Test quality score with empty keywords."""
        quality = extractor.compute_keyword_quality_score(sample_cluster, [])

        assert quality["coherence"] == 0.0
        assert quality["entity_dominance"] == 0.0

    def test_entity_dominance_calculation(self, extractor):
        """Test entity dominance metric calculation."""
        cluster = MicroCluster(
            id="test",
            article_count=5,
            centroid=np.random.randn(1024).astype(np.float32),
            entities={"Ukraine", "NATO", "Biden"}
        )
        norm = np.linalg.norm(cluster.centroid)
        if norm > 0:
            cluster.centroid = cluster.centroid / norm

        # Mix of entity and vocab keywords
        keywords = ["Ukraine", "NATO", "conflict", "diplomacy", "military"]

        quality = extractor.compute_keyword_quality_score(cluster, keywords)

        # 2 entities out of 5 keywords = 0.4 entity dominance
        assert quality["entity_dominance"] == 0.4

    def test_max_keywords_limit(self, extractor):
        """Test that max_keywords limit is respected."""
        cluster = MicroCluster(
            id="large-cluster",
            article_count=20,
            centroid=np.random.randn(1024).astype(np.float32),
            entities={f"Entity{i}" for i in range(20)}  # Many entities
        )
        norm = np.linalg.norm(cluster.centroid)
        if norm > 0:
            cluster.centroid = cluster.centroid / norm

        keywords = extractor.extract_keywords(cluster)

        # Should not exceed max_keywords
        assert len(keywords) <= extractor.max_keywords

    def test_vocabulary_embedding_caching(self):
        """Test that vocabulary embeddings are cached on init."""
        vocabulary = ["test1", "test2", "test3"]
        extractor = KeywordExtractor(vocabulary=vocabulary)

        # Vocabulary embeddings should be computed and cached
        assert extractor._vocab_embeddings is not None
        assert extractor._vocab_embeddings.shape[0] == len(vocabulary)
        assert extractor._vocab_embeddings.shape[1] == 1024  # BGE-M3 dimension

    def test_deterministic_without_frequency(self, extractor):
        """Test that keyword extraction is deterministic without frequency data."""
        cluster = MicroCluster(
            id="deterministic-test",
            article_count=5,
            centroid=np.random.randn(1024).astype(np.float32),
            entities={"Ukraine", "NATO", "Biden"}
        )
        norm = np.linalg.norm(cluster.centroid)
        if norm > 0:
            cluster.centroid = cluster.centroid / norm

        # Extract twice
        keywords1 = extractor.extract_keywords(cluster)
        keywords2 = extractor.extract_keywords(cluster)

        # Should return same results (entities sorted alphabetically)
        assert keywords1 == keywords2


class TestKeywordExtractionEdgeCases:
    """Test edge cases and error handling."""

    def test_single_article_cluster(self):
        """Test keyword extraction for singleton cluster."""
        extractor = KeywordExtractor(
            vocabulary=["conflict", "diplomacy"],
            top_entity_count=3,
            top_vocab_count=2,
            max_keywords=5
        )

        cluster = MicroCluster(
            id="singleton",
            article_count=1,
            centroid=np.random.randn(1024).astype(np.float32),
            entities={"Ukraine"}
        )
        norm = np.linalg.norm(cluster.centroid)
        if norm > 0:
            cluster.centroid = cluster.centroid / norm

        keywords = extractor.extract_keywords(cluster)

        # Should still extract keywords
        assert len(keywords) > 0

    def test_large_entity_set(self):
        """Test extraction with large entity set."""
        extractor = KeywordExtractor(top_entity_count=5, max_keywords=7)

        cluster = MicroCluster(
            id="large-entities",
            article_count=50,
            centroid=np.random.randn(1024).astype(np.float32),
            entities={f"Entity{i}" for i in range(100)}  # 100 entities
        )
        norm = np.linalg.norm(cluster.centroid)
        if norm > 0:
            cluster.centroid = cluster.centroid / norm

        keywords = extractor.extract_keywords(cluster)

        # Should limit to max_keywords
        assert len(keywords) <= 7

    def test_unicode_entities(self):
        """Test extraction with unicode entity names."""
        extractor = KeywordExtractor(top_entity_count=3, max_keywords=5)

        cluster = MicroCluster(
            id="unicode-test",
            article_count=5,
            centroid=np.random.randn(1024).astype(np.float32),
            entities={"Україна", "北京", "Москва"}  # Ukrainian, Chinese, Russian
        )
        norm = np.linalg.norm(cluster.centroid)
        if norm > 0:
            cluster.centroid = cluster.centroid / norm

        keywords = extractor.extract_keywords(cluster)

        # Should handle unicode entities
        assert len(keywords) > 0
        assert all(isinstance(kw, str) for kw in keywords)

    def test_empty_vocabulary(self):
        """Test extraction with empty vocabulary."""
        extractor = KeywordExtractor(
            vocabulary=[],  # Empty vocabulary
            top_entity_count=3,
            max_keywords=5
        )

        cluster = MicroCluster(
            id="empty-vocab-test",
            article_count=5,
            centroid=np.random.randn(1024).astype(np.float32),
            entities={"Ukraine", "NATO"}
        )
        norm = np.linalg.norm(cluster.centroid)
        if norm > 0:
            cluster.centroid = cluster.centroid / norm

        keywords = extractor.extract_keywords(cluster)

        # Should still extract entity keywords
        assert len(keywords) > 0
        assert all(kw in cluster.entities for kw in keywords)
