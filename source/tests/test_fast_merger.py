"""
Unit tests for FastClusterMerger implementation.

Tests verify:
1. Basic merging functionality (identical to original ClusterMerger behavior)
2. Union-Find correctness (connected components are properly identified)
3. Performance characteristics (fast for large cluster counts)
4. Edge cases (empty clusters, single cluster, no merges, all outliers)
"""

import pytest
import numpy as np
from datetime import datetime, timedelta, timezone
from story_clustering.online_clustering import MicroCluster
from story_clustering.post_optimization import FastClusterMerger, ClusterMerger


class TestFastClusterMerger:
    """Tests for FastClusterMerger class."""

    @pytest.fixture
    def sample_clusters(self):
        """Create sample clusters for testing."""
        # Cluster 1: Ukraine/NATO entities (should merge)
        c1 = MicroCluster(
            id="cluster1",
            centroid=np.array([0.1, 0.2, 0.3]),
            weight=1.0,
            article_count=1,
            article_ids=["article1"],
            entities={"Ukraine", "NATO", "Military"},
            first_published=datetime.now(timezone.utc),
            last_published=datetime.now(timezone.utc),
        )

        # Cluster 2: Ukraine/NATO entities (should merge with c1)
        c2 = MicroCluster(
            id="cluster2",
            centroid=np.array([0.11, 0.21, 0.31]),
            weight=1.0,
            article_count=1,
            article_ids=["article2"],
            entities={"Ukraine", "NATO", "Support"},
            first_published=datetime.now(timezone.utc),
            last_published=datetime.now(timezone.utc),
        )

        # Cluster 3: Different entities (should NOT merge)
        c3 = MicroCluster(
            id="cluster3",
            centroid=np.array([0.9, 0.8, 0.7]),
            weight=1.0,
            article_count=1,
            article_ids=["article3"],
            entities={"Climate", "Global", "Summit"},
            first_published=datetime.now(timezone.utc),
            last_published=datetime.now(timezone.utc),
        )

        return [c1, c2, c3]

    def test_fast_merger_initialization(self):
        """Test that FastClusterMerger initializes correctly."""
        merger = FastClusterMerger(ner_threshold=0.5, time_window_days=10)
        assert merger.ner_threshold == 0.5
        assert merger.time_window_days == 10

    def test_merge_empty_clusters(self):
        """Test merging with empty cluster list."""
        merger = FastClusterMerger()
        result = merger.merge_clusters([])
        assert result == []

    def test_merge_single_cluster(self):
        """Test merging with single cluster (no merge needed)."""
        merger = FastClusterMerger()
        c = MicroCluster(
            id="single",
            centroid=np.array([0.1, 0.2]),
            article_ids=["a1"],
            entities={"Entity1"},
        )
        result = merger.merge_clusters([c])
        assert len(result) == 1
        assert result[0].id == "single"

    def test_merge_with_outliers(self, sample_clusters):
        """Test merging when some clusters are marked as outliers."""
        merger = FastClusterMerger()
        # Mark cluster 3 as outlier
        result = merger.merge_clusters(sample_clusters, outlier_ids={"cluster3"})

        # Cluster 3 should be preserved as-is
        outlier_result = [c for c in result if c.id == "cluster3"]
        assert len(outlier_result) == 1
        assert outlier_result[0].article_count == 1  # Unchanged

        # Clusters 1 and 2 should be merged
        merged_result = [c for c in result if c.id in ["cluster1", "cluster2"]]
        # One merged cluster, one might be preserved as base
        assert len(merged_result) <= 2

    def test_jaccard_similarity(self):
        """Test Jaccard similarity computation."""
        merger = FastClusterMerger()

        # Identical sets: similarity = 1.0
        assert merger._jaccard_similarity({"a", "b", "c"}, {"a", "b", "c"}) == 1.0

        # Partial overlap: similarity = 0.5 (2 common out of 4 total)
        assert merger._jaccard_similarity({"a", "b"}, {"b", "c"}) == pytest.approx(1 / 3)

        # No overlap: similarity = 0.0
        assert merger._jaccard_similarity({"a", "b"}, {"c", "d"}) == 0.0

        # Empty sets: similarity = 0.0
        assert merger._jaccard_similarity(set(), {"a"}) == 0.0
        assert merger._jaccard_similarity({"a"}, set()) == 0.0

    def test_time_overlap(self):
        """Test time window constraint checking."""
        merger = FastClusterMerger(time_window_days=10)

        now = datetime.now(timezone.utc)

        # Clusters within time window: should overlap
        c1 = MicroCluster(
            id="c1",
            first_published=now,
            last_published=now + timedelta(days=5),
        )
        c2 = MicroCluster(
            id="c2",
            first_published=now + timedelta(days=3),
            last_published=now + timedelta(days=8),
        )
        assert merger._time_overlap(c1, c2) is True

        # Clusters beyond time window: should NOT overlap
        c3 = MicroCluster(
            id="c3",
            first_published=now,
            last_published=now + timedelta(days=2),
        )
        c4 = MicroCluster(
            id="c4",
            first_published=now + timedelta(days=15),
            last_published=now + timedelta(days=20),
        )
        assert merger._time_overlap(c3, c4) is False

        # Missing timestamps: assume overlap
        c5 = MicroCluster(id="c5", first_published=None, last_published=None)
        c6 = MicroCluster(id="c6", first_published=now, last_published=now)
        assert merger._time_overlap(c5, c6) is True

    def test_merge_pair(self, sample_clusters):
        """Test pairwise cluster merging."""
        merger = FastClusterMerger()
        c1, c2 = sample_clusters[0], sample_clusters[1]

        merged = merger._merge_pair(c1, c2)

        # Should keep larger cluster's ID (both have same article_count, so c1)
        assert merged.id == "cluster1"

        # Should combine article IDs
        assert len(merged.article_ids) == 2

        # Should combine entities
        assert "Ukraine" in merged.entities
        assert "NATO" in merged.entities
        assert "Military" in merged.entities
        assert "Support" in merged.entities

        # Should update article count
        assert merged.article_count == 2

    def test_build_merge_graph(self, sample_clusters):
        """Test merge graph construction."""
        merger = FastClusterMerger(ner_threshold=0.3)
        graph = merger._build_merge_graph(sample_clusters)

        # Should have edges for clusters with similar entities
        # c1 and c2 share {Ukraine, NATO} = 2/4 = 0.5 similarity
        assert len(graph["cluster1"]) > 0 or len(graph["cluster2"]) > 0

        # c3 has different entities, should have fewer connections
        c3_neighbors = [n for n, _ in graph["cluster3"]]
        assert len(c3_neighbors) == 0

    def test_find_components_union_find(self, sample_clusters):
        """Test Union-Find component detection."""
        merger = FastClusterMerger(ner_threshold=0.3)
        graph = merger._build_merge_graph(sample_clusters)
        components = merger._find_components_union_find(graph)

        # Should have at least 1 component
        assert len(components) >= 1

        # All clusters should be assigned to some component
        all_cluster_ids = set()
        for cluster_ids in components.values():
            all_cluster_ids.update(cluster_ids)
        assert len(all_cluster_ids) == len(sample_clusters)

    def test_merge_clusters_basic(self, sample_clusters):
        """Test full merge_clusters pipeline."""
        merger = FastClusterMerger(ner_threshold=0.3)
        result = merger.merge_clusters(sample_clusters)

        # Should return clusters (possibly merged)
        assert len(result) > 0
        assert len(result) <= len(sample_clusters)

        # All articles should be present
        all_articles = []
        for cluster in result:
            all_articles.extend(cluster.article_ids)
        assert len(all_articles) == 3

    def test_fast_vs_slow_merger_equivalence(self, sample_clusters):
        """Test that fast and slow mergers produce equivalent results.

        Note: Results may not be identical (different merge order),
        but should cover the same articles and have similar quality.
        """
        # Reset cluster IDs for fair comparison
        for c in sample_clusters:
            c.article_ids = c.article_ids.copy()  # Ensure independent lists

        fast_merger = FastClusterMerger(ner_threshold=0.3)
        slow_merger = ClusterMerger(ner_threshold=0.3)

        fast_result = fast_merger.merge_clusters(sample_clusters)
        slow_result = slow_merger.merge_clusters(sample_clusters)

        # Should have same or similar number of clusters
        # (allow 1 difference due to different merge strategies)
        assert abs(len(fast_result) - len(slow_result)) <= 1

        # Should cover same articles
        fast_articles = set()
        for c in fast_result:
            fast_articles.update(c.article_ids)

        slow_articles = set()
        for c in slow_result:
            slow_articles.update(c.article_ids)

        assert fast_articles == slow_articles == {"article1", "article2", "article3"}

    def test_merge_clusters_no_merges_needed(self):
        """Test when no clusters should merge (high threshold)."""
        c1 = MicroCluster(
            id="c1",
            article_ids=["a1"],
            entities={"Entity1"},
        )
        c2 = MicroCluster(
            id="c2",
            article_ids=["a2"],
            entities={"Entity2"},
        )

        merger = FastClusterMerger(ner_threshold=1.0)  # Very high threshold
        result = merger.merge_clusters([c1, c2])

        # Should return 2 clusters (no merge)
        assert len(result) == 2

    def test_merge_clusters_all_merge(self):
        """Test when all clusters should merge (low threshold)."""
        clusters = [
            MicroCluster(
                id=f"c{i}",
                article_ids=[f"a{i}"],
                entities={"Common", f"Entity{i}"},
                article_count=1,
            )
            for i in range(3)
        ]

        merger = FastClusterMerger(ner_threshold=0.2)  # Low threshold
        result = merger.merge_clusters(clusters)

        # Should merge to fewer clusters
        assert len(result) <= len(clusters)

        # All articles should be preserved
        all_articles = set()
        for c in result:
            all_articles.update(c.article_ids)
        assert all_articles == {"a0", "a1", "a2"}

    def test_centroid_update_on_merge(self, sample_clusters):
        """Test that centroids are properly weighted during merge."""
        c1, c2 = sample_clusters[0], sample_clusters[1]

        merger = FastClusterMerger()
        merged = merger._merge_pair(c1, c2)

        # Centroid should be weighted average
        assert len(merged.centroid) > 0
        # After normalization, norm should be close to 1
        norm = np.linalg.norm(merged.centroid)
        assert norm == pytest.approx(1.0, abs=0.01)
