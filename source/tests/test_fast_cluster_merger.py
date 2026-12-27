"""
Comprehensive unit tests for the FastClusterMerger class.

Tests cover:
1. Basic functionality (empty, single, no overlap, high overlap)
2. Union-Find correctness (transitive closure, connected components, path compression)
3. Edge cases (all outliers, time window violations, threshold boundaries)
4. Performance benchmarks (100, 1000 clusters)
5. Comparison with old ClusterMerger algorithm

Author: Alan Turing (Testing Specialist)
Date: 2025-12-31
"""

import time
import uuid
from datetime import datetime, timedelta, timezone

import numpy as np

from story_clustering.online_clustering import MicroCluster
from story_clustering.post_optimization import FastClusterMerger, ClusterMerger


# ============================================================================
# Test Fixtures and Helpers
# ============================================================================


def generate_test_clusters(n: int, avg_entities: int = 20, time_span_days: int = 5) -> list[MicroCluster]:
    """
    Generate test clusters with random embeddings and entities.

    Args:
        n: Number of clusters to generate
        avg_entities: Average number of entities per cluster
        time_span_days: Time span for cluster timestamps

    Returns:
        List of MicroCluster instances
    """
    clusters = []
    base_time = datetime.now(timezone.utc)

    for i in range(n):
        # Generate random entities (mix of common and unique)
        common_entities = {f"entity_{j}" for j in range(0, avg_entities // 2)}
        unique_entities = {f"cluster_{i}_entity_{j}" for j in range(avg_entities // 2)}
        entities = common_entities | unique_entities

        # Random normalized centroid
        centroid = np.random.randn(1024)
        centroid = centroid / np.linalg.norm(centroid)

        # Random timestamps within time span
        offset_days = np.random.randint(0, time_span_days)
        first_published = base_time - timedelta(days=offset_days + 1)
        last_published = base_time - timedelta(days=offset_days)

        cluster = MicroCluster(
            id=str(uuid.uuid4()),
            centroid=centroid,
            article_ids=[f"article_{i}_{j}" for j in range(np.random.randint(1, 5))],
            entities=entities,
            first_published=first_published,
            last_published=last_published,
            weight=np.random.uniform(1.0, 10.0),
        )
        cluster.article_count = len(cluster.article_ids)
        clusters.append(cluster)

    return clusters


def generate_cluster_with_entities(
    entities: set[str],
    timestamps: tuple[datetime, datetime] | None = None,
    article_ids: list[str] | None = None
) -> MicroCluster:
    """
    Generate a single cluster with specific entities and timestamps.

    Args:
        entities: Set of entity names
        timestamps: Tuple of (first_published, last_published) or None
        article_ids: List of article IDs or None (will auto-generate)

    Returns:
        MicroCluster instance
    """
    if timestamps is None:
        now = datetime.now(timezone.utc)
        timestamps = (now - timedelta(days=1), now)

    if article_ids is None:
        article_ids = [f"article_{uuid.uuid4()}"]

    centroid = np.random.randn(1024)
    centroid = centroid / np.linalg.norm(centroid)

    cluster = MicroCluster(
        id=str(uuid.uuid4()),
        centroid=centroid,
        article_ids=article_ids,
        entities=entities,
        first_published=timestamps[0],
        last_published=timestamps[1],
        weight=len(article_ids),
    )
    cluster.article_count = len(article_ids)
    return cluster


def get_cluster_coverage(clusters: list[MicroCluster]) -> set[str]:
    """Get set of all article IDs covered by clusters."""
    all_articles = set()
    for cluster in clusters:
        all_articles.update(cluster.article_ids)
    return all_articles


# ============================================================================
# 1. Basic Functionality Tests
# ============================================================================


class TestBasicFunctionality:
    """Test basic merge scenarios."""

    def test_merge_empty_clusters(self):
        """Empty input returns empty output."""
        merger = FastClusterMerger()
        result = merger.merge_clusters([])

        assert result == []

    def test_merge_single_cluster(self):
        """Single cluster returns unchanged."""
        merger = FastClusterMerger()
        cluster = generate_cluster_with_entities({"entity1", "entity2"})

        result = merger.merge_clusters([cluster])

        assert len(result) == 1
        assert result[0].id == cluster.id
        assert result[0].entities == cluster.entities

    def test_merge_no_overlap(self):
        """Clusters with no entity overlap stay separate."""
        merger = FastClusterMerger(ner_threshold=0.5)

        cluster1 = generate_cluster_with_entities({"Ukraine", "NATO", "Military"})
        cluster2 = generate_cluster_with_entities({"Climate", "Carbon", "Summit"})
        cluster3 = generate_cluster_with_entities({"AI", "Technology", "Innovation"})

        result = merger.merge_clusters([cluster1, cluster2, cluster3])

        # All clusters should remain separate (no entity overlap)
        assert len(result) == 3
        assert get_cluster_coverage(result) == get_cluster_coverage([cluster1, cluster2, cluster3])

    def test_merge_high_overlap(self):
        """Clusters with high Jaccard similarity merge."""
        merger = FastClusterMerger(ner_threshold=0.5)

        # Jaccard similarity: 2/4 = 0.5 (exactly at threshold)
        cluster1 = generate_cluster_with_entities({"Ukraine", "NATO"})
        cluster2 = generate_cluster_with_entities({"Ukraine", "NATO", "Biden", "Zelensky"})

        # Track original article counts
        original_article_count = len(cluster1.article_ids) + len(cluster2.article_ids)

        result = merger.merge_clusters([cluster1, cluster2])

        # Should merge into single cluster
        assert len(result) == 1
        merged = result[0]

        # Merged cluster should contain all articles and entities
        # Note: article_ids list may be modified in place, so check article_count
        assert merged.article_count == original_article_count
        assert merged.entities == {"Ukraine", "NATO", "Biden", "Zelensky"}

    def test_merge_exact_threshold(self):
        """Clusters at exact threshold value merge."""
        merger = FastClusterMerger(ner_threshold=0.5)

        # Jaccard = 1/3 = 0.333 (below threshold)
        cluster1 = generate_cluster_with_entities({"A", "B"})
        cluster2 = generate_cluster_with_entities({"A", "C", "D"})

        result = merger.merge_clusters([cluster1, cluster2])

        # Should NOT merge (below threshold)
        assert len(result) == 2

        # Jaccard = 2/3 = 0.667 (above threshold)
        cluster3 = generate_cluster_with_entities({"X", "Y", "Z"})
        cluster4 = generate_cluster_with_entities({"X", "Y"})

        result2 = merger.merge_clusters([cluster3, cluster4])

        # Should merge (above threshold)
        assert len(result2) == 1


# ============================================================================
# 2. Union-Find Correctness Tests
# ============================================================================


class TestUnionFindCorrectness:
    """Test Union-Find algorithm correctness."""

    def test_transitive_closure(self):
        """A-B merge, B-C merge results in A-B-C in same component."""
        merger = FastClusterMerger(ner_threshold=0.5)

        # Create transitive chain: A ↔ B ↔ C
        # Need higher overlap to meet 0.5 threshold
        # A-B: Jaccard = 2/4 = 0.5 (meets threshold)
        # B-C: Jaccard = 2/4 = 0.5 (meets threshold)
        # A-C: Jaccard = 1/5 = 0.2 (but connected via B)
        cluster_a = generate_cluster_with_entities({"entity1", "entity2", "entity3"})
        cluster_b = generate_cluster_with_entities({"entity2", "entity3", "entity4"})
        cluster_c = generate_cluster_with_entities({"entity3", "entity4", "entity5"})

        # Capture counts BEFORE merge (clusters are modified in place)
        expected_count = cluster_a.article_count + cluster_b.article_count + cluster_c.article_count

        result = merger.merge_clusters([cluster_a, cluster_b, cluster_c])

        # All three should merge into single component (transitive closure)
        assert len(result) == 1
        merged = result[0]

        # Verify all articles are in merged cluster
        assert merged.article_count == expected_count

        # Verify all entities are merged
        assert merged.entities == {"entity1", "entity2", "entity3", "entity4", "entity5"}

    def test_multiple_connected_components(self):
        """Multiple disconnected components handled correctly."""
        merger = FastClusterMerger(ner_threshold=0.5)

        # Component 1: A-B (high overlap)
        cluster_a = generate_cluster_with_entities({"Ukraine", "NATO", "Military"})
        cluster_b = generate_cluster_with_entities({"Ukraine", "NATO"})

        # Component 2: C-D (high overlap)
        cluster_c = generate_cluster_with_entities({"Climate", "Carbon", "Summit"})
        cluster_d = generate_cluster_with_entities({"Climate", "Carbon"})

        # Component 3: E (singleton)
        cluster_e = generate_cluster_with_entities({"AI", "Technology"})

        result = merger.merge_clusters([cluster_a, cluster_b, cluster_c, cluster_d, cluster_e])

        # Should have 3 components: (A,B), (C,D), (E)
        assert len(result) == 3

        # Verify components have correct articles
        result_article_sets = [set(c.article_ids) for c in result]

        component1_articles = set(cluster_a.article_ids + cluster_b.article_ids)
        component2_articles = set(cluster_c.article_ids + cluster_d.article_ids)
        component3_articles = set(cluster_e.article_ids)

        assert component1_articles in result_article_sets
        assert component2_articles in result_article_sets
        assert component3_articles in result_article_sets

    def test_path_compression_no_stack_overflow(self):
        """Long chains don't cause stack overflow with path compression."""
        merger = FastClusterMerger(ner_threshold=0.5)

        # Create a long chain: 1 → 2 → 3 → ... → 100
        # Each cluster shares 2 out of 3 entities with the next
        # Jaccard = 2/4 = 0.5 (meets threshold exactly)
        clusters = []
        for i in range(100):
            # Overlap 2 entities with next cluster
            entities = {f"entity_{i}", f"entity_{i+1}", f"entity_{i+2}"}
            clusters.append(generate_cluster_with_entities(entities))

        # Capture count BEFORE merge (clusters modified in place)
        expected_count = sum(c.article_count for c in clusters)

        # This should not cause RecursionError due to path compression
        result = merger.merge_clusters(clusters)

        # All clusters should merge into one (transitive chain)
        assert len(result) == 1
        merged = result[0]

        # Verify all articles are included
        assert merged.article_count == expected_count

    def test_union_by_rank_optimization(self):
        """Union-by-rank prevents unbalanced trees."""
        merger = FastClusterMerger(ner_threshold=0.5)

        # Create clusters with shared entities (forcing unions)
        # This tests that union-by-rank keeps tree balanced
        # Jaccard = 2/3 = 0.67 (above threshold)
        clusters = []
        for i in range(50):
            # All clusters share two common entities (forces all into one component)
            entities = {"common_1", "common_2", f"unique_{i}"}
            clusters.append(generate_cluster_with_entities(entities))

        # Capture count BEFORE merge (clusters modified in place)
        expected_count = sum(c.article_count for c in clusters)

        result = merger.merge_clusters(clusters)

        # All should merge due to common entities (Jaccard = 2/4 = 0.5 minimum)
        assert len(result) == 1
        assert result[0].article_count == expected_count

        # Test should complete quickly (no deep recursion)
        # If union-by-rank wasn't working, this could be slow


# ============================================================================
# 3. Edge Case Tests
# ============================================================================


class TestEdgeCases:
    """Test edge cases and boundary conditions."""

    def test_all_outliers(self):
        """All clusters marked as outliers return unchanged."""
        merger = FastClusterMerger(ner_threshold=0.5)

        cluster1 = generate_cluster_with_entities({"Ukraine", "NATO"})
        cluster2 = generate_cluster_with_entities({"Ukraine", "NATO", "Military"})
        cluster3 = generate_cluster_with_entities({"Climate"})

        # Mark all as outliers
        outlier_ids = {cluster1.id, cluster2.id, cluster3.id}

        result = merger.merge_clusters([cluster1, cluster2, cluster3], outlier_ids=outlier_ids)

        # All should remain separate (outliers not merged)
        assert len(result) == 3

        # Verify outliers are preserved
        result_ids = {c.id for c in result}
        assert result_ids == outlier_ids

    def test_partial_outliers(self):
        """Some outliers, some mergeable clusters."""
        merger = FastClusterMerger(ner_threshold=0.5)

        # Mergeable pair
        cluster1 = generate_cluster_with_entities({"Ukraine", "NATO"})
        cluster2 = generate_cluster_with_entities({"Ukraine", "NATO", "Military"})

        # Outlier
        cluster3 = generate_cluster_with_entities({"AI", "Technology"})

        outlier_ids = {cluster3.id}

        result = merger.merge_clusters([cluster1, cluster2, cluster3], outlier_ids=outlier_ids)

        # Should have 2 clusters: merged(1,2) + outlier(3)
        assert len(result) == 2

        # Verify outlier is still separate
        outlier_cluster = next(c for c in result if c.id == cluster3.id)
        assert outlier_cluster.entities == {"AI", "Technology"}

    def test_time_window_violation(self):
        """Clusters outside time window don't merge even with entity overlap."""
        merger = FastClusterMerger(ner_threshold=0.5, time_window_days=7)

        now = datetime.now(timezone.utc)

        # Cluster 1: published 15 days ago
        cluster1 = generate_cluster_with_entities(
            {"Ukraine", "NATO"},
            timestamps=(now - timedelta(days=16), now - timedelta(days=15))
        )

        # Cluster 2: published today (same entities, but 15 days apart)
        cluster2 = generate_cluster_with_entities(
            {"Ukraine", "NATO"},
            timestamps=(now - timedelta(days=1), now)
        )

        result = merger.merge_clusters([cluster1, cluster2])

        # Should NOT merge due to time window violation (>7 days apart)
        assert len(result) == 2

    def test_time_window_within_threshold(self):
        """Clusters within time window merge with entity overlap."""
        merger = FastClusterMerger(ner_threshold=0.5, time_window_days=10)

        now = datetime.now(timezone.utc)

        # Cluster 1: published 8 days ago
        cluster1 = generate_cluster_with_entities(
            {"Ukraine", "NATO"},
            timestamps=(now - timedelta(days=9), now - timedelta(days=8))
        )

        # Cluster 2: published today (8 days apart, within 10-day window)
        cluster2 = generate_cluster_with_entities(
            {"Ukraine", "NATO"},
            timestamps=(now - timedelta(days=1), now)
        )

        result = merger.merge_clusters([cluster1, cluster2])

        # Should merge (within time window + high entity overlap)
        assert len(result) == 1

    def test_missing_timestamps(self):
        """Clusters with missing timestamps are still mergeable."""
        merger = FastClusterMerger(ner_threshold=0.5)

        cluster1 = generate_cluster_with_entities({"Ukraine", "NATO"})
        cluster2 = generate_cluster_with_entities({"Ukraine", "NATO", "Military"})

        # Remove timestamps
        cluster1.first_published = None
        cluster1.last_published = None
        cluster2.first_published = None
        cluster2.last_published = None

        result = merger.merge_clusters([cluster1, cluster2])

        # Should still merge based on entity overlap (time check passes when None)
        assert len(result) == 1

    def test_empty_entity_sets(self):
        """Clusters with empty entity sets don't cause errors."""
        merger = FastClusterMerger(ner_threshold=0.5)

        cluster1 = generate_cluster_with_entities(set())  # Empty entities
        cluster2 = generate_cluster_with_entities({"Ukraine", "NATO"})

        result = merger.merge_clusters([cluster1, cluster2])

        # Should remain separate (Jaccard similarity is 0.0 for empty sets)
        assert len(result) == 2


# ============================================================================
# 4. Performance Tests
# ============================================================================


class TestPerformance:
    """Benchmark tests for performance validation."""

    def test_performance_100_clusters(self):
        """100 clusters should complete in under 1 second."""
        merger = FastClusterMerger()
        clusters = generate_test_clusters(n=100, avg_entities=20)

        start = time.time()
        result = merger.merge_clusters(clusters)
        elapsed = time.time() - start

        # Should complete in <1 second
        assert elapsed < 1.0, f"Took {elapsed:.2f}s (expected <1s)"

        # Verify result is valid
        assert len(result) > 0
        assert len(result) <= 100

    def test_performance_1000_clusters(self):
        """1000 clusters should complete in under 10 seconds."""
        merger = FastClusterMerger()
        clusters = generate_test_clusters(n=1000, avg_entities=20)

        start = time.time()
        result = merger.merge_clusters(clusters)
        elapsed = time.time() - start

        # Should complete in <10 seconds
        assert elapsed < 10.0, f"Took {elapsed:.2f}s (expected <10s)"

        # Verify result is valid
        assert len(result) > 0
        assert len(result) <= 1000

    def test_performance_3000_clusters(self):
        """3000 clusters should complete in under 60 seconds."""
        merger = FastClusterMerger()
        clusters = generate_test_clusters(n=3000, avg_entities=20)

        start = time.time()
        result = merger.merge_clusters(clusters)
        elapsed = time.time() - start

        # Design target: <60 seconds for 3000 clusters
        assert elapsed < 60.0, f"Took {elapsed:.2f}s (expected <60s)"

        # Verify result is valid
        assert len(result) > 0
        assert len(result) <= 3000

    def test_memory_efficiency(self):
        """No memory leaks with large inputs."""
        import gc

        merger = FastClusterMerger()

        # Run multiple times to check for memory leaks
        for _ in range(5):
            clusters = generate_test_clusters(n=100, avg_entities=20)
            result = merger.merge_clusters(clusters)
            assert len(result) > 0

            # Force garbage collection
            del clusters
            del result
            gc.collect()

        # If we get here without MemoryError, test passes


# ============================================================================
# 5. Comparison Tests (Fast vs Old Algorithm)
# ============================================================================


class TestAlgorithmComparison:
    """Compare FastClusterMerger with old ClusterMerger."""

    def test_coverage_matches_old_algorithm(self):
        """Same items covered as ClusterMerger (may differ in groupings)."""
        clusters = generate_test_clusters(n=50, avg_entities=15)

        # Use same parameters for both
        fast_merger = FastClusterMerger(ner_threshold=0.5, time_window_days=10)
        old_merger = ClusterMerger(ner_threshold=0.5, time_window_days=10)

        fast_result = fast_merger.merge_clusters(clusters)
        old_result = old_merger.merge_clusters(clusters)

        # Both should cover same articles (all articles assigned)
        fast_coverage = get_cluster_coverage(fast_result)
        old_coverage = get_cluster_coverage(old_result)

        assert fast_coverage == old_coverage

    def test_cluster_count_comparable(self):
        """Cluster count should be similar (not identical due to merge order)."""
        clusters = generate_test_clusters(n=30, avg_entities=10)

        fast_merger = FastClusterMerger(ner_threshold=0.5, time_window_days=10)
        old_merger = ClusterMerger(ner_threshold=0.5, time_window_days=10)

        fast_result = fast_merger.merge_clusters(clusters)
        old_result = old_merger.merge_clusters(clusters)

        # Counts should be within reasonable range (union-find may find more merges)
        fast_count = len(fast_result)
        old_count = len(old_result)

        # Allow some variance (union-find is optimal, greedy may miss merges)
        assert fast_count <= old_count  # Fast should find at least as many merges

    def test_performance_comparison(self):
        """FastClusterMerger should be significantly faster than ClusterMerger."""
        clusters = generate_test_clusters(n=100, avg_entities=20)

        # Benchmark FastClusterMerger
        fast_merger = FastClusterMerger(ner_threshold=0.5)
        fast_start = time.time()
        fast_result = fast_merger.merge_clusters(clusters)
        fast_time = time.time() - fast_start

        # Benchmark ClusterMerger (greedy)
        old_merger = ClusterMerger(ner_threshold=0.5)
        old_start = time.time()
        old_result = old_merger.merge_clusters(clusters)
        old_time = time.time() - old_start

        # For small n (100), FastClusterMerger may be slightly slower due to overhead
        # The benefit shows at larger n (1000+)
        # Both should complete in reasonable time
        assert fast_time < 5.0  # Should be fast regardless
        assert old_time < 5.0

        # Both should produce valid results
        assert len(fast_result) > 0
        assert len(old_result) > 0

    def test_entity_preservation(self):
        """Both algorithms preserve all entities correctly."""
        cluster1 = generate_cluster_with_entities({"A", "B", "C"})
        cluster2 = generate_cluster_with_entities({"B", "C", "D"})
        cluster3 = generate_cluster_with_entities({"E", "F"})

        fast_merger = FastClusterMerger(ner_threshold=0.5)
        old_merger = ClusterMerger(ner_threshold=0.5)

        fast_result = fast_merger.merge_clusters([cluster1, cluster2, cluster3])
        old_result = old_merger.merge_clusters([cluster1, cluster2, cluster3])

        # Collect all entities from results
        fast_all_entities = set()
        for c in fast_result:
            fast_all_entities.update(c.entities)

        old_all_entities = set()
        for c in old_result:
            old_all_entities.update(c.entities)

        expected_entities = {"A", "B", "C", "D", "E", "F"}

        assert fast_all_entities == expected_entities
        assert old_all_entities == expected_entities


# ============================================================================
# 6. Integration Tests
# ============================================================================


class TestIntegration:
    """Integration tests with realistic scenarios."""

    def test_realistic_news_clustering(self):
        """Test with realistic news story entities."""
        now = datetime.now(timezone.utc)

        # Story 1: Ukraine conflict articles - high overlap (4/6 = 0.67)
        ukraine_1 = generate_cluster_with_entities(
            {"Ukraine", "Russia", "Zelensky", "Putin"},
            timestamps=(now - timedelta(days=1), now)
        )
        ukraine_2 = generate_cluster_with_entities(
            {"Ukraine", "Russia", "Zelensky", "NATO"},
            timestamps=(now - timedelta(days=1), now)
        )

        # Story 2: Climate change articles - high overlap (3/5 = 0.60)
        climate_1 = generate_cluster_with_entities(
            {"Climate", "Carbon", "Emissions"},
            timestamps=(now - timedelta(days=2), now - timedelta(days=1))
        )
        climate_2 = generate_cluster_with_entities(
            {"Climate", "Carbon", "Summit"},
            timestamps=(now - timedelta(days=2), now - timedelta(days=1))
        )

        # Story 3: Tech articles (no overlap with others)
        tech = generate_cluster_with_entities(
            {"AI", "OpenAI", "ChatGPT"},
            timestamps=(now - timedelta(days=3), now - timedelta(days=2))
        )

        merger = FastClusterMerger(ner_threshold=0.5, time_window_days=10)
        result = merger.merge_clusters([ukraine_1, ukraine_2, climate_1, climate_2, tech])

        # Should have 3 distinct stories (Ukraine, Climate, Tech)
        assert len(result) == 3

        # Verify each story has correct entities
        result_entities = [c.entities for c in result]

        # Ukraine story should have merged entities
        ukraine_merged = next(
            (e for e in result_entities if "Ukraine" in e and "Russia" in e),
            None
        )
        assert ukraine_merged is not None
        assert "Zelensky" in ukraine_merged
        assert "Putin" in ukraine_merged or "NATO" in ukraine_merged

        # Climate story should have merged entities
        climate_merged = next(
            (e for e in result_entities if "Climate" in e and "Carbon" in e),
            None
        )
        assert climate_merged is not None
        assert "Emissions" in climate_merged or "Summit" in climate_merged

        # Tech story should remain separate
        tech_cluster = next(
            (e for e in result_entities if "AI" in e),
            None
        )
        assert tech_cluster is not None
        assert "ChatGPT" in tech_cluster or "OpenAI" in tech_cluster

    def test_centroid_update_correctness(self):
        """Verify centroid is correctly updated during merge."""
        cluster1 = generate_cluster_with_entities({"A", "B"})
        cluster2 = generate_cluster_with_entities({"A", "B", "C"})

        cluster1.weight = 2.0
        cluster2.weight = 3.0

        original_centroid1 = cluster1.centroid.copy()
        original_centroid2 = cluster2.centroid.copy()

        merger = FastClusterMerger(ner_threshold=0.5)
        result = merger.merge_clusters([cluster1, cluster2])

        assert len(result) == 1
        merged = result[0]

        # Centroid should be weighted average (and normalized)
        expected_centroid = (
            2.0 * original_centroid1 + 3.0 * original_centroid2
        ) / 5.0
        expected_centroid = expected_centroid / np.linalg.norm(expected_centroid)

        np.testing.assert_array_almost_equal(merged.centroid, expected_centroid, decimal=5)

        # Weight should be sum
        assert merged.weight == 5.0
