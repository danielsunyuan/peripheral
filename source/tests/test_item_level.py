import numpy as np
from datetime import datetime, timedelta

class TestPostOptimization:
    """Tests for the post-clustering optimization."""

    def test_outlier_detector_initialization(self):
        """Test outlier detector initializes correctly."""
        from story_clustering.post_optimization import OutlierDetector

        detector = OutlierDetector()
        assert detector.distance_threshold > 0

    def test_cluster_merger_initialization(self):
        """Test cluster merger initializes correctly."""
        from story_clustering.post_optimization import ClusterMerger

        merger = ClusterMerger()
        assert merger.ner_threshold > 0
        assert merger.time_window_days > 0

    def test_jaccard_similarity(self):
        """Test Jaccard similarity computation."""
        from story_clustering.post_optimization import jaccard_similarity

        set1 = {"Ukraine", "NATO", "Zelensky"}
        set2 = {"Ukraine", "NATO", "Biden"}
        set3 = {"Climate", "CO2", "Summit"}

        sim_overlap = jaccard_similarity(set1, set2)
        sim_no_overlap = jaccard_similarity(set1, set3)

        assert sim_overlap > sim_no_overlap
        assert sim_overlap > 0.4  # Significant overlap
        assert sim_no_overlap == 0.0  # No overlap

    def test_cluster_merging(self):
        """Test that similar clusters get merged."""
        from story_clustering.post_optimization import ClusterMerger
        from story_clustering.online_clustering import MicroCluster

        merger = ClusterMerger(ner_threshold=0.3)

        # Create two clusters with overlapping entities
        cluster1 = MicroCluster(
            centroid=np.random.randn(1024),
            article_ids=["a1"],
            entities={"Ukraine", "NATO", "Military"},
            first_published=datetime.now(),
            last_published=datetime.now(),
        )

        cluster2 = MicroCluster(
            centroid=np.random.randn(1024),
            article_ids=["a2"],
            entities={"Ukraine", "NATO", "Weapons"},
            first_published=datetime.now(),
            last_published=datetime.now(),
        )

        # Non-overlapping cluster
        cluster3 = MicroCluster(
            centroid=np.random.randn(1024),
            article_ids=["a3"],
            entities={"Climate", "Carbon", "Summit"},
            first_published=datetime.now(),
            last_published=datetime.now(),
        )

        merged = merger.merge_clusters([cluster1, cluster2, cluster3])

        # cluster1 and cluster2 should merge, cluster3 stays separate
        assert len(merged) == 2
