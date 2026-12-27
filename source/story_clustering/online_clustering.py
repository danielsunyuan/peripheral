"""
Online Clustering Engine based on DBSTREAM methodology.

Based on Škvorc et al. findings:
- DBSTREAM alone: AMI 0.162 (poor)
- DBSTREAM + BERTopic: AMI 0.398 (better)
- DBSTREAM + BERTopic + NER merging: AMI 0.569 (best real-time approach)

Implementation uses River library for online ML when available,
with fallback to custom DBSTREAM-like implementation.
"""

import os
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

import numpy as np

from taranis_base_bot.log import logger


# Keyword extraction configuration
KEYWORD_EXTRACTION_ENABLED = os.getenv("KEYWORD_EXTRACTION_ENABLED", "true").lower() == "true"
KEYWORD_UPDATE_INTERVAL = int(os.getenv("KEYWORD_UPDATE_INTERVAL", "5"))  # Update every N articles


# Paper-derived parameters
DEFAULT_RADIUS = float(os.getenv("CLUSTER_RADIUS", "0.3"))  # Cosine distance threshold
DEFAULT_LAMBDA = float(os.getenv("CLUSTER_LAMBDA", "0.1"))  # Decay factor (10-day window)
DEFAULT_MIN_WEIGHT = float(os.getenv("CLUSTER_MIN_WEIGHT", "0.1"))  # Minimum cluster weight
TIME_WINDOW_DAYS = int(os.getenv("CLUSTER_TIME_WINDOW_DAYS", "10"))  # Story time window


@dataclass
class MicroCluster:
    """
    Represents a micro-cluster in the online clustering system.

    Micro-clusters are the basic units that get merged during post-processing.
    """
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    centroid: np.ndarray = field(default_factory=lambda: np.array([]))
    weight: float = 1.0
    article_count: int = 0
    article_ids: list[str] = field(default_factory=list)
    entities: set[str] = field(default_factory=set)  # For NER-based merging
    first_published: datetime | None = None
    last_published: datetime | None = None
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    topic_keywords: list[str] = field(default_factory=list)

    def __post_init__(self):
        if isinstance(self.centroid, list):
            self.centroid = np.array(self.centroid)

    def update_centroid(self, new_embedding: np.ndarray, learning_rate: float = 0.1):
        """Update centroid with new point using exponential moving average."""
        if len(self.centroid) == 0:
            self.centroid = new_embedding.copy()
        else:
            self.centroid = (1 - learning_rate) * self.centroid + learning_rate * new_embedding
            # Normalize
            norm = np.linalg.norm(self.centroid)
            if norm > 0:
                self.centroid = self.centroid / norm

    def add_article(
        self,
        article_id: str,
        embedding: np.ndarray,
        entities: set[str] | None = None,
        published: datetime | None = None
    ):
        """Add an article to this micro-cluster."""
        self.article_ids.append(article_id)
        self.article_count += 1
        self.weight += 1.0
        self.update_centroid(embedding)

        if entities:
            self.entities.update(entities)

        if published:
            if self.first_published is None or published < self.first_published:
                self.first_published = published
            if self.last_published is None or published > self.last_published:
                self.last_published = published

    def apply_decay(self, decay_factor: float):
        """Apply time-based decay to cluster weight."""
        self.weight *= decay_factor

    def is_active(self, min_weight: float = DEFAULT_MIN_WEIGHT) -> bool:
        """Check if cluster is still active (above minimum weight)."""
        return self.weight >= min_weight

    def time_span_days(self) -> float:
        """Get the time span of articles in this cluster."""
        if self.first_published and self.last_published:
            return (self.last_published - self.first_published).total_seconds() / 86400
        return 0.0

    def to_dict(self) -> dict[str, Any]:
        """Serialize to dictionary."""
        return {
            "id": self.id,
            "centroid": self.centroid.tolist() if len(self.centroid) > 0 else [],
            "weight": self.weight,
            "article_count": self.article_count,
            "article_ids": self.article_ids,
            "entities": list(self.entities),
            "first_published": self.first_published.isoformat() if self.first_published else None,
            "last_published": self.last_published.isoformat() if self.last_published else None,
            "topic_keywords": self.topic_keywords,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "MicroCluster":
        """Deserialize from dictionary (e.g., from API response)."""
        # Parse datetime fields
        first_published = data.get("first_published")
        if isinstance(first_published, str):
            try:
                first_published = datetime.fromisoformat(first_published.replace("Z", "+00:00"))
            except (ValueError, TypeError):
                first_published = None

        last_published = data.get("last_published")
        if isinstance(last_published, str):
            try:
                last_published = datetime.fromisoformat(last_published.replace("Z", "+00:00"))
            except (ValueError, TypeError):
                last_published = None

        # Parse entities (could be list or set)
        entities = data.get("entities", [])
        if isinstance(entities, list):
            entities = set(entities)

        return cls(
            id=data.get("id", str(uuid.uuid4())),
            centroid=np.array(data.get("centroid", [])),
            weight=data.get("weight", 1.0),
            article_count=data.get("article_count", 0),
            article_ids=list(data.get("article_ids", [])),
            entities=entities,
            first_published=first_published,
            last_published=last_published,
            topic_keywords=list(data.get("topic_keywords", [])),
        )


class OnlineClusteringEngine:
    """
    Online clustering engine using DBSTREAM-like methodology.

    Key features:
    - Density-based clustering with time decay
    - Configurable radius and decay parameters
    - NER-aware micro-cluster management
    """

    def __init__(
        self,
        radius: float = DEFAULT_RADIUS,
        decay_lambda: float = DEFAULT_LAMBDA,
        min_weight: float = DEFAULT_MIN_WEIGHT,
        time_window_days: int = TIME_WINDOW_DAYS,
        enable_keyword_extraction: bool = KEYWORD_EXTRACTION_ENABLED,
        keyword_update_interval: int = KEYWORD_UPDATE_INTERVAL
    ):
        self.radius = radius
        self.decay_lambda = decay_lambda
        self.min_weight = min_weight
        self.time_window_days = time_window_days
        self.micro_clusters: dict[str, MicroCluster] = {}
        self.last_decay_time: datetime | None = None

        # Keyword extraction configuration
        self.enable_keyword_extraction = enable_keyword_extraction
        self.keyword_update_interval = keyword_update_interval
        self._keyword_extractor = None  # Lazy initialization

        logger.info(
            f"OnlineClusteringEngine initialized: radius={radius}, "
            f"lambda={decay_lambda}, min_weight={min_weight}, "
            f"time_window={time_window_days} days, "
            f"keyword_extraction={enable_keyword_extraction}"
        )

    def _cosine_distance(self, emb1: np.ndarray, emb2: np.ndarray) -> float:
        """Compute cosine distance."""
        norm1 = np.linalg.norm(emb1)
        norm2 = np.linalg.norm(emb2)
        if norm1 == 0 or norm2 == 0:
            return 1.0
        similarity = np.dot(emb1, emb2) / (norm1 * norm2)
        return 1.0 - float(similarity)

    def _apply_time_decay(self, current_time: datetime | None = None):
        """Apply time-based decay to all clusters."""
        if current_time is None:
            current_time = datetime.now(timezone.utc)
        elif current_time.tzinfo is None:
            # Make naive datetime timezone-aware (assume UTC)
            current_time = current_time.replace(tzinfo=timezone.utc)

        if self.last_decay_time is None:
            self.last_decay_time = current_time
            return

        # Calculate time delta in days
        delta_days = (current_time - self.last_decay_time).total_seconds() / 86400

        if delta_days < 0.01:  # Less than ~15 minutes, skip decay
            return

        # Decay factor: e^(-lambda * delta_t)
        decay = np.exp(-self.decay_lambda * delta_days)

        # Apply decay to all clusters
        for cluster in list(self.micro_clusters.values()):
            cluster.apply_decay(decay)

            # Remove inactive clusters
            if not cluster.is_active(self.min_weight):
                del self.micro_clusters[cluster.id]
                logger.debug(f"Removed inactive cluster {cluster.id}")

        self.last_decay_time = current_time

    def _get_keyword_extractor(self):
        """Lazy initialization of keyword extractor."""
        if self._keyword_extractor is None and self.enable_keyword_extraction:
            try:
                from story_clustering.keyword_extraction import KeywordExtractor
                self._keyword_extractor = KeywordExtractor()
                logger.info("KeywordExtractor initialized")
            except ImportError as e:
                logger.warning(f"Failed to import KeywordExtractor: {e}")
                self.enable_keyword_extraction = False
        return self._keyword_extractor

    def _update_cluster_keywords(self, cluster: MicroCluster) -> None:
        """
        Update keywords for a cluster.

        Called periodically after cluster updates (every N articles).
        """
        if not self.enable_keyword_extraction:
            return

        extractor = self._get_keyword_extractor()
        if extractor is None:
            return

        try:
            keywords = extractor.extract_keywords(cluster)
            cluster.topic_keywords = keywords
            logger.debug(f"Updated keywords for cluster {cluster.id}: {keywords}")
        except Exception as e:
            logger.warning(f"Failed to extract keywords for cluster {cluster.id}: {e}")

    def _should_update_keywords(self, cluster: MicroCluster) -> bool:
        """
        Determine if cluster keywords should be updated.

        Updates every N articles (configurable interval).
        """
        if not self.enable_keyword_extraction:
            return False

        # Update if:
        # 1. Cluster has no keywords yet, OR
        # 2. Article count is a multiple of update interval
        return (
            not cluster.topic_keywords or
            cluster.article_count % self.keyword_update_interval == 0
        )

    def _find_nearest_cluster(self, embedding: np.ndarray) -> tuple[MicroCluster | None, float]:
        """Find the nearest micro-cluster to the given embedding."""
        nearest_cluster = None
        min_distance = float("inf")

        for cluster in self.micro_clusters.values():
            if len(cluster.centroid) == 0:
                continue

            distance = self._cosine_distance(embedding, cluster.centroid)

            if distance < min_distance:
                min_distance = distance
                nearest_cluster = cluster

        return nearest_cluster, min_distance

    def process_article(
        self,
        article_id: str,
        embedding: np.ndarray,
        entities: set[str] | None = None,
        published: datetime | None = None
    ) -> str:
        """
        Process a single article and assign it to a micro-cluster.

        Returns the cluster ID the article was assigned to.
        """
        # Apply time decay before processing
        self._apply_time_decay(published or datetime.now(timezone.utc))

        # Find nearest cluster
        nearest_cluster, distance = self._find_nearest_cluster(embedding)

        if nearest_cluster is not None and distance <= self.radius:
            # Check time window constraint
            if nearest_cluster.last_published and published:
                time_diff = abs((published - nearest_cluster.last_published).days)
                if time_diff > self.time_window_days:
                    # Too old, create new cluster
                    logger.debug(f"Article {article_id} outside time window, creating new cluster")
                    nearest_cluster = None

        if nearest_cluster is not None and distance <= self.radius:
            # Add to existing cluster
            nearest_cluster.add_article(article_id, embedding, entities, published)
            logger.debug(f"Added article {article_id} to cluster {nearest_cluster.id} (distance={distance:.4f})")

            # Update keywords if needed
            if self._should_update_keywords(nearest_cluster):
                self._update_cluster_keywords(nearest_cluster)

            return nearest_cluster.id
        else:
            # Create new micro-cluster
            new_cluster = MicroCluster(
                centroid=embedding.copy(),
                article_count=1,
                article_ids=[article_id],
                entities=entities or set(),
                first_published=published,
                last_published=published,
            )
            self.micro_clusters[new_cluster.id] = new_cluster
            logger.debug(f"Created new cluster {new_cluster.id} for article {article_id}")

            # Extract initial keywords for new cluster
            if self.enable_keyword_extraction:
                self._update_cluster_keywords(new_cluster)

            return new_cluster.id

    def process_batch(
        self,
        articles: list[dict[str, Any]],
        embeddings: np.ndarray,
        batch_entities: list[set[str]] | None = None
    ) -> dict[str, str]:
        """
        Process a batch of articles.

        Args:
            articles: List of article dicts with 'id' and optionally 'published'
            embeddings: Array of embeddings (one per article)
            batch_entities: List of entity sets (one per article)

        Returns:
            Dict mapping article_id -> cluster_id
        """
        assignments = {}

        for i, article in enumerate(articles):
            # Use _internal_id if present (for item-level clustering)
            # Fall back to regular id for backward compatibility
            article_id = article.get("_internal_id") or article.get("id") or str(uuid.uuid4())
            embedding = embeddings[i] if i < len(embeddings) else np.zeros(1024)
            entities = batch_entities[i] if batch_entities and i < len(batch_entities) else None

            # Parse published date
            published = None
            if pub_str := article.get("published"):
                try:
                    if isinstance(pub_str, datetime):
                        published = pub_str
                    elif isinstance(pub_str, str):
                        published = datetime.fromisoformat(pub_str.replace("Z", "+00:00"))
                except (ValueError, TypeError):
                    published = datetime.now(timezone.utc)

            cluster_id = self.process_article(article_id, embedding, entities, published)
            assignments[article_id] = cluster_id

        return assignments

    def get_clusters(self) -> list[MicroCluster]:
        """Get all active micro-clusters."""
        return list(self.micro_clusters.values())

    def get_cluster_assignments(self) -> dict[str, list[str]]:
        """Get cluster ID -> article IDs mapping."""
        return {
            cluster.id: cluster.article_ids
            for cluster in self.micro_clusters.values()
        }

    def get_event_clusters(self) -> list[list[str]]:
        """Get list of article ID lists (for compatibility with existing API)."""
        return [
            cluster.article_ids
            for cluster in self.micro_clusters.values()
            if cluster.article_count > 0
        ]

    def reset(self):
        """Reset all clusters."""
        self.micro_clusters = {}
        self.last_decay_time = None

    def load_clusters(self, clusters_data: list[dict[str, Any]]) -> int:
        """
        Load clusters from API data (for incremental mode).

        Args:
            clusters_data: List of cluster dicts from Core API

        Returns:
            Number of clusters loaded
        """
        loaded = 0
        for data in clusters_data:
            try:
                cluster = MicroCluster.from_dict(data)
                self.micro_clusters[cluster.id] = cluster
                loaded += 1
            except Exception as e:
                logger.warning(f"Failed to load cluster {data.get('id', 'unknown')}: {e}")

        logger.info(f"Loaded {loaded} existing clusters for incremental processing")
        return loaded

    def get_modified_clusters(self, original_ids: set[str]) -> tuple[list[dict], list[dict]]:
        """
        Get new and modified clusters since loading.

        Args:
            original_ids: Set of cluster IDs that were loaded from API

        Returns:
            Tuple of (new_clusters, updated_clusters) as dicts
        """
        new_clusters = []
        updated_clusters = []

        for cluster_id, cluster in self.micro_clusters.items():
            cluster_dict = cluster.to_dict()

            if cluster_id not in original_ids:
                # This is a new cluster
                new_clusters.append(cluster_dict)
            else:
                # This is an existing cluster - check if it was modified
                # For now, assume all existing clusters with new articles were modified
                updated_clusters.append(cluster_dict)

        return new_clusters, updated_clusters

    def stats(self) -> dict[str, Any]:
        """Get clustering statistics."""
        clusters = list(self.micro_clusters.values())
        sizes = [c.article_count for c in clusters]

        return {
            "num_clusters": len(clusters),
            "total_articles": sum(sizes),
            "avg_cluster_size": np.mean(sizes) if sizes else 0,
            "max_cluster_size": max(sizes) if sizes else 0,
            "singleton_clusters": sum(1 for s in sizes if s == 1),
        }
