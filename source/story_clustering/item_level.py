"""
Item-Level Clustering Model - Main entry point.

Implements the methodology from Škvorc et al. "Real-time News Story Identification"
with the following key components:

1. BGE-M3 Embeddings for text representation
2. Online DBSTREAM-like clustering with time decay
3. NER-based post-clustering optimization (outlier detection + merging)

This replaces the Louvain model for improved clustering that preserves
NewsItem-level enrichment data.
"""

import os
import re
from typing import Any

import numpy as np

from taranis_base_bot.log import logger
from story_clustering.embeddings_db import DatabaseEmbeddingService as EmbeddingService
from story_clustering.online_clustering import OnlineClusteringEngine
from story_clustering.post_optimization import PostClusteringOptimizer


class ItemLevel:
    """
    Item-level clustering model following Škvorc et al. methodology.

    Key improvements over Louvain model:
    - Operates on individual NewsItems instead of Stories
    - Preserves all enrichment data during clustering
    - Uses NER for better outlier detection and cluster merging
    - Implements time-based decay for story windows
    """

    model_name = "item_level_clustering_bge_m3"

    def __init__(self):
        # Load embedding service
        self.embedding_service = EmbeddingService()

        # Initialize clustering engine
        self.clustering_engine = OnlineClusteringEngine()

        # Initialize post-processing optimizer
        self.post_optimizer = PostClusteringOptimizer()

        # Configuration
        self.include_subclusters = os.getenv("INCLUDE_SUBCLUSTERS", "true").lower() == "true"
        self.use_ner_optimization = os.getenv("USE_NER_OPTIMIZATION", "true").lower() == "true"

        logger.info(
            f"ItemLevel model initialized: "
            f"include_subclusters={self.include_subclusters}, "
            f"use_ner_optimization={self.use_ner_optimization}"
        )

    def predict(
        self,
        stories: list[dict],
        existing_clusters: list[dict] | None = None,
        incremental: bool = False,
    ) -> dict[str, Any]:
        """
        Cluster news items from stories.

        This method maintains API compatibility with the existing story_bot.py
        while implementing the new item-level clustering approach.

        Args:
            stories: List of story dicts, each containing 'news_items'
            existing_clusters: Optional list of existing cluster dicts from Core API
            incremental: If True, load existing clusters and track modifications

        Returns:
            Dict with 'cluster_ids' containing 'event_clusters'
            In incremental mode, also includes 'cluster_updates' with new/updated clusters
        """
        if not stories:
            return {"cluster_ids": {"event_clusters": []}, "message": "No stories provided"}

        # Extract all news items from stories
        all_items, item_to_story = self._extract_news_items(stories)

        if not all_items:
            return {"cluster_ids": {"event_clusters": []}, "message": "No news items found"}

        mode_str = "incremental" if incremental else "batch"
        logger.info(f"Processing {len(all_items)} news items from {len(stories)} stories (mode={mode_str})")

        # Step 1: Load existing clusters or reset (incremental vs batch mode)
        original_cluster_ids: set[str] = set()
        if incremental and existing_clusters:
            # Incremental mode: load existing clusters, don't reset
            loaded = self.clustering_engine.load_clusters(existing_clusters)
            original_cluster_ids = {c.get("id", "") for c in existing_clusters if c.get("id")}
            logger.info(f"Loaded {loaded} existing clusters for incremental processing")
        else:
            # Batch mode: fresh start
            self.clustering_engine.reset()

        # Step 2: Generate embeddings
        embeddings = self._generate_embeddings(all_items)

        # Step 3: Extract entities for NER-based optimization
        entities_list = self._extract_entities(all_items, stories, item_to_story)

        # Step 4: Run online clustering
        self.clustering_engine.process_batch(all_items, embeddings, entities_list)

        # Step 5: Post-clustering optimization
        if self.use_ner_optimization:
            clusters = self.clustering_engine.get_clusters()
            optimized_clusters, outlier_ids = self.post_optimizer.optimize(clusters)

            # Convert back to story-level clusters for API compatibility
            event_clusters = self._clusters_to_story_clusters(optimized_clusters, item_to_story)
        else:
            event_clusters = self._clusters_to_story_clusters(
                self.clustering_engine.get_clusters(),
                item_to_story
            )

        # Step 5.5: Headline similarity gate — split clusters where items
        # share no specific headline tokens (fixes same-source boilerplate clustering)
        pre_gate = len(event_clusters)
        event_clusters = self._headline_similarity_gate(event_clusters, all_items, item_to_story)
        split_count = len(event_clusters) - pre_gate
        if split_count > 0:
            logger.info(f"Headline gate split {split_count} clusters ({pre_gate} → {len(event_clusters)})")

        # Build response
        stats = self.clustering_engine.stats()
        message = (
            f"Item-level clustering complete ({mode_str}): "
            f"{len(all_items)} items -> {len(event_clusters)} clusters "
            f"(avg size: {stats['avg_cluster_size']:.1f}, "
            f"singletons: {stats['singleton_clusters']})"
        )

        result = {
            "cluster_ids": {"event_clusters": event_clusters},
            "message": message,
        }

        # Add subclusters if enabled (for additional granularity)
        if self.include_subclusters:
            result["cluster_ids"]["event_subclusters"] = self._generate_subclusters(event_clusters)

        # In incremental mode, return cluster updates for persistence
        if incremental:
            new_clusters, updated_clusters = self.clustering_engine.get_modified_clusters(original_cluster_ids)
            result["cluster_updates"] = {
                "new": new_clusters,
                "updated": updated_clusters,
            }
            logger.info(f"Cluster updates: {len(new_clusters)} new, {len(updated_clusters)} updated")

        return result

    def _extract_news_items(
        self,
        stories: list[dict]
    ) -> tuple[list[dict], dict[str, str]]:
        """
        Extract all news items from stories.

        Each item is given a unique internal ID to handle cases where
        multiple stories contain the same news_item_id (test data edge case).

        Returns:
            tuple: (list of news items with internal_id, mapping from internal_id to story_id)
        """
        all_items = []
        item_to_story = {}

        for story in stories:
            story_id = story.get("id", "")
            news_items = story.get("news_items", [])

            for idx, item in enumerate(news_items):
                # Create a unique internal ID to handle duplicate news_item_ids
                # This can happen in test data or when same article is in multiple stories
                internal_id = f"{story_id}:{item.get('id', idx)}"

                # Create a copy with the internal ID
                item_with_id = dict(item)
                item_with_id["_internal_id"] = internal_id
                item_with_id["_story_id"] = story_id

                all_items.append(item_with_id)
                item_to_story[internal_id] = story_id

        return all_items, item_to_story

    def _generate_embeddings(self, items: list[dict]) -> np.ndarray:
        """Generate embeddings for all news items."""
        logger.debug(f"Generating embeddings for {len(items)} items")
        return self.embedding_service.embed_news_items(items)

    # ── Headline similarity gate ─────────────────────────────────────────
    # Stopwords that don't contribute to event identity
    _STOP_WORDS = frozenset({
        "the", "a", "an", "in", "on", "at", "to", "for", "of", "with", "by",
        "from", "is", "are", "was", "were", "be", "been", "has", "have", "had",
        "and", "or", "but", "not", "no", "as", "its", "it", "this", "that",
        "will", "would", "could", "should", "may", "can", "do", "does", "did",
        "says", "said", "after", "over", "new", "more", "out", "up",
    })

    @staticmethod
    def _headline_tokens(title: str) -> set[str]:
        """Extract meaningful tokens from a headline for similarity comparison.

        Returns lowercase tokens that are:
        - Not stopwords
        - At least 3 characters
        - Alphanumeric (strips punctuation/emoji)
        """
        if not title:
            return set()
        # Tokenize on non-alphanumeric (preserves unicode for Cyrillic/Arabic)
        tokens = re.split(r'[^\w]+', title.lower())
        return {
            t for t in tokens
            if t and len(t) >= 3 and t not in ItemLevel._STOP_WORDS
        }

    def _headline_similarity_gate(
        self,
        clusters: list[list[str]],
        items: list[dict],
        item_to_story: dict[str, str],
    ) -> list[list[str]]:
        """Split clusters where items share insufficient headline tokens.

        For each multi-item cluster, compute pairwise headline Jaccard similarity.
        If any pair scores below threshold, split the cluster into sub-groups
        of items that DO share headline tokens.

        This catches the "same source, same hour, different topic" failure mode
        where boilerplate text causes false clustering.
        """
        MIN_JACCARD = 0.1  # At least 10% token overlap required
        MIN_SHARED_TOKENS = 1  # At least 1 meaningful shared token

        # Build story_id -> title mapping
        story_titles: dict[str, str] = {}
        for item in items:
            story_id = item.get("_story_id", "")
            title = item.get("title", "") or ""
            if story_id and title:
                story_titles[story_id] = title

        result_clusters: list[list[str]] = []

        for cluster in clusters:
            if len(cluster) <= 1:
                result_clusters.append(cluster)
                continue

            # Get headline tokens for each story in cluster
            cluster_tokens: list[tuple[str, set[str]]] = []
            for story_id in cluster:
                title = story_titles.get(story_id, "")
                tokens = self._headline_tokens(title)
                cluster_tokens.append((story_id, tokens))

            # Check all pairs — if any pair has no overlap, consider splitting
            needs_split = False
            for i in range(len(cluster_tokens)):
                for j in range(i + 1, len(cluster_tokens)):
                    _, tokens_a = cluster_tokens[i]
                    _, tokens_b = cluster_tokens[j]

                    if not tokens_a or not tokens_b:
                        continue  # Can't judge if no title (Telegram posts)

                    shared = tokens_a & tokens_b
                    union = tokens_a | tokens_b
                    jaccard = len(shared) / len(union) if union else 0

                    if len(shared) < MIN_SHARED_TOKENS and jaccard < MIN_JACCARD:
                        needs_split = True
                        break
                if needs_split:
                    break

            if not needs_split:
                result_clusters.append(cluster)
                continue

            # Split: group items by connected headline similarity
            # Simple greedy: first item seeds a group, subsequent items join
            # if they share tokens with ANY item in the group
            groups: list[list[str]] = []
            for story_id, tokens in cluster_tokens:
                placed = False
                for group in groups:
                    # Check if this item shares tokens with any item in group
                    for existing_id in group:
                        existing_tokens = dict(cluster_tokens).get(existing_id, set())
                        if not existing_tokens:
                            # No title (Telegram) — allow grouping
                            placed = True
                            group.append(story_id)
                            break
                        shared = tokens & existing_tokens
                        if len(shared) >= MIN_SHARED_TOKENS:
                            placed = True
                            group.append(story_id)
                            break
                    if placed:
                        break
                if not placed:
                    groups.append([story_id])

            result_clusters.extend(groups)

        return result_clusters

    def _extract_entities(
        self,
        items: list[dict],
        stories: list[dict],
        item_to_story: dict[str, str]
    ) -> list[set[str]]:
        """
        Extract entities for each news item.

        Uses story-level tags when available (from NLP Bot).
        """
        # Build story ID -> tags mapping
        story_tags: dict[str, set[str]] = {}
        for story in stories:
            story_id = story.get("id", "")
            tags = story.get("tags", {})
            if isinstance(tags, dict):
                # Tags format: {"entity_name": {"tag_type": "PER", ...}}
                story_tags[story_id] = set(tags.keys())
            elif isinstance(tags, list):
                # Alternative format: [{"name": "entity_name", ...}]
                story_tags[story_id] = {t.get("name", "") for t in tags if t.get("name")}
            else:
                story_tags[story_id] = set()

        # Map entities to items
        entities_list = []
        empty_count = 0
        for item in items:
            item_id = item.get("_internal_id", "")
            story_id = item_to_story.get(item_id, "")
            entities = story_tags.get(story_id, set())
            if not entities:
                empty_count += 1
            entities_list.append(entities)

        if empty_count > 0:
            logger.debug(f"Entity extraction: {empty_count}/{len(items)} items have no entities")
            if empty_count == len(items) and len(items) > 0:
                logger.warning("All items have empty entities - NER optimization will be bypassed")

        return entities_list

    def _clusters_to_story_clusters(
        self,
        clusters: list,
        item_to_story: dict[str, str]
    ) -> list[list[str]]:
        """
        Convert item-level clusters to story-level clusters.

        This maintains backward compatibility with the existing API
        which expects story IDs, not news item IDs.
        """
        event_clusters = []

        for cluster in clusters:
            # Get unique story IDs from this cluster's items
            story_ids = set()
            for item_id in cluster.article_ids:
                if story_id := item_to_story.get(item_id):
                    story_ids.add(story_id)

            if story_ids:
                event_clusters.append(list(story_ids))

        return event_clusters

    def _generate_subclusters(
        self,
        event_clusters: list[list[str]]
    ) -> list[list[list[str]]]:
        """
        Generate subclusters for additional granularity.

        Currently returns each cluster as a single subcluster.
        Future enhancement: apply secondary clustering within large clusters.
        """
        return [[[story_id] for story_id in cluster] for cluster in event_clusters]


# Convenience functions for direct usage


def create_item_level_clusterer() -> ItemLevel:
    """Factory function to create an ItemLevel clusterer."""
    return ItemLevel()


def cluster_stories(stories: list[dict]) -> dict[str, Any]:
    """
    Convenience function to cluster stories without creating a persistent instance.

    For production use, prefer creating a single ItemLevel instance and reusing it.
    """
    clusterer = create_item_level_clusterer()
    return clusterer.predict(stories)
