"""
MicroCluster model for incremental story clustering.

Represents persistent micro-clusters used by the Story Bot for online clustering.
Based on DBSTREAM methodology with time decay and entity-based merging.
"""

import uuid
from datetime import datetime, timedelta, timezone
from typing import Any

from pgvector.sqlalchemy import Vector
from sqlalchemy import Table, ForeignKey, text
from sqlalchemy.dialects.postgresql import UUID, ARRAY
from sqlalchemy.orm import Mapped
from sqlalchemy.sql import Select

from core.log import logger
from core.managers.db_manager import db
from core.model.base_model import BaseModel


# Junction table for micro_cluster <-> news_item relationship
micro_cluster_article = Table(
    "micro_cluster_article",
    db.metadata,
    db.Column("cluster_id", db.String(64).with_variant(UUID(as_uuid=True), "postgresql"),
              ForeignKey("micro_cluster.id", ondelete="CASCADE"), primary_key=True),
    db.Column("news_item_id", db.String(64), primary_key=True),
    db.Column("story_id", db.String(64)),
    db.Column("added_at", db.DateTime(timezone=True), default=lambda: datetime.now(timezone.utc)),
)

# Junction table for micro_cluster <-> entity relationship
micro_cluster_entity = Table(
    "micro_cluster_entity",
    db.metadata,
    db.Column("cluster_id", db.String(64).with_variant(UUID(as_uuid=True), "postgresql"),
              ForeignKey("micro_cluster.id", ondelete="CASCADE"), primary_key=True),
    db.Column("entity_name", db.String(512), primary_key=True),
)


class MicroCluster(BaseModel):
    """
    Persistent micro-cluster for online story clustering.

    Micro-clusters are the fundamental units of the DBSTREAM-based clustering algorithm.
    They maintain:
    - Centroid: Vector representation of the cluster center
    - Weight: Time-decayed importance score
    - Article associations: Via junction table
    - Entity tracking: Named entities for semantic merging
    - Temporal metadata: Creation and publication time ranges
    """
    __tablename__ = "micro_cluster"

    id: Mapped[uuid.UUID] = db.Column(
        db.String(64).with_variant(UUID(as_uuid=True), "postgresql"),
        primary_key=True, default=uuid.uuid4
    )
    centroid: Mapped[list[float]] = db.Column(
        db.JSON().with_variant(Vector(1024), "postgresql"), nullable=False
    )  # BGE-M3 embedding dimension
    weight: Mapped[float] = db.Column(db.Float, nullable=False, default=1.0)
    article_count: Mapped[int] = db.Column(db.Integer, nullable=False, default=0)
    is_active: Mapped[bool] = db.Column(db.Boolean, nullable=False, default=True)

    # Temporal tracking
    first_published: Mapped[datetime | None] = db.Column(db.DateTime(timezone=True), nullable=True)
    last_published: Mapped[datetime | None] = db.Column(db.DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = db.Column(db.DateTime(timezone=True), nullable=False, default=lambda: datetime.now(timezone.utc))
    updated_at: Mapped[datetime] = db.Column(db.DateTime(timezone=True), nullable=False, default=lambda: datetime.now(timezone.utc))

    # Topic representation
    topic_keywords: Mapped[list[str]] = db.Column(
        db.JSON().with_variant(ARRAY(db.Text), "postgresql"), nullable=False, default=list
    )
    merge_count: Mapped[int] = db.Column(db.Integer, nullable=False, default=0)

    def __init__(
        self,
        centroid: list[float],
        weight: float = 1.0,
        article_count: int = 0,
        is_active: bool = True,
        first_published: datetime | None = None,
        last_published: datetime | None = None,
        topic_keywords: list[str] | None = None,
        merge_count: int = 0,
        id: uuid.UUID | None = None,
    ):
        self.id = id or uuid.uuid4()
        self.centroid = centroid
        self.weight = weight
        self.article_count = article_count
        self.is_active = is_active
        self.first_published = first_published
        self.last_published = last_published
        self.topic_keywords = topic_keywords or []
        self.merge_count = merge_count
        self.created_at = datetime.now(timezone.utc)
        self.updated_at = datetime.now(timezone.utc)

    def get_article_ids(self) -> list[str]:
        """Get article IDs from junction table."""
        result = db.session.execute(
            db.select(micro_cluster_article.c.news_item_id).where(
                micro_cluster_article.c.cluster_id == self.id
            )
        )
        return [row[0] for row in result]

    def get_entities(self) -> list[str]:
        """Get entity names from junction table."""
        result = db.session.execute(
            db.select(micro_cluster_entity.c.entity_name).where(
                micro_cluster_entity.c.cluster_id == self.id
            )
        )
        return [row[0] for row in result]

    def to_bot_dict(self) -> dict[str, Any]:
        """
        Serialize cluster for bot API communication.

        Returns dict suitable for Story Bot clustering service consumption.
        """
        # Convert numpy array to native Python list for JSON serialization
        if isinstance(self.centroid, list):
            centroid = self.centroid
        elif hasattr(self.centroid, 'tolist'):
            centroid = self.centroid.tolist()  # numpy.ndarray -> native floats
        else:
            centroid = list(self.centroid)

        return {
            "id": str(self.id),
            "centroid": centroid,
            "weight": self.weight,
            "article_count": self.article_count,
            "article_ids": self.get_article_ids(),
            "entities": self.get_entities(),
            "first_published": self.first_published.isoformat() if self.first_published else None,
            "last_published": self.last_published.isoformat() if self.last_published else None,
            "topic_keywords": self.topic_keywords or [],
        }

    def to_dict(self) -> dict[str, Any]:
        """Standard dictionary representation."""
        # Convert numpy array to native Python list for JSON serialization
        if isinstance(self.centroid, list):
            centroid = self.centroid
        elif hasattr(self.centroid, 'tolist'):
            centroid = self.centroid.tolist()  # numpy.ndarray -> native floats
        else:
            centroid = list(self.centroid)

        return {
            "id": str(self.id),
            "centroid": centroid,
            "weight": self.weight,
            "article_count": self.article_count,
            "is_active": self.is_active,
            "article_ids": self.get_article_ids(),
            "entities": self.get_entities(),
            "topic_keywords": self.topic_keywords or [],
            "first_published": self.first_published.isoformat() if self.first_published else None,
            "last_published": self.last_published.isoformat() if self.last_published else None,
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "updated_at": self.updated_at.isoformat() if self.updated_at else None,
            "merge_count": self.merge_count,
        }

    @classmethod
    def get_active_clusters(cls, time_window_days: int = 10) -> list["MicroCluster"]:
        """
        Get all active clusters within the specified time window.

        Args:
            time_window_days: Maximum age in days for clusters to be considered active

        Returns:
            List of MicroCluster objects still within the time window
        """
        cutoff_time = datetime.now(timezone.utc) - timedelta(days=time_window_days)

        query = db.select(cls).filter(
            cls.is_active == True,  # noqa: E712
            cls.last_published >= cutoff_time
        ).order_by(cls.last_published.desc())

        return list(db.session.execute(query).scalars().all())

    @classmethod
    def upsert_from_bot(cls, cluster_data: dict[str, Any]) -> "MicroCluster":
        """
        Create or update a cluster from bot response data.

        Args:
            cluster_data: Dict containing cluster information from bot API

        Returns:
            MicroCluster instance (new or updated)
        """
        cluster_id = cluster_data.get("id")

        # Parse datetime fields
        first_published = cls._parse_datetime(cluster_data.get("first_published"))
        last_published = cls._parse_datetime(cluster_data.get("last_published"))

        # Get or create cluster
        existing = None
        if cluster_id:
            try:
                cluster_uuid = uuid.UUID(cluster_id) if isinstance(cluster_id, str) else cluster_id
                existing = cls.get(cluster_uuid)
            except (ValueError, TypeError):
                pass

        if existing:
            # Update existing cluster
            if "centroid" in cluster_data:
                existing.centroid = cluster_data["centroid"]
            existing.weight = cluster_data.get("weight", existing.weight)
            # NOTE: Do NOT trust article_count from bot response - will sync after article updates
            existing.topic_keywords = cluster_data.get("topic_keywords", existing.topic_keywords)
            existing.first_published = first_published or existing.first_published
            existing.last_published = last_published or existing.last_published
            existing.updated_at = datetime.now(timezone.utc)

            cluster = existing
            logger.debug(f"Updated micro-cluster {cluster_id}")
        else:
            # Create new cluster with article_count=0 (will sync after article insertion)
            cluster = cls(
                centroid=cluster_data.get("centroid", [0.0] * 1024),
                weight=cluster_data.get("weight", 1.0),
                article_count=0,  # Initialize to 0, sync after article insertion
                topic_keywords=cluster_data.get("topic_keywords", []),
                first_published=first_published,
                last_published=last_published,
                is_active=True,
            )
            db.session.add(cluster)
            db.session.flush()  # Get the ID
            logger.debug(f"Created micro-cluster {cluster.id}")

        # Update article associations
        affected_clusters = set()
        if article_ids := cluster_data.get("article_ids"):
            affected_clusters = cls._update_cluster_articles(cluster, article_ids, cluster_data.get("story_id"))

        # Update entity associations
        if entities := cluster_data.get("entities"):
            cls._update_cluster_entities(cluster, entities)

        # CRITICAL: Sync article_count from junction table (single source of truth)
        cluster.article_count = cls._sync_article_count(cluster.id)
        logger.debug(f"Synced article_count for cluster {cluster.id}: {cluster.article_count}")

        # CRITICAL FIX: Sync article_count for clusters that LOST articles during reassignment
        if affected_clusters:
            logger.debug(f"Syncing article_count for {len(affected_clusters)} clusters that lost articles")
            for affected_id in affected_clusters:
                try:
                    affected_cluster = cls.get(affected_id)
                    if affected_cluster:
                        affected_cluster.article_count = cls._sync_article_count(affected_id)
                        affected_cluster.updated_at = datetime.now(timezone.utc)
                        logger.debug(f"Synced article_count for affected cluster {affected_id}: {affected_cluster.article_count}")
                except Exception as e:
                    logger.error(f"Failed to sync article_count for affected cluster {affected_id}: {e}")

        return cluster

    @classmethod
    def _update_cluster_articles(cls, cluster: "MicroCluster", article_ids: list[str], story_id: str | None = None) -> set[uuid.UUID]:
        """
        Update cluster article associations.

        IMPORTANT: Each article can only belong to ONE cluster. This method uses
        INSERT...ON CONFLICT DO UPDATE to reassign articles to the new cluster.

        A UNIQUE index on news_item_id enforces that each article can only exist
        in one cluster at a time (database-level protection against duplicates).

        Returns:
            Set of cluster IDs that lost articles due to reassignment (need article_count sync)
        """
        if not article_ids:
            return set()

        from sqlalchemy.dialects.postgresql import insert as pg_insert

        # CRITICAL FIX: Track which clusters currently have these articles
        # When articles are reassigned, we need to sync those clusters' article_counts
        affected_clusters = set()

        # Query existing cluster assignments for these articles
        existing_assignments = db.session.execute(
            db.select(micro_cluster_article.c.cluster_id)
            .where(micro_cluster_article.c.news_item_id.in_(article_ids))
        ).fetchall()

        for row in existing_assignments:
            if row[0] != cluster.id:  # Only track clusters that will LOSE articles
                affected_clusters.add(row[0])

        now = datetime.now(timezone.utc)
        for article_id in article_ids:
            # Use ON CONFLICT to update existing assignments
            # This reassigns articles to the new cluster if they already exist
            stmt = pg_insert(micro_cluster_article).values(
                cluster_id=cluster.id,
                news_item_id=article_id,
                story_id=story_id or "",
                added_at=now
            ).on_conflict_do_update(
                index_elements=["news_item_id"],
                set_={
                    "cluster_id": cluster.id,
                    "story_id": story_id or "",
                    "added_at": now
                }
            )
            db.session.execute(stmt)

        return affected_clusters

    @classmethod
    def _update_cluster_entities(cls, cluster: "MicroCluster", entities: list[str]) -> None:
        """Update cluster entity associations."""
        # Delete existing
        db.session.execute(
            micro_cluster_entity.delete().where(micro_cluster_entity.c.cluster_id == cluster.id)
        )
        # Insert new
        for entity in entities:
            db.session.execute(
                micro_cluster_entity.insert().values(
                    cluster_id=cluster.id,
                    entity_name=entity
                )
            )

    @classmethod
    def bulk_upsert_from_bot(cls, clusters_data: list[dict[str, Any]]) -> int:
        """
        Bulk upsert multiple clusters from bot response.

        Args:
            clusters_data: List of cluster dictionaries from bot API

        Returns:
            Number of clusters processed
        """
        count = 0
        for cluster_data in clusters_data:
            try:
                cls.upsert_from_bot(cluster_data)
                count += 1
            except Exception as e:
                logger.error(f"Failed to upsert cluster {cluster_data.get('id')}: {e}")

        db.session.commit()
        logger.info(f"Bulk upserted {count} micro-clusters")
        return count

    @classmethod
    def _sync_article_count(cls, cluster_id: uuid.UUID) -> int:
        """
        Synchronize article_count from micro_cluster_article junction table.

        This is the single source of truth for article counts. Always query
        the junction table rather than trusting in-memory or bot response values.

        Args:
            cluster_id: Cluster UUID

        Returns:
            Actual count of articles in junction table (0 if none found)
        """
        if cluster_id is None:
            logger.warning("_sync_article_count called with None cluster_id")
            return 0

        try:
            result = db.session.execute(
                db.select(db.func.count(micro_cluster_article.c.news_item_id))
                .where(micro_cluster_article.c.cluster_id == cluster_id)
            ).scalar()

            count = result or 0
            logger.debug(f"Synced article_count for cluster {cluster_id}: {count}")
            return count

        except Exception as e:
            logger.error(f"Failed to sync article_count for cluster {cluster_id}: {e}")
            return 0

    @classmethod
    def _parse_datetime(cls, dt_value: str | datetime | None) -> datetime | None:
        """Parse datetime from various formats."""
        if dt_value is None:
            return None
        if isinstance(dt_value, datetime):
            return dt_value
        if isinstance(dt_value, str):
            try:
                return datetime.fromisoformat(dt_value.replace("Z", "+00:00"))
            except (ValueError, TypeError):
                logger.warning(f"Failed to parse datetime: {dt_value}")
                return None
        return None

    @classmethod
    def validate_article_counts(cls) -> dict[str, Any]:
        """
        Validate article_count column matches junction table reality.

        Queries both micro_cluster.article_count and actual junction table
        counts to detect discrepancies. Use this for data integrity audits.

        Returns:
            Dictionary with validation statistics:
            - total_clusters: Total number of active clusters
            - mismatched_clusters: Count of clusters with incorrect article_count
            - is_valid: True if all clusters have correct counts
            - sample_mismatches: Up to 5 example discrepancies (if any)
        """
        # Query for mismatches between stored count and junction table
        query = text("""
            SELECT
                COUNT(*) as total_clusters,
                SUM(CASE WHEN mc.article_count != COALESCE(actual.count, 0) THEN 1 ELSE 0 END) as mismatched,
                json_agg(
                    json_build_object(
                        'cluster_id', mc.id,
                        'stored_count', mc.article_count,
                        'actual_count', COALESCE(actual.count, 0)
                    )
                ) FILTER (
                    WHERE mc.article_count != COALESCE(actual.count, 0)
                ) as mismatches
            FROM micro_cluster mc
            LEFT JOIN (
                SELECT cluster_id, COUNT(*) as count
                FROM micro_cluster_article
                GROUP BY cluster_id
            ) actual ON mc.id = actual.cluster_id
            WHERE mc.is_active = true
        """)

        try:
            result = db.session.execute(query).fetchone()

            if result is None:
                return {
                    "total_clusters": 0,
                    "mismatched_clusters": 0,
                    "is_valid": True,
                    "sample_mismatches": []
                }

            total = result[0] or 0
            mismatched = result[1] or 0
            mismatch_details = result[2] or []

            # Limit sample to first 5 mismatches
            sample = mismatch_details[:5] if mismatch_details else []

            validation_result = {
                "total_clusters": total,
                "mismatched_clusters": mismatched,
                "is_valid": mismatched == 0,
                "sample_mismatches": sample
            }

            if mismatched > 0:
                logger.warning(
                    f"Article count validation failed: {mismatched}/{total} clusters have mismatched counts"
                )
            else:
                logger.info(f"Article count validation passed: all {total} clusters have correct counts")

            return validation_result

        except Exception as e:
            logger.error(f"Failed to validate article counts: {e}")
            return {
                "total_clusters": 0,
                "mismatched_clusters": 0,
                "is_valid": False,
                "error": str(e),
                "sample_mismatches": []
            }

    @classmethod
    def delete_inactive_clusters(cls, min_weight: float = 0.1) -> int:
        """
        Mark clusters below the minimum weight threshold as inactive.

        Args:
            min_weight: Minimum weight threshold for cluster to remain active

        Returns:
            Number of clusters marked as inactive
        """
        result = db.session.execute(
            db.update(cls)
            .filter(cls.weight < min_weight, cls.is_active == True)  # noqa: E712
            .values(is_active=False, updated_at=datetime.now(timezone.utc))
        )

        inactive_count = result.rowcount
        db.session.commit()

        if inactive_count > 0:
            logger.info(f"Marked {inactive_count} micro-clusters as inactive (weight < {min_weight})")

        return inactive_count

    @classmethod
    def get_filter_query(cls, filter_args: dict) -> Select:
        """Build query for filtering clusters."""
        query = db.select(cls)

        if filter_args.get("active_only", True):
            query = query.filter(cls.is_active == True)  # noqa: E712

        if min_weight := filter_args.get("min_weight"):
            query = query.filter(cls.weight >= float(min_weight))

        if min_articles := filter_args.get("min_articles"):
            query = query.filter(cls.article_count >= int(min_articles))

        return query

    @classmethod
    def get_cluster_stats(cls) -> dict[str, Any]:
        """Get statistics about current clusters."""
        result = db.session.execute(
            text("""
                SELECT
                    COUNT(*) as total,
                    COUNT(*) FILTER (WHERE is_active = true) as active,
                    AVG(article_count) as avg_articles,
                    AVG(weight) as avg_weight,
                    MAX(last_published) as last_update
                FROM micro_cluster
            """)
        ).fetchone()

        return {
            "total_clusters": result[0] if result else 0,
            "active_clusters": result[1] if result else 0,
            "avg_articles_per_cluster": float(result[2]) if result and result[2] else 0,
            "avg_weight": float(result[3]) if result and result[3] else 0,
            "last_cluster_update": result[4].isoformat() if result and result[4] else None,
        }
