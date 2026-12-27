"""
NewsItemEntity model for news-item-level entity extraction.

Stores entities extracted from individual news items during NLP processing.
Complements story-level entity aggregation for fine-grained analysis.
"""

from datetime import datetime, timezone
from typing import Any, TYPE_CHECKING

from sqlalchemy.orm import Mapped, relationship

from core.log import logger
from core.managers.db_manager import db
from core.model.base_model import BaseModel

if TYPE_CHECKING:
    from core.model.news_item import NewsItem


class NewsItemEntity(BaseModel):
    """
    Entity extracted from a news item during NLP processing.

    Stores individual entity mentions with their type, confidence score,
    and position in the original text. Enables item-level entity analysis
    before story-level aggregation.
    """
    __tablename__ = "news_item_entity"

    id: Mapped[int] = db.Column(db.Integer, primary_key=True, autoincrement=True)
    news_item_id: Mapped[str] = db.Column(
        db.String(64),
        db.ForeignKey("news_item.id", ondelete="CASCADE"),
        nullable=False,
        index=True
    )
    entity_name: Mapped[str] = db.Column(db.String(255), nullable=False, index=True)
    entity_type: Mapped[str] = db.Column(db.String(50), nullable=False, index=True)
    confidence: Mapped[float | None] = db.Column(db.Float, nullable=True)
    position: Mapped[str | None] = db.Column(db.String(20), nullable=True)  # e.g., "0-9" for char offsets
    created_at: Mapped[datetime] = db.Column(db.DateTime, nullable=False, default=lambda: datetime.now(timezone.utc))

    # Relationships
    news_item: Mapped["NewsItem"] = relationship("NewsItem", back_populates="entities")

    def __init__(
        self,
        news_item_id: str,
        entity_name: str,
        entity_type: str,
        confidence: float | None = None,
        position: str | None = None,
        id: int | None = None,
    ):
        if id is not None:
            self.id = id
        self.news_item_id = news_item_id
        self.entity_name = entity_name
        self.entity_type = entity_type
        self.confidence = confidence
        self.position = position
        self.created_at = datetime.now(timezone.utc)

    def to_dict(self) -> dict[str, Any]:
        """Standard dictionary representation."""
        data = super().to_dict()
        return data

    def to_small_dict(self) -> dict[str, Any]:
        """Compact representation for API responses."""
        return {
            "name": self.entity_name,
            "type": self.entity_type,
            "confidence": self.confidence,
            "position": self.position,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "NewsItemEntity":
        """Create NewsItemEntity from dictionary."""
        return cls(
            news_item_id=data["news_item_id"],
            entity_name=data.get("entity_name", data.get("name", "")),
            entity_type=data.get("entity_type", data.get("type", "")),
            confidence=data.get("confidence"),
            position=data.get("position"),
            id=data.get("id"),
        )

    @classmethod
    def bulk_upsert_for_news_item(cls, news_item_id: str, entities: list[dict[str, Any]]) -> int:
        """
        Replace all entities for a news item with new entity list.

        Args:
            news_item_id: The news item ID to update entities for
            entities: List of entity dicts with name, type, confidence, position

        Returns:
            Number of entities inserted
        """
        # Delete existing entities for this news item
        db.session.execute(
            db.delete(cls).where(cls.news_item_id == news_item_id)
        )

        # Insert new entities
        count = 0
        for entity_data in entities:
            # Support multiple field names: value (NLP bot), name, entity_name
            entity_name = entity_data.get("value") or entity_data.get("name") or entity_data.get("entity_name", "")
            # Support probability (NLP bot) or confidence
            confidence = entity_data.get("probability") or entity_data.get("confidence")
            entity = cls(
                news_item_id=news_item_id,
                entity_name=entity_name,
                entity_type=entity_data.get("type", entity_data.get("entity_type", "")),
                confidence=confidence,
                position=entity_data.get("position"),
            )
            db.session.add(entity)
            count += 1

        db.session.commit()
        logger.debug(f"Upserted {count} entities for news_item {news_item_id}")
        return count

    @classmethod
    def get_by_news_item(cls, news_item_id: str) -> list["NewsItemEntity"]:
        """Get all entities for a given news item."""
        query = db.select(cls).where(cls.news_item_id == news_item_id).order_by(cls.entity_type, cls.entity_name)
        return list(db.session.execute(query).scalars().all())

    @classmethod
    def get_by_type(cls, news_item_id: str, entity_type: str) -> list["NewsItemEntity"]:
        """Get entities of a specific type for a news item."""
        query = (
            db.select(cls)
            .where(cls.news_item_id == news_item_id)
            .where(cls.entity_type == entity_type)
            .order_by(cls.entity_name)
        )
        return list(db.session.execute(query).scalars().all())
