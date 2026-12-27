import contextlib
import datetime
import hashlib
import uuid
import re
from bs4 import BeautifulSoup
from urllib.parse import quote

from worker.log import logger

from worker.types import NewsItem

# Media-only placeholder patterns (e.g. "[Photo]", "[Video - thumbnail only]")
# These contain no text context and should be discarded at collection time.
_MEDIA_PLACEHOLDER_RE = re.compile(
    r"^\[(?:Photo|Video|Audio|Document|Media message|Sticker|Animation|Voice)"
    r"(?:\s*-\s*.*)?\]$",
    re.IGNORECASE,
)


class NoChangeError(Exception):
    """Custom exception for when a source didn't change."""

    def __init__(self, message: str = "Not modified"):
        super().__init__(message)
        self.message = message

    def __str__(self) -> str:
        return self.message


class BaseCollector:
    def __init__(self):
        self.type = "BASE_COLLECTOR"
        self.name = "Base Collector"
        self.description = "Base abstract type for all collectors"

        self.core_api = None

    def filter_by_word_list(self, news_items: list[NewsItem], word_lists: list) -> list[NewsItem]:
        if not word_lists:
            return news_items

        include_patterns: set[re.Pattern] = {
            re.compile(r"\b" + re.escape(entry["value"]) + r"\b", re.IGNORECASE)
            for word_list in word_lists
            if "COLLECTOR_INCLUDELIST" in word_list["usage"]
            for entry in word_list["entries"]
        }

        exclude_patterns: set[re.Pattern] = {
            re.compile(r"\b" + re.escape(entry["value"]) + r"\b", re.IGNORECASE)
            for word_list in word_lists
            if "COLLECTOR_EXCLUDELIST" in word_list["usage"]
            for entry in word_list["entries"]
        }
        if include_patterns or exclude_patterns:
            return [
                item
                for item in news_items
                if (not include_patterns or any(pattern.search(item.title + item.content) for pattern in include_patterns))
                and (not exclude_patterns or all(not pattern.search(item.title + item.content) for pattern in exclude_patterns))
            ]

        return news_items

    def add_tlp(self, news_items: list[NewsItem], tlp_level: str) -> list[NewsItem]:
        for item in news_items:
            item.attributes.append({"key": "TLP", "value": tlp_level})
        return news_items

    def collect(self, source: dict, manual: bool = False):
        raise NotImplementedError

    def preview_collector(self, source: dict) -> list[dict]:
        raise NotImplementedError

    def sanitize_html(self, html: str) -> str:
        if not html:
            return ""
        html = re.sub(r"(?i)(&nbsp;|\xa0)", " ", html, flags=re.DOTALL)
        return BeautifulSoup(html, "lxml").get_text(separator="\n", strip=True)

    def sanitize_url(self, url: str) -> str:
        """
        Sanitize URL to be compliant with RFC 3986
        """
        return quote(url, safe="/:@?&=+$,;")

    def sanitize_date(self, date: str | None | datetime.datetime) -> datetime.datetime:
        if isinstance(date, datetime.datetime):
            return date
        if isinstance(date, str):
            with contextlib.suppress(ValueError):
                return datetime.datetime.fromisoformat(date)
        return datetime.datetime.now()

    def sanitize_news_item(self, item: NewsItem, source: dict) -> NewsItem:
        if not item.id:
            item.id = str(uuid.uuid4())
        if not item.osint_source_id:
            if source.get("id"):
                item.osint_source_id = source.get("id", "")
            else:
                raise ValueError("osint_source_id is required")
        item.published_date = self.sanitize_date(item.published_date)
        item.collected_date = self.sanitize_date(item.collected_date)
        item.attributes = item.attributes or []
        item.title = self.sanitize_html(item.title)
        item.content = self.sanitize_html(item.content)
        item.web_url = self.sanitize_url(item.web_url)
        item.hash = item.hash or hashlib.sha256((item.author + item.title + item.web_url).encode()).hexdigest()
        return item

    def preview(self, news_items: list[NewsItem], source: dict) -> list[dict]:
        news_items = self.process_news_items(news_items, source)
        logger.info(f"Previewing {len(news_items)} news items")
        return [n.to_dict() for n in news_items]

    @staticmethod
    def _is_media_placeholder(item: NewsItem) -> bool:
        """Check if a news item contains only a media placeholder with no real text."""
        text = (item.content or item.title or "").strip()
        return bool(_MEDIA_PLACEHOLDER_RE.match(text))

    def _is_future_dated(self, item: NewsItem) -> bool:
        """Check if a news item's published date is more than 24 hours in the future."""
        cutoff = datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(hours=24)
        if isinstance(item.published_date, datetime.datetime):
            pub_date = item.published_date
            # Make naive datetime timezone-aware (assume UTC)
            if pub_date.tzinfo is None:
                pub_date = pub_date.replace(tzinfo=datetime.timezone.utc)
            if pub_date > cutoff:
                return True
        if isinstance(item.published_date, str):
            with contextlib.suppress(ValueError):
                parsed = datetime.datetime.fromisoformat(item.published_date)
                # Make naive datetime timezone-aware (assume UTC)
                if parsed.tzinfo is None:
                    parsed = parsed.replace(tzinfo=datetime.timezone.utc)
                if parsed > cutoff:
                    return True
        return False

    def process_news_items(self, news_items: list[NewsItem], source: dict) -> list[NewsItem]:
        if word_lists := source.get("word_lists"):
            news_items = self.filter_by_word_list(news_items, word_lists)
        if tlp_level := source["parameters"].get("TLP_LEVEL", None):
            news_items = self.add_tlp(news_items, tlp_level)

        # Drop items dated more than 24h in the future (e.g., RSS calendar events)
        before = len(news_items)
        news_items = [item for item in news_items if not self._is_future_dated(item)]
        if (dropped := before - len(news_items)) > 0:
            logger.info(f"Filtered {dropped} future-dated news item(s)")

        # Drop media-only placeholders (no text context for analysis)
        before = len(news_items)
        news_items = [item for item in news_items if not self._is_media_placeholder(item)]
        if (dropped := before - len(news_items)) > 0:
            logger.info(f"Filtered {dropped} media-only news item(s)")

        news_items = [self.sanitize_news_item(item, source) for item in news_items if item.title or item.content]

        return news_items

    def process_news_items_in_stories(self, stories: list[dict], source: dict, story_attribute_key: str | None = None) -> list[dict]:
        processed_stories = []
        for story in stories:
            new_story = story.copy()
            if news_items := new_story.get("news_items"):
                processed_news_items = self.process_news_items(news_items, source)
                new_story["news_items"] = [item.to_dict() for item in processed_news_items]
            processed_stories.append(new_story)
        return processed_stories

