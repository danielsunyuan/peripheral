import datetime
import hashlib
from worker.types import NewsItem
from worker.log import logger
from worker.collectors.base_web_collector import BaseWebCollector, parse_date_to_naive_utc

class RSSCollector(BaseWebCollector):
    feed_url = "synthetic"
    language = "en"

    def content_from_feed(self, feed_entry: dict, content_location: str) -> tuple[bool, str]:
        content_locations = [content_location, "content", "content:encoded"]
        for location in content_locations:
            if location in feed_entry and isinstance(feed_entry[location], str):
                return True, location
        return False, content_location

    def get_published_date(self, feed_entry: dict) -> datetime.datetime | None:
        published: str | datetime.datetime = str(
            feed_entry.get(
                "published",
                feed_entry.get(
                    "pubDate", feed_entry.get("created", feed_entry.get("updated", feed_entry.get("modified", feed_entry.get("dc:date", ""))))
                ),
            )
        )
        if not published:
            return None
        result = parse_date_to_naive_utc(published)
        if result is None:
            logger.info("Could not parse published date from feed")
        return result

    def parse_feed_entry(self, feed_entry: dict, source) -> NewsItem:
        author: str = str(feed_entry.get("author", ""))
        title: str = str(feed_entry.get("title", ""))
        description: str = str(feed_entry.get("description", ""))
        link: str = str(feed_entry.get("link", ""))
        published = self.get_published_date(feed_entry)

        content_location = source["parameters"].get("CONTENT_LOCATION", None)
        content_from_feed, content_location = self.content_from_feed(feed_entry, content_location)
        content = str(feed_entry[content_location]) if content_from_feed else ""
        if content == description:
            description = ""

        for_hash: str = title + self.clean_url(link)

        return NewsItem(
            osint_source_id=source["id"],
            hash=hashlib.sha256(for_hash.encode()).hexdigest(),
            author=author,
            title=title,
            source=self.feed_url,
            content=content,
            web_url=link,
            published_date=published,
            language=self.language,
            attributes=[],
            media_url="",
        )
