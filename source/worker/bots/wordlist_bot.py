import re
from worker.log import logger

class WordlistBot:
    def _find_tags_for_stories(self, data, word_list_entries, override_existing_tags, ignore_case):
        found_tags = {}
        logger.info(f"Extracting tags from news items: {len(data)}")
        for i, story in enumerate(data):
            if i % max(len(data) // 10, 1) == 0:
                logger.debug(f"Extracting words from {story['id']}: {i}/{len(data)}")
            if findings := self._find_tags(story, word_list_entries, override_existing_tags, ignore_case):
                found_tags[story["id"]] = findings
        return found_tags

    def _find_tags(self, stord, word_list_entries, override_existing_tags, ignore_case):
        findings = {}
        entry_set = {item["value"]: item["category"] for item in word_list_entries}
        existing_tags = stord["tags"] or {}

        all_content = self._story_content(stord)

        for entry, category in entry_set.items():
            if re.search(r"\b" + re.escape(entry) + r"\b", all_content, ignore_case):
                if entry in existing_tags and not override_existing_tags:
                    continue
                findings[entry] = category

        return findings

    @staticmethod
    def _story_content(story):
        return " ".join([news_item["title"] + news_item["review"] + news_item["content"] for news_item in story["news_items"]])
