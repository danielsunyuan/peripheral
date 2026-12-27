"""Synthetic desk feed through original collection, NLP and clustering logic."""
from worker.collectors.rss_collector import RSSCollector
from worker.bots.wordlist_bot import WordlistBot
from worker.types import NewsItem
from worker.collectors.base_collector import BaseCollector
from worker.bots.time_bucket import resolve_time_bucket
from natural_language_processing.post_process import clean_entities
from natural_language_processing.roberta import Roberta
from core.model.entity_utils import normalize_entity_name
from story_clustering.item_level import ItemLevel

FEED = [
    ("Kite", "<b>Luma</b> opens paper garden", "Luma"),
    ("Reed", "Luma opens paper garden today", "Luma"),
    ("Reed", "Luma opens paper garden today", "Luma"),
    ("Kite", "Orlo unveils glass orchestra", "Orlo"),
    ("Quill", "Vela launches puzzle library", "Vela"),
    ("Kite", "[Photo]", ""),
    ("Quill", "Draft schedule", ""),
]


def replay():
    stamp = "2024-05-04T08:00:00+00:00"
    source = {"parameters": {"TLP_LEVEL": "CLEAR"}, "word_lists": [
        {"usage": ["COLLECTOR_EXCLUDELIST"], "entries": [{"value": "draft"}]}]}
    source["id"] = "desk"
    reader = RSSCollector()
    batch = []
    for i, (desk, headline, _) in enumerate(FEED):
        entry = reader.parse_feed_entry({"author": desk, "title": headline, "published": stamp}, source)
        entry.id, entry.collected_date = str(i), stamp
        batch.append(entry)
    rows = reader.preview(batch, source)
    stories = []
    seen = set()
    for item in rows:
        if item["hash"] in seen:
            continue
        seen.add(item["hash"])
        org = FEED[int(item["id"])][2]
        # Inject the synthetic recognition result before the real score filter.
        prediction = Roberta(lambda text: [
            {"word": org, "entity_group": "ORG", "score": .96},
            {"word": "discard", "entity_group": "ORG", "score": .01},
        ]).predict(item["title"])
        entities = clean_entities([{"text": key, "label": label}
                                   for key, label in prediction.items()], item["title"])
        tags = {normalize_entity_name(e["text"]): {"tag_type": e["label"]} for e in entities}
        stories.append({"id": item["id"], "tags": tags, "news_items": [item]})
    topics = WordlistBot()._find_tags_for_stories(
        stories, [{"value": "garden", "category": "arts"}], False, 0)
    result = ItemLevel().predict(stories)
    groups = sorted(sorted(group) for group in result["cluster_ids"]["event_clusters"])
    return {"topics": topics, "received": len(batch), "filtered": len(batch) - len(rows),
            "duplicates": len(rows) - len(stories), "date": resolve_time_bucket("today", stamp),
            "reports": [{"id": s["id"], "headline": s["news_items"][0]["title"],
                         "tags": sorted(s["tags"])} for s in stories], "groups": groups}
