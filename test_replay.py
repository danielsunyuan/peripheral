from replay import replay, ItemLevel, NewsItem, BaseCollector, Roberta
import pytest


def test_groups():
    assert replay()["groups"] == [["0", "1"], ["3"], ["4"]]


def test_preparation():
    r = replay()
    assert (r["received"], r["filtered"], r["duplicates"]) == (7, 2, 1)
    assert r["reports"][0] == {"id": "0", "headline": "Luma\nopens paper garden", "tags": ["luma"]}
    assert r["date"] == "2024-05-04"


def test_source_required():
    with pytest.raises(ValueError):
        BaseCollector().sanitize_news_item(NewsItem("", title="Garden"), {})


def test_cutoff():
    assert Roberta(lambda text: [{"word": "Luma", "entity_group": "ORG", "score": .5}]).predict("Luma") == {}


def test_empty_batch():
    assert ItemLevel().predict([])["cluster_ids"]["event_clusters"] == []


def test_incremental():
    engine = ItemLevel()
    result = engine.predict([{"id": "A", "news_items": [{"id": "1", "title": "Garden"}]}], incremental=True)
    assert result["cluster_ids"]["event_clusters"] == [["A"]]
    assert result["cluster_updates"]


def test_repeated_nbsp():
    assert BaseCollector().sanitize_html("a" + "&nbsp;" * 24 + "b") == "a" + " " * 24 + "b"


def test_feed_utc_and_hash():
    from worker.collectors.rss_collector import RSSCollector
    reader = RSSCollector()
    first, second = [reader.parse_feed_entry(
        {"title": "Puzzle", "content:encoded": "Paper", "link": "issue" + suffix,
         "pubDate": "2024-02-11T08:30:00+02:00"}, {"parameters": {}, "id": "test"})
        for suffix in ["?a", "#b"]]
    assert first.hash == second.hash
    assert first.published_date.isoformat() == "2024-02-11T06:30:00"
    assert first.content == "Paper"


def test_word_list():
    assert replay()["topics"] == {"0": {"garden": "arts"}, "1": {"garden": "arts"}}
