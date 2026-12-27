"""Run recovered processing stages against fictional input, without network access."""
import json
from types import SimpleNamespace as Record
from .articles import get_hash, link_publishers, _compute_source_count, batches
from .events import EventMatcher, build_mention
from .extraction import _normalize_extraction, _filter_extractions
from .retrieval import PassageIndex, counts, evaluate
from source.worker.bots.knowledge_graph import build_graph


def replay():
    rows = [
        ("a", "Kite", "Nia Quill opens a paper garden with Luma Press"),
        ("b", "Reed", "Luma Press unveils a paper garden by Nia Quill"),
        ("b2", "Reed", "Luma Press unveils a paper garden by Nia Quill"),
        ("c", "Quill", "Orlo Studio hosts a paper workshop for paper artists"),
    ]
    sources = [{"id": "Kite", "publisher_entity_organisation_id": "Kite Books"},
               {"id": "Reed", "publisher_entity_organisation_id": "Reed Editions"}]
    articles = {}
    for group in batches(rows, 2):
        for key, desk, text in group:
            articles.setdefault(get_hash(content=text), {
                "id": key, "desk": desk, "osint_source_id": desk, "text": text})
    items = link_publishers(articles.values(), sources)
    story = {"id": "fold", "news_items": items[:2]}
    profile = Record(classes=["persons", "organisations"],
                     rules=Record(generic_terms_by_class={}, false_positives_by_class={}))
    for item in story["news_items"]:
        text = item["text"]
        tags = {}
        for kind, name in [("persons", "Nia Quill"), ("organisations", "Luma Press")]:
            start = text.index(name)
            raw = _normalize_extraction({"class": kind, "text": name,
                                         "char_interval": {"start": start, "end": start + len(name)}})
            matches = _filter_extractions([raw], text, True, profile)
            tags[kind] = [{"name": m["text"], "confidence": 0.9} for m in matches]
        item["entity_data"] = tags
    fields = dict(story["news_items"][0]["entity_data"], what="paper garden",
                  when="Saturday", snippet=items[0]["text"])
    fields["organizations"] = fields.pop("organisations")
    mention = build_mention(story, fields, {"event_type": "other", "modality": "claimed",
                                          "what_description": "A paper garden opens"})
    matcher = EventMatcher()
    score = matcher._text_similarity(items[0]["text"], items[1]["text"])
    decision = matcher._make_merge_decision(mention, [{"id": "fold"}], {"fold": score})
    base = PassageIndex()
    alternative = PassageIndex(encode=lambda s: dict.fromkeys(counts(s), 1))
    for index in [base, alternative]:
        index.load(items)
    return {"input_count": len(rows), "unique_count": len(items),
            "story_sources": _compute_source_count(story),
            "publishers": [item["publisher"] for item in items],
            "mention": mention, "decision": decision, "graph": build_graph(story["news_items"]),
            "retrieval": evaluate(["paper garden", "paper workshop"], base, alternative, k=2)}


if __name__ == "__main__":
    print(json.dumps(replay(), indent=2))
