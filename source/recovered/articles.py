"""Recovered article transforms. No fetch, credentials or storage."""
import hashlib
import re
from itertools import islice


def get_hash(title: str='', link: str='', content: str='') -> str:
    if not title and (not link) and (not content):
        raise ValueError('At least one of the following parameters must be provided: title, link, content')
    combined_str = f'{title}{link}{content}'
    return hashlib.sha256(combined_str.encode()).hexdigest()


def _normalize_item_tags(tags: dict | list | None) -> list[dict]:
    if isinstance(tags, dict):
        normalized_tags = []
        for tag_name, tag_data in tags.items():
            if isinstance(tag_data, dict):
                normalized_tags.append({'name': tag_name, 'tag_type': tag_data.get('tag_type', ''), 'position': tag_data.get('position'), 'probability': tag_data.get('confidence')})
            else:
                normalized_tags.append({'name': tag_name, 'tag_type': str(tag_data) if tag_data else ''})
        return normalized_tags
    if isinstance(tags, list):
        normalized_tags = []
        for tag in tags:
            if isinstance(tag, dict):
                normalized_tags.append({'name': tag.get('name', tag.get('value', '')), 'tag_type': tag.get('tag_type', tag.get('type', '')), 'position': tag.get('position'), 'probability': tag.get('probability')})
            else:
                normalized_tags.append({'name': str(tag), 'tag_type': ''})
        return normalized_tags
    return []


def _normalize_match_text(value: str | None) -> str:
    if not value:
        return ''
    normalized = re.sub('[^\\w\\s-]', ' ', str(value).casefold())
    return re.sub('\\s+', ' ', normalized).strip()


def _compute_source_count(story: dict) -> int:
    source_ids = set()
    for item in story.get('news_items', []):
        source_id = item.get('osint_source_id')
        if source_id:
            source_ids.add(source_id)
    return len(source_ids)


def batches(items, size):
    if size < 1:
        raise ValueError("Expected a positive batch size")
    iterator = iter(items)
    while group := tuple(islice(iterator, size)):
        yield group


def link_publishers(items, sources):
    """Join a source to its publisher while keeping unknown attribution explicit."""
    by_id = {row["id"]: row.get("publisher_entity_organisation_id") for row in sources}
    return [dict(item, publisher=by_id.get(item.get("osint_source_id"))) for item in items]
