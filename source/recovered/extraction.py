"""Local extraction adapters. No provider is loaded on import."""
from typing import Any


def prime_registry(providers):
    """Initialize an explicitly supplied registry before isolated extraction."""
    providers.load_builtins_once()
    providers.load_plugins_once()


def _normalize_text(value: str) -> str:
    return ' '.join(value.split()).strip().lower()


def _normalize_extraction(extraction) -> dict:
    if isinstance(extraction, dict):
        klass = extraction.get('class') or extraction.get('extraction_class') or ''
        text = extraction.get('text') or extraction.get('extraction_text') or ''
        interval = extraction.get('char_interval') or {}
        start = interval.get('start', interval.get('start_pos'))
        end = interval.get('end', interval.get('end_pos'))
    else:
        klass = getattr(extraction, 'extraction_class', '')
        text = getattr(extraction, 'extraction_text', '')
        interval = getattr(extraction, 'char_interval', None)
        start = getattr(interval, 'start_pos', None) if interval is not None else None
        end = getattr(interval, 'end_pos', None) if interval is not None else None
    return {'class': str(klass).strip(), 'text': str(text).strip(), 'char_interval': {'start': start, 'end': end}}


def _filter_extractions(raw_extractions: list[dict], source_text: str, strict_span_gate: bool, profile) -> list[dict]:
    kept: list[dict] = []
    seen: set[tuple[str, str]] = set()
    signal_classes = set(profile.classes)
    rules = profile.rules
    for extraction in raw_extractions:
        klass = str(extraction.get('class', '')).strip()
        text = str(extraction.get('text', '')).strip()
        char_interval = extraction.get('char_interval') or {}
        start = char_interval.get('start')
        end = char_interval.get('end')
        if klass not in signal_classes:
            continue
        if not text:
            continue
        if not isinstance(start, int) or not isinstance(end, int) or start < 0 or (end <= start) or (end > len(source_text)):
            continue
        if source_text[start:end] != text:
            continue
        normalized_text = _normalize_text(text)
        class_generic_terms = rules.generic_terms_by_class.get(klass, set())
        if normalized_text in class_generic_terms:
            continue
        class_false_positives = rules.false_positives_by_class.get(klass, set())
        if normalized_text in class_false_positives:
            continue
        dedupe_key = (klass, normalized_text)
        if dedupe_key in seen:
            continue
        seen.add(dedupe_key)
        kept.append({'class': klass, 'text': text, 'char_interval': {'start': start, 'end': end}})
    return kept


def _normalize_tags(tags: list[dict[str, Any]]) -> list[dict[str, Any]]:
    normalized = []
    for tag in tags:
        if 'value' in tag:
            normalized.append({'value': tag['value'], 'type': tag.get('type', ''), 'position': tag.get('position'), 'probability': tag.get('probability', 0.8)})
        elif 'name' in tag:
            normalized.append({'value': tag['name'], 'type': tag.get('tag_type', ''), 'position': None, 'probability': 0.8})
    return normalized


def _group_tags_by_type(tags: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for tag in tags:
        entity_type = tag.get('type', '')
        if entity_type:
            if entity_type not in grouped:
                grouped[entity_type] = []
            grouped[entity_type].append(tag)
    return grouped


def _extract_usage_dict(response: Any) -> dict[str, int] | None:
    usage = getattr(response, 'usage', None)
    if usage is None:
        return None
    if isinstance(usage, dict):
        input_tokens = usage.get('input_tokens', usage.get('prompt_tokens', 0)) or 0
        output_tokens = usage.get('output_tokens', usage.get('completion_tokens', 0)) or 0
        total_tokens = usage.get('total_tokens')
    else:
        input_tokens = getattr(usage, 'input_tokens', None)
        if input_tokens is None:
            input_tokens = getattr(usage, 'prompt_tokens', 0)
        output_tokens = getattr(usage, 'output_tokens', None)
        if output_tokens is None:
            output_tokens = getattr(usage, 'completion_tokens', 0)
        total_tokens = getattr(usage, 'total_tokens', None)
    input_tokens = int(input_tokens or 0)
    output_tokens = int(output_tokens or 0)
    total_tokens = int(total_tokens) if total_tokens is not None else input_tokens + output_tokens
    if total_tokens == 0 and input_tokens == 0 and (output_tokens == 0):
        return None
    return {'input_tokens': input_tokens, 'output_tokens': output_tokens, 'total_tokens': total_tokens}
