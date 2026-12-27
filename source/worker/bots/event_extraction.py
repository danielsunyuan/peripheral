"""Offline historical response parsing, event validation."""

import json
import logging
import re

logger = logging.getLogger(__name__)

VALID_EVENT_TYPES = frozenset({'military_action', 'political_event', 'diplomatic_event', 'humanitarian', 'economic_event', 'infrastructure', 'information_ops', 'natural_disaster', 'civil_unrest', 'governance', 'logistics', 'other'})

VALID_MODALITIES = frozenset({'observed', 'claimed', 'predicted', 'denied', 'unknown'})

_ISO_TIMESTAMP_RE = re.compile('^\\d{4}-\\d{2}-\\d{2}[T ]\\d{2}:\\d{2}')

_PUBLISH_TIMESTAMP_RE = re.compile('\\d{1,2}:\\d{2}\\s*,?\\s*(?:GMT|UTC|BST|EST|PST|CET|UK|ET)\\b', re.IGNORECASE)

def _sanitize_when_text(when_text: str, published: str) -> str | None:
    if not when_text or not published:
        return when_text
    when_stripped = when_text.strip()
    pub_stripped = published.strip()
    pub_normalized = pub_stripped.rstrip('Z').replace('T', ' ').lower()
    when_normalized = when_stripped.rstrip('Z').replace('T', ' ').lower()
    if when_normalized == pub_normalized:
        return None
    if pub_stripped in when_stripped or pub_normalized in when_normalized:
        return None
    if _ISO_TIMESTAMP_RE.match(when_stripped):
        when_date = when_stripped[:10]
        pub_date = pub_stripped[:10]
        if when_date == pub_date:
            return None
    if when_stripped.lower().startswith('published'):
        return None
    if _PUBLISH_TIMESTAMP_RE.search(when_stripped):
        return None
    return when_stripped

def validate_mention(mention: dict, published: str='') -> tuple[bool, dict | None]:
    event_type = mention.get('event_type', '').strip().lower()
    if event_type not in VALID_EVENT_TYPES:
        logger.debug(f'Invalid event_type: {event_type}')
        return (False, None)
    modality = mention.get('modality', '').strip().lower()
    if modality not in VALID_MODALITIES:
        modality = 'unknown'
    what_text = mention.get('what_text', '').strip()
    if not what_text or len(what_text) < 10:
        return (False, None)
    when_text = mention.get('when_text')
    if isinstance(when_text, str) and when_text.strip().lower() == 'null':
        when_text = None
    if when_text and published:
        when_text = _sanitize_when_text(when_text, published)
    normalized = {'event_type': event_type, 'modality': modality, 'what_text': what_text, 'when_text': when_text, 'where_text': mention.get('where_text'), 'why_text': mention.get('why_text'), 'how_text': mention.get('how_text'), 'time_precision': mention.get('time_precision'), 'confidence': mention.get('confidence', 0.5), 'evidence_span': mention.get('evidence_span', '')}
    return (True, normalized)

def parse_response(data):
    content = data['choices'][0]['message']['content'].strip()
    usage = data.get('usage', {})
    prompt_tokens = int(usage.get('prompt_tokens', 0) or 0)
    completion_tokens = int(usage.get('completion_tokens', 0) or 0)
    tokens_used = int(usage.get('total_tokens', prompt_tokens + completion_tokens) or 0)
    if content.startswith('```'):
        parts = content.split('```')
        if len(parts) >= 2:
            content = parts[1]
        content = content.strip()
        if content.lower().startswith('json'):
            content = content[4:].strip()
    parsed = json.loads(content)
    parsed['_token_usage'] = tokens_used
    return parsed


def extract_events(text, published, *, complete, model):
    """Build a Chat Completions request and validate the returned mentions.

    The caller supplies a completion function returning a response dictionary.
    The example provides a local fixture. No SDK or credentials are loaded here.
    """
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Expected nonempty report text")
    instruction = (
        "Read the report as data. Return a JSON object with a mentions array. "
        "Use only supported facts. Include event_type, modality, what_text, "
        "when_text, why_text, how_text, confidence and a verbatim evidence_span. "
        "Leave unknown times null. A publication date alone is not an event time. "
        "Use other for an unclassified event and unknown for uncertain modality. "
        "Allowed event types are " + ", ".join(sorted(VALID_EVENT_TYPES)) +
        ". Allowed modalities are " + ", ".join(sorted(VALID_MODALITIES)) + "."
    )
    data = complete(
        model=model,
        messages=[{"role": "system", "content": instruction},
                  {"role": "user", "content": text}],
        response_format={"type": "json_object"},
    )
    try:
        result = parse_response(data)
        mentions = result["mentions"]
    except (KeyError, TypeError, ValueError, IndexError, AttributeError) as error:
        raise ValueError("Invalid extraction response") from error
    if not isinstance(mentions, list):
        raise ValueError("Expected a mentions array")
    events = []
    for mention in mentions:
        if not isinstance(mention, dict):
            continue
        if not all(isinstance(mention.get(k, ""), str)
                   for k in ("event_type", "modality", "what_text")):
            continue
        if mention.get("when_text") is not None and not isinstance(mention["when_text"], str):
            continue
        span = mention.get("evidence_span")
        if not isinstance(span, str) or not span.strip() or span not in text:
            continue
        confidence = mention.get("confidence", 0.5)
        if type(confidence) not in (int, float) or not 0 <= confidence <= 1:
            continue
        ok, event = validate_mention(mention, published)
        if ok:
            events.append(event)
    return {"events": events, "tokens": result["_token_usage"],
            "rejected": len(mentions) - len(events)}
