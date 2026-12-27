"""Historical mention confidence, event reconciliation and edge scoring."""
import logging
import re
from datetime import datetime, timezone

logger = logging.getLogger(__name__)


TYPE_COMPATIBILITY: dict[str, set[str]] = {'military_action': {'military_action', 'humanitarian'}, 'political_event': {'political_event', 'diplomatic_event'}, 'diplomatic_event': {'diplomatic_event', 'political_event'}, 'humanitarian': {'humanitarian', 'military_action', 'natural_disaster'}, 'economic_event': {'economic_event'}, 'infrastructure': {'infrastructure'}, 'information_ops': {'information_ops'}, 'natural_disaster': {'natural_disaster', 'humanitarian'}, 'civil_unrest': {'civil_unrest', 'political_event'}, 'governance': {'governance', 'political_event'}, 'logistics': {'logistics', 'military_action'}, 'other': set()}


SCORE_ATTACH_THRESHOLD = 0.85
SCORE_POSSIBLE_THRESHOLD = 0.65


def _safe_float(val):
    if val is None:
        return None
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


def _is_placeholder(what: str) -> bool:
    if not what:
        return True
    placeholders = {'n/a', 'na', 'unknown', 'not available', 'none', ''}
    return what.strip().lower() in placeholders


def _compute_confidence(entities: dict, llm_result: dict) -> float:
    score = 0.3
    if entities.get('persons'):
        score += 0.15
    if entities.get('locations'):
        score += 0.15
    if entities.get('what'):
        score += 0.1
    if entities.get('when'):
        score += 0.1
    if llm_result.get('what_description'):
        score += 0.1
    if llm_result.get('event_type'):
        score += 0.1
    return min(round(score, 3), 1.0)


def build_mention(story: dict, entities: dict, llm_result: dict) -> dict:
    news_item_id = None
    news_items = story.get('news_items', [])
    if news_items:
        news_item_id = news_items[0].get('id')
    return {'news_item_id': news_item_id, 'story_id': story.get('id'), 'what_description': llm_result.get('what_description'), 'event_type': llm_result.get('event_type'), 'modality': llm_result.get('modality'), 'when_description': entities.get('when'), 'why_description': entities.get('why'), 'how_description': entities.get('how'), 'persons': [p.get('name') for p in entities.get('persons', [])[:5]], 'organizations': [o.get('name') for o in entities.get('organizations', [])[:3]], 'confidence': _compute_confidence(entities, llm_result), 'evidence_span': entities.get('snippet', '')[:500]}


def _parse_dt(ts: str) -> datetime | None:
    for fmt in ('%Y-%m-%dT%H:%M:%S%z', '%Y-%m-%dT%H:%M:%S.%f%z', '%Y-%m-%dT%H:%M:%S', '%Y-%m-%dT%H:%M:%S.%f', '%Y-%m-%d'):
        try:
            dt = datetime.strptime(ts, fmt)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt
        except ValueError:
            continue
    return None


def _bool_param(parameters: dict, key: str, default: bool) -> bool:
    val = parameters.get(key, default)
    if isinstance(val, bool):
        return val
    if isinstance(val, str):
        return val.lower() in ('true', '1', 'yes')
    return default


class EventMatcher:
    def __init__(self, entity_idf=None):
        self._entity_idf = entity_idf or {}

    def _pick_survivor(self, event_a: dict, event_b: dict) -> tuple[str, str]:
        a_id = event_a.get('id')
        b_id = event_b.get('id')
        a_count = event_a.get('news_item_count') or 1
        b_count = event_b.get('news_item_count') or 1
        if a_count != b_count:
            return (a_id, b_id) if a_count > b_count else (b_id, a_id)
        a_seen = event_a.get('first_seen_at', '')
        b_seen = event_b.get('first_seen_at', '')
        if a_seen and b_seen and (a_seen != b_seen):
            return (a_id, b_id) if a_seen < b_seen else (b_id, a_id)
        a_conf = event_a.get('confidence') or 0.5
        b_conf = event_b.get('confidence') or 0.5
        if a_conf != b_conf:
            return (a_id, b_id) if a_conf > b_conf else (b_id, a_id)
        return (a_id, b_id)


    def _make_merge_decision(self, mention: dict, candidates: list[dict], scores: dict[str, float]) -> dict:
        if not scores:
            return {'decision': 'new_event'}
        best_candidate_id = max(scores, key=scores.get)
        best_score = scores[best_candidate_id]
        best_candidate = next((c for c in candidates if c.get('id') == best_candidate_id), None)
        if best_score >= SCORE_ATTACH_THRESHOLD:
            return {'decision': 'attach_to_existing_event', 'target_event_id': best_candidate_id, 'score': best_score}
        elif best_score >= SCORE_POSSIBLE_THRESHOLD:
            if mention.get('modality') == 'denied':
                return {'decision': 'contradiction', 'target_event_id': best_candidate_id, 'score': best_score}
            if best_candidate:
                candidate_status = best_candidate.get('status', '').lower()
                is_active_status = candidate_status in ('active', 'emerging')
                mention_what = mention.get('what_text', '')
                candidate_what = best_candidate.get('what_text', '')
                text_sim = self._text_similarity(mention_what, candidate_what)
                if is_active_status and text_sim < 0.8:
                    return {'decision': 'update', 'target_event_id': best_candidate_id, 'score': best_score}
            return {'decision': 'attach_to_existing_event', 'target_event_id': best_candidate_id, 'score': best_score}
        else:
            return {'decision': 'new_event'}


    def _text_similarity(self, text_a: str, text_b: str, mention_entity_refs: dict | None=None, candidate_entity_refs: dict | None=None) -> float:
        if not text_a or not text_b:
            return 0.0
        words_a = set(text_a.lower().split())
        words_b = set(text_b.lower().split())
        if not words_a or not words_b:
            return 0.0
        intersection = len(words_a & words_b)
        union = len(words_a | words_b)
        raw_jaccard = intersection / union if union > 0 else 0.0
        regex_entity_jaccard = self._entity_overlap(text_a, text_b)
        entity_jaccard = regex_entity_jaccard
        if mention_entity_refs:
            mention_structured = self._structured_entity_overlap(mention_entity_refs, text_b)
            entity_jaccard = max(entity_jaccard, mention_structured)
        if candidate_entity_refs:
            candidate_structured = self._structured_entity_overlap(candidate_entity_refs, text_a)
            entity_jaccard = max(entity_jaccard, candidate_structured)
        return max(raw_jaccard, entity_jaccard)


    @staticmethod
    def _entity_overlap(text_a: str, text_b: str) -> float:

        def _extract(text: str) -> set[str]:
            tokens = re.findall('[A-ZА-ЯЁ][a-zа-яё]{2,}', text)
            return {t.lower() for t in tokens}
        ents_a = _extract(text_a)
        ents_b = _extract(text_b)
        if not ents_a or not ents_b:
            return 0.0
        overlap = len(ents_a & ents_b)
        total = len(ents_a | ents_b)
        return overlap / total if total > 0 else 0.0


    @staticmethod
    def _structured_entity_overlap(entity_refs: dict | str, text_b: str) -> float:
        if isinstance(entity_refs, str):
            try:
                import json
                entity_refs = json.loads(entity_refs)
            except Exception:
                return 0.0
        if not isinstance(entity_refs, dict):
            return 0.0
        names_a: set[str] = set()
        for category in ('persons', 'organisations', 'locations'):
            for entry in entity_refs.get(category, []):
                name = entry.get('name', '') if isinstance(entry, dict) else str(entry)
                if name:
                    for word in name.split():
                        if len(word) > 2:
                            names_a.add(word.lower())
        if not names_a:
            return 0.0
        tokens_b = re.findall('[A-ZА-ЯЁ][a-zа-яё]{2,}', text_b)
        names_b = {t.lower() for t in tokens_b}
        if not names_b:
            return 0.0
        overlap = len(names_a & names_b)
        total = len(names_a | names_b)
        return overlap / total if total > 0 else 0.0


    def _compute_entity_overlap(self, anchor_entities: list, candidate_entities: list) -> float:

        def _names(refs: list) -> set[str]:
            names: set[str] = set()
            for ref in refs:
                if isinstance(ref, dict):
                    name = ref.get('name') or ref.get('entity_name', '')
                elif isinstance(ref, str):
                    name = ref
                else:
                    name = ''
                if name:
                    names.add(name.lower().strip())
            return names
        anchor_names = _names(anchor_entities)
        candidate_names = _names(candidate_entities)
        if not anchor_names or not candidate_names:
            return 0.0
        shared_names = anchor_names & candidate_names
        if not shared_names:
            return 0.0
        if not self._entity_idf:
            shared_count = len(shared_names)
            if shared_count >= 2:
                return 1.0
            if shared_count == 1:
                return 0.5
            return 0.0
        union_names = anchor_names | candidate_names
        shared_idf_sum = sum((self._entity_idf.get(name, 0.0) for name in shared_names))
        union_idf_sum = sum((self._entity_idf.get(name, 0.0) for name in union_names))
        if union_idf_sum == 0.0:
            return 0.0
        return shared_idf_sum / union_idf_sum


    def _compute_temporal_proximity(self, anchor_time: str | None, candidate_time: str | None) -> float:
        if not anchor_time or not candidate_time:
            return 0.0
        try:
            a_dt = _parse_dt(str(anchor_time))
            c_dt = _parse_dt(str(candidate_time))
            if a_dt is None or c_dt is None:
                return 0.0
            gap_hours = abs((a_dt - c_dt).total_seconds()) / 3600.0
            if gap_hours <= 6:
                return 1.0
            if gap_hours <= 24:
                return 0.7
            if gap_hours <= 72:
                return 0.4
            if gap_hours <= 168:
                return 0.2
            return 0.0
        except Exception:
            logger.debug('Invalid temporal comparison input')
            return 0.0


    def _compute_type_compatibility(self, anchor_type: str, candidate_type: str) -> float:
        if not anchor_type or not candidate_type:
            return 0.0
        anchor_type = anchor_type.lower().strip()
        candidate_type = candidate_type.lower().strip()
        if anchor_type == candidate_type:
            return 1.0
        compatible = TYPE_COMPATIBILITY.get(anchor_type, set())
        if candidate_type in compatible:
            return 0.7
        return 0.0
