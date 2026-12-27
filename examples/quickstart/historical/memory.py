"""Historical extracts. See PROVENANCE.json and ../../notices/sentinel-core.md."""
import re


class Similarity:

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

    def _compute_time_overlap(self, mention_event_time: str | None, candidate_event_time: str | None) -> float:
        if mention_event_time and candidate_event_time:
            try:
                from datetime import datetime
                m_et = datetime.fromisoformat(str(mention_event_time).rstrip('Z').replace(' ', 'T'))
                c_et = datetime.fromisoformat(str(candidate_event_time).rstrip('Z').replace(' ', 'T'))
                hours_apart = abs((m_et - c_et).total_seconds()) / 3600
                if hours_apart <= 6:
                    return 1.0
                if hours_apart <= 24:
                    return 0.7
                if hours_apart <= 72:
                    return 0.4
                if hours_apart <= 168:
                    return 0.1
                return 0.0
            except (ValueError, TypeError):
                pass
        return 0.0
