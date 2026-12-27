"""Recovered, database-independent event worker tests."""
import unittest
from source.recovered.events import EventMatcher, _bool_param


def _make_singleton(event_id, **fields):
    return {"id": event_id, **fields}


_make_candidate = _make_singleton


class HistoricalChecks(unittest.TestCase):


    def test_more_mentions_wins(self):
        bot = EventMatcher()
        a = _make_singleton(event_id='A', news_item_count=1)
        b = _make_candidate(event_id='B', news_item_count=3)
        survivor, loser = bot._pick_survivor(a, b)
        assert survivor == 'B'
        assert loser == 'A'


    def test_more_mentions_wins_reversed(self):
        bot = EventMatcher()
        a = _make_singleton(event_id='A', news_item_count=5)
        b = _make_candidate(event_id='B', news_item_count=3)
        survivor, loser = bot._pick_survivor(a, b)
        assert survivor == 'A'
        assert loser == 'B'


    def test_tie_mentions_earlier_first_seen_wins(self):
        bot = EventMatcher()
        a = _make_singleton(event_id='A', news_item_count=1, first_seen_at='2026-03-08T10:00:00')
        b = _make_candidate(event_id='B', news_item_count=1, first_seen_at='2026-03-08T08:00:00')
        survivor, loser = bot._pick_survivor(a, b)
        assert survivor == 'B'
        assert loser == 'A'


    def test_tie_mentions_and_first_seen_higher_confidence_wins(self):
        bot = EventMatcher()
        a = _make_singleton(event_id='A', news_item_count=1, first_seen_at='2026-03-08T10:00:00', confidence=0.9)
        b = _make_candidate(event_id='B', news_item_count=1, first_seen_at='2026-03-08T10:00:00', confidence=0.7)
        survivor, loser = bot._pick_survivor(a, b)
        assert survivor == 'A'
        assert loser == 'B'


    def test_complete_tie_picks_a(self):
        bot = EventMatcher()
        a = _make_singleton(event_id='A', news_item_count=1, first_seen_at='2026-03-08T10:00:00', confidence=0.85)
        b = _make_candidate(event_id='B', news_item_count=1, first_seen_at='2026-03-08T10:00:00', confidence=0.85)
        survivor, loser = bot._pick_survivor(a, b)
        assert survivor == 'A'
        assert loser == 'B'


    def test_missing_news_item_count_defaults_to_1(self):
        bot = EventMatcher()
        a = {'id': 'A'}
        b = {'id': 'B', 'news_item_count': 2}
        survivor, loser = bot._pick_survivor(a, b)
        assert survivor == 'B'
        assert loser == 'A'


    def test_parses_true_string(self):
        assert _bool_param({'key': 'true'}, 'key', False) is True


    def test_parses_false_string(self):
        assert _bool_param({'key': 'false'}, 'key', True) is False


    def test_parses_yes(self):
        assert _bool_param({'key': 'yes'}, 'key', False) is True


    def test_parses_one(self):
        assert _bool_param({'key': '1'}, 'key', False) is True


    def test_returns_default_for_missing(self):
        assert _bool_param({}, 'key', True) is True
        assert _bool_param({}, 'key', False) is False


    def test_returns_bool_value_directly(self):
        assert _bool_param({'key': True}, 'key', False) is True
        assert _bool_param({'key': False}, 'key', True) is False
