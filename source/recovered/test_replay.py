import unittest
from types import SimpleNamespace as Record
from unittest.mock import Mock, patch
from . import articles, events, extraction, retrieval
from .demo import replay


class RecoveryChecks(unittest.TestCase):
    def test_offline(self):
        with patch("socket.socket", side_effect=AssertionError("unexpected I/O")):
            result = replay()
            self.assertEqual(result, replay())
        self.assertEqual(result["unique_count"], 3)
        self.assertEqual(result["story_sources"], 2)
        self.assertIsNone(result["publishers"][-1])
        self.assertEqual(result["graph"]["edges"][0]["weight"], .81)

    def test_empty_article(self):
        with self.assertRaises(ValueError):
            articles.get_hash()

    def test_partial_batch(self):
        self.assertEqual(list(articles.batches(range(3), 2)), [(0, 1), (2,)])

    def test_invalid_batch(self):
        with self.assertRaises(ValueError):
            list(articles.batches([], 0))

    def test_provider_order(self):
        registry = Mock()
        extraction.prime_registry(registry)
        self.assertEqual([call[0] for call in registry.mock_calls],
                         ["load_builtins_once", "load_plugins_once"])

    def test_evidence_ranges(self):
        profile = Record(classes=["org"], rules=Record(generic_terms_by_class={},
                                                       false_positives_by_class={}))
        raw = Record(extraction_text="Luma", extraction_class="org",
                     char_interval=Record(start_pos=0, end_pos=4))
        good = extraction._normalize_extraction(raw)
        rows = [good, good, dict(good, text="Else"), dict(good, char_interval={})]
        self.assertEqual(extraction._filter_extractions(rows, "Luma", True, profile), [good])

    def test_normalize_tags(self):
        tags = articles._normalize_item_tags({"Luma": {"tag_type": "ORG"}})
        groups = extraction._group_tags_by_type(extraction._normalize_tags(tags))
        self.assertEqual(groups["ORG"][0]["value"], "Luma")
        self.assertEqual(articles._normalize_match_text(" LUMA! "), "luma")

    def test_usage(self):
        usage = extraction._extract_usage_dict(Record(usage={"prompt_tokens": 3, "completion_tokens": 7}))
        self.assertEqual(usage["total_tokens"], 10)

    def test_confidence(self):
        self.assertTrue(events._is_placeholder(" N/A "))
        self.assertEqual(events._compute_confidence({}, {}), .3)
        self.assertAlmostEqual(replay()["mention"]["confidence"], .85)

    def test_merge_thresholds(self):
        choose = events.EventMatcher()._make_merge_decision
        self.assertEqual(choose({}, [], {})["decision"], "new_event")
        self.assertEqual(choose({"modality": "denied"}, [], {"a": .65})["decision"], "contradiction")
        self.assertEqual(choose({}, [], {"a": .85})["decision"], "attach_to_existing_event")
        self.assertEqual(choose({}, [{"id":"a","status":"active"}], {"a": .70})["decision"], "update")

    def test_temporal(self):
        score = events.EventMatcher()._compute_temporal_proximity
        self.assertEqual(score("2040-05-04", "2040-05-05"), .7)
        self.assertEqual(score("invalid", "2040-05-05"), 0)

    def test_entity_overlap(self):
        matcher = events.EventMatcher({"luma": 3, "reed": 1})
        self.assertAlmostEqual(matcher._compute_entity_overlap(["Luma"], ["luma", "Reed"]), .75)
        self.assertEqual(matcher._compute_type_compatibility("other", "other"), 1)

    def test_passage_offsets(self):
        idx = retrieval.PassageIndex(size=3, overlap=1)
        chunks = idx._chunk_text("a b c d", "1", "Kite", "")
        self.assertEqual(chunks[1].text, "c d")
        self.assertEqual(chunks[1].metadata["start_word"], 2)

    def test_bad_window(self):
        with self.assertRaises(ValueError):
            retrieval.PassageIndex(size=3, overlap=3)

    def test_atomic_batch_and_filter(self):
        idx = retrieval.PassageIndex()
        item = {"id": "a", "text": "paper garden", "desk": "Kite"}
        with self.assertRaises(ValueError):
            idx.load([item, dict(item, id="b", text=" ")])
        self.assertEqual(idx.rows, {})
        idx.load([item])
        self.assertEqual(idx.search("garden", desk="Reed"), [])
        self.assertEqual(idx.search("garden")[0].item, "a")
        self.assertEqual(idx.search("unknown"), [])

    def test_size_budget(self):
        self.assertIsNone(retrieval.embedding_input("", "short"))
        self.assertEqual(len(retrieval.embedding_input("Long headline", "x"*30000)), 20000)

    def test_score_drift(self):
        first = [retrieval.Hit("a", .8), retrieval.Hit("b", .6)]
        second = [retrieval.Hit("b", .5), retrieval.Hit("c", .4)]
        result = retrieval.compare_rankings(first, second, 2)
        self.assertAlmostEqual(result["drift"], .1)
        self.assertAlmostEqual(result["jaccard"], 1/3)
        self.assertFalse(result["same_lead"])
        self.assertFalse(result["passed"])

    def test_no_results(self):
        result = retrieval.compare_rankings([], [], 3)
        self.assertFalse(result["passed"])
        self.assertIsNone(result["drift"])
