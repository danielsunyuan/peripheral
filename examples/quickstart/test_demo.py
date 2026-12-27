import unittest
from unittest.mock import patch
from dataclasses import replace
from demo import QUEUE, compare, matcher, replay, jaccard_similarity, normalize_entity_name


class ReplayTests(unittest.TestCase):
    def test_offline_replay(self):
        with patch("socket.socket", side_effect=AssertionError("unexpected connection")):
            result = replay(QUEUE)
            self.assertEqual(result, replay(QUEUE))
        self.assertEqual([s["members"] for s in result["stories"]], [["a", "b"], ["d"], ["e"]])
        self.assertEqual(result["stories"][0]["desks"], ["Kite", "Reed"])
        self.assertEqual(result["decisions"][2]["original"], "b")

    def test_different_topic(self):
        score = compare(QUEUE[0], QUEUE[3])
        self.assertEqual(score["affinity"], 1)
        self.assertFalse(score["accepted"])

    def test_stale(self):
        self.assertEqual(compare(QUEUE[0], QUEUE[4])["time"], 0)

    def test_cutoff(self):
        for second, expected in [(0, True), (1, False)]:
            row = replace(QUEUE[1], when=f"2040-05-02T08:00:0{second}Z")
            self.assertEqual(compare(QUEUE[0], row)["accepted"], expected)

    def test_normalization(self):
        self.assertEqual(normalize_entity_name(" L.U.M.A. "), "luma")

    def test_unknown_time(self):
        self.assertEqual(matcher._compute_time_overlap("?", QUEUE[0].when), 0)

    def test_empty(self):
        self.assertEqual(jaccard_similarity(set(), set()), 0)
        self.assertEqual(replay([])["stories"], [])

    def test_malformed_reference(self):
        self.assertEqual(matcher._structured_entity_overlap("{", "Luma"), 0)

    def test_separate_organisations(self):
        self.assertFalse(compare(QUEUE[0], replace(QUEUE[1], organisation="Fable"))["accepted"])
