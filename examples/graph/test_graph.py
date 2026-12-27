import unittest
from examples.graph.demo import TEXT, ITEMS, STAMP, MENTION, RESPONSE, replay
from source.worker.bots.event_extraction import extract_events, parse_response, validate_mention
from source.worker.bots.knowledge_graph import build_graph


class OfflineChecks(unittest.TestCase):
    def test_usage(self):
        self.assertEqual(parse_response(RESPONSE)["_token_usage"], 32)

    def test_code_fence(self):
        result = parse_response({"choices": [{"message": {"content": "```json\n{}\n```"}}]})
        self.assertEqual(result["_token_usage"], 0)

    def test_publication_is_not_event_time(self):
        self.assertIsNone(validate_mention(dict(MENTION, when_text=STAMP), STAMP)[1]["when_text"])

    def test_invalid_type(self):
        self.assertFalse(validate_mention(dict(MENTION, event_type="unmapped"))[0])

    def test_uncertain(self):
        self.assertEqual(validate_mention(dict(MENTION, modality="?"))[1]["modality"], "unknown")

    def test_short(self):
        self.assertFalse(validate_mention(dict(MENTION, what_text="brief"))[0])

    def test_empty(self):
        self.assertIsNone(build_graph([]))

    def test_deduplication(self):
        self.assertEqual(len(build_graph(ITEMS)["nodes"]), 2)

    def test_relationship(self):
        edge, = replay()["co_occurrence"]["edges"]
        self.assertEqual((edge["type"], edge["weight"]), ("co_occurrence", 0.72))

    def test_graph_bounds(self):
        entities = [{"name": str(i)} for i in range(20)]
        graph = build_graph([{"entity_data": {"persons": entities, "organisations": entities}}])
        self.assertEqual(len(graph["edges"]), 64)
        self.assertEqual(len(graph["top_pairs"]), 3)

    def test_request_and_replay(self):
        from unittest.mock import Mock
        complete = Mock(return_value=RESPONSE)
        result = extract_events(TEXT, STAMP, complete=complete, model="fixture")
        args = complete.call_args.kwargs
        self.assertEqual(args["messages"][-1], {"role": "user", "content": TEXT})
        self.assertEqual(args["response_format"]["type"], "json_object")
        self.assertEqual(result["tokens"], 32)
        self.assertEqual(result["events"][0]["what_text"], MENTION["what_text"])

    def test_reject_unsupported_mentions(self):
        import json
        values = [MENTION, None, dict(MENTION, confidence=2),
                  dict(MENTION, evidence_span="not in the report"), dict(MENTION, when_text=1)]
        content = json.dumps({"mentions": values})
        response = {"choices": [{"message": {"content": content}}]}
        result = extract_events(TEXT, STAMP, complete=lambda **kw: response, model="fixture")
        self.assertEqual(result["rejected"], 4)
        self.assertEqual(len(result["events"]), 1)

    def test_bad_completion(self):
        for data in ({}, {"choices": []}, {"choices": [{"message": {"content": "invalid"}}]}):
            with self.assertRaises(ValueError):
                extract_events(TEXT, STAMP, complete=lambda **kw: data, model="fixture")

    def test_offline(self):
        from unittest.mock import patch
        with patch("socket.socket", side_effect=AssertionError("Unexpected connection")):
            self.assertEqual(replay(), replay())
