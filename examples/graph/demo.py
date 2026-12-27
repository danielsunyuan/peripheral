"""Two independent historical processing paths fed by invented fixtures."""
import json
from source.worker.bots.event_extraction import extract_events
from source.worker.bots.knowledge_graph import build_graph

STAMP = "2040-05-04T08:00:00Z"
MENTION = dict(event_type="other", modality="claimed",
               what_text="Luma Press announces a paper garden",
               when_text="next Saturday", why_text="a spring arts festival",
               how_text="a public workshop", confidence=0.8,
               evidence_span="Luma Press announces a paper garden")
RESPONSE = {"choices": [{"message": {"content": json.dumps({"mentions": [MENTION]})}}],
            "usage": {"prompt_tokens": 20, "completion_tokens": 12}}
ITEMS = [{"entity_data": {"persons": [{"name": "Nia Quill", "confidence": 0.9}],
                          "organisations": [{"name": "Luma Press", "confidence": 0.8}]}},
         {"entity_data": {"organisations": [{"name": "LUMA PRESS", "confidence": 0.7}]}}]


TEXT = ("Nia Quill reports that Luma Press announces a paper garden next Saturday "
        "at a public workshop for a spring arts festival.")


def fixture_completion(**request):
    """Return a synthetic Chat Completions response without sending a request."""
    return RESPONSE


def replay():
    result = extract_events(TEXT, STAMP, complete=fixture_completion, model="fixture")
    return {**result, "co_occurrence": build_graph(ITEMS)}


if __name__ == "__main__":
    print(json.dumps(replay(), indent=2))
