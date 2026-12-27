"""Replay a small fictional newsroom queue with deterministic explanations."""
import json
from dataclasses import dataclass, asdict
from historical.entities import normalize_entity_name
from historical.names import normalize, tokenize_name
from historical.clustering import jaccard_similarity
from historical.memory import Similarity


@dataclass(frozen=True)
class Bulletin:
    id: str
    desk: str
    when: str
    headline: str
    organisation: str


QUEUE = (
    Bulletin("a", "Kite", "2040-05-01T08:00:00Z", "Luma opens a paper garden", "L.U.M.A."),
    Bulletin("b", "Reed", "2040-05-01T09:00:00Z", "Luma opens paper garden today", "Luma"),
    Bulletin("c", "Reed", "2040-05-01T09:01:00Z", " Luma opens paper garden TODAY ", "Luma"),
    Bulletin("d", "Kite", "2040-05-01T10:00:00Z", "Luma announces a brass concert", "Luma"),
    Bulletin("e", "Quill", "2040-05-12T10:00:00Z", "Luma opens paper garden again", "Luma"),
)
matcher = Similarity()


def compare(anchor, item):
    def tokens(row):
        return set(tokenize_name(normalize(row.headline)))

    overlap = jaccard_similarity(tokens(anchor), tokens(item))
    affinity = matcher._text_similarity(anchor.headline, item.headline,
                                        {"organisations": [anchor.organisation]},
                                        {"organisations": [item.organisation]})
    freshness = matcher._compute_time_overlap(anchor.when, item.when)
    same = normalize_entity_name(anchor.organisation) == normalize_entity_name(item.organisation)
    # A shared proper name alone can give affinity 1. Require topic overlap too.
    accepted = bool(same and overlap >= 0.5 and affinity >= 0.5 and freshness >= 0.7)
    return dict(anchor=anchor.id, topic=round(overlap, 3), affinity=round(affinity, 3),
                time=freshness, same_organisation=same, accepted=accepted)


def replay(queue):
    stories, decisions, seen = [], [], {}
    for item in queue:
        key = item.desk, item.when[:10], normalize(item.headline), normalize_entity_name(item.organisation)
        if key in seen:
            decisions.append(dict(id=item.id, action="duplicate", original=seen[key]))
            continue
        seen[key] = item.id
        evidence = [compare(group[0], item) for group in stories]
        matches = [i for i, score in enumerate(evidence) if score["accepted"]]
        if matches:
            index = max(matches, key=lambda i: evidence[i]["topic"])
            stories[index].append(item)
        else:
            index = len(stories)
            stories.append([item])
        decisions.append(dict(id=item.id, action="join" if matches else "new",
                              story=stories[index][0].id, comparisons=evidence))
    return dict(stories=[dict(lead=asdict(group[0]), members=[x.id for x in group],
                              desks=sorted({x.desk for x in group})) for group in stories],
                decisions=decisions)


if __name__ == "__main__":
    print(json.dumps(replay(QUEUE), indent=2))
