# Replaying the recovered components

The example starts with four fictional reports, including a duplicate. A content hash collapses them into three articles. Two desks describe the same paper garden. Their reports carry annotations for Nia Quill and Luma Press. A third article concerns a workshop.

Run these commands from the repository root with Python 3.10 or later. Node 18 or later is only needed for the last command.

```sh
python3 -BS -m source.recovered.demo
python3 -BS -m unittest source.recovered.test_historical source.recovered.test_replay
node --test ui/explorer/check.cjs
```

## Reading the results

| Result | Interpretation |
| --- | --- |
| `story_sources` | Two distinct input desks contributed reports. This count cannot establish editorial independence. |
| `publishers` | Each desk joins to a publisher when the association is known. An unmatched desk retains a null value. |
| `mention.confidence` | The early extractor awarded points for populated fields. The fictional mention scores 0.85. It is a completeness heuristic, not a probability. |
| `decision` | The original decision rules use cutoffs of 0.65 and 0.85. This example supplies text similarity in place of the production candidate score. |
| `graph` | The existing graph worker connects entities mentioned in the same story. Its edge weight has a different meaning from mention confidence. |
| `retrieval` | Two local encoders compare term frequency with binary term presence. The evaluator compares top results, overlap, Jaccard similarity and score drift. It cannot measure the accuracy of a hosted model. |

## What came from the archive

- [Articles](articles.py) combines the older Hermes content hash and Sentinel tag normalization and source counts with a new in-memory publisher join and batching helper.
- [Extraction](extraction.py) keeps the provider initialization order found in the April NLP stash. Only an explicitly supplied registry is used. The span filter accepts exact text ranges, removes duplicates and excludes generic terms. Tests supply a mock registry.
- [Events](events.py) restores early mention construction, event merging, temporal proximity and entity overlap. Six March revisions share the same confidence rule. The seventh revises timestamp handling, which matches the [existing sanitizer](../worker/bots/event_extraction.py). The [historical cases](test_historical.py) use local fixtures in place of a worker database.
- [Retrieval](retrieval.py) adapts the earlier ETL passage windows and ranked retrieval to in-memory records. The evaluation uses a new implementation of the February comparison metrics. The original shelf had no root licence. No archived database scripts or model weights are distributed.
- [Story explorer](../../ui/explorer/index.html) adapts the staging branch’s article highlighting, entity projections, related-story selection and media classification. Open the file locally with its neighboring script. The new interface uses four invented stories and has no remote lookup.

[Recovery records](../../RECOVERY.json) identify input versions, hashes and the scope of each adaptation. Multiple inputs can inform a single file. The original Git histories remain outside this repository. The Sentinel component notices also cover the matching entity-context notice. See the [archived ETL notice](../../notices/openconflict-etl.md), [upstream licence](../../notices/EUPL-1.2.md) and [web notice](../../notices/atlas-web-app.md).

The examples omit credentials, original records, geocoding, live ingestion, database writes, operational monitoring, deployment and backfill commands. No model, browser service or external endpoint is required.
