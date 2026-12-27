# The Peripheral

A historical news intelligence platform that grouped reports about the same story. The service has been decommissioned. This monorepo lets you trace a fictional report from a feed entry to the front page without a network connection.

**[Open the synthetic newspaper](preview.html)** · [Explore the implementation](IMPLEMENTATION.md) · [Inspect the original source paths](PROVENANCE.json)

## Try it in a minute

With Python 3.10 or newer, run these commands from the repository root. The small example uses only the standard library.

```sh
python3 -IBS verify.py
python3 -BS examples/quickstart/demo.py
python3 -BS -m unittest discover -s examples/quickstart
```

Two desks describe the same garden opening. A third report repeats one of them. A concert announcement mentions the same organization but belongs in a different story. The [decision trace](examples/quickstart/README.md) shows why the matcher keeps them apart.

## Follow the full replay

The main replay uses the historical clustering engine and a separate synthetic queue. Seven entries become four distinct reports after filtering and deduplication. The engine groups those into three stories, which the React template renders as a static front page. Download the repository and open `preview.html` directly to see it.

| Stage | Implementation | What to look for |
| --- | --- | --- |
| Ingestion | [Worker](source/worker) | Field selection, timestamps, HTML cleanup and word lists |
| Enrichment | [NLP](source/natural_language_processing) · [Core](source/core/model) | Confidence thresholds, lemmatization and entity normalization |
| Story grouping | [Clustering](source/story_clustering) | Streaming centroids, decay, outliers, graph merging and headline checks |
| Presentation | [React and TypeScript](ui) | Newspaper layout, typography and reduced-motion behavior |
| Persistence | [Reference models](reference) | Historical schemas and form handling, for inspection only |

The full replay uses injected predictions and deterministic vectors. [Implementation notes](IMPLEMENTATION.md) explain how to run it and where the historical code was adapted. [Test cases](source/tests) exercise the algorithms independently of the replay. [Coverage](COVERAGE.md) describes the selected snapshots.

This is a curated historical implementation. Live connectors, production infrastructure, private data and credentials are excluded. Component [licences and credits](notices/) are preserved separately.
