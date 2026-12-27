# The Peripheral

The Peripheral grouped news reports into stories, extracted events with the OpenAI API and linked entities in a knowledge graph. The service has been decommissioned. This monorepo lets you trace a fictional report from a feed entry to the front page without a network connection.

**[Open the synthetic newspaper](preview.html)** · [Explore the implementation](IMPLEMENTATION.md) · [Inspect the original source paths](PROVENANCE.json)

## Explore a story across desks

Open [the story explorer](ui/explorer/index.html) from a local checkout. Select **Nia Quill** to highlight the artist’s name, then follow a related report. The selection follows you across articles. All four reports are fictional, and the explorer runs offline.

To inspect how the pipeline handles a duplicate report, run the [recovered Python example](source/recovered/README.md) from the repository root.

```sh
python3 -BS -m source.recovered.demo
python3 -BS -m unittest source.recovered.test_historical source.recovered.test_replay
```

The replay turns four incoming reports into three distinct articles, links desks to publishers, validates quoted text and decides whether two reports belong to the same event. It then builds a knowledge graph and compares two ways of retrieving relevant passages. The [source map](RECOVERY.json) distinguishes historical code from new offline adapters.

## Try the original quickstart

With Python 3.10 or newer, run these commands from the repository root. The small example uses only the standard library.

```sh
python3 -IBS verify.py
python3 -BS examples/quickstart/demo.py
python3 -BS -m unittest discover -s examples/quickstart
```

Two desks describe the same garden opening. A third report repeats one of them. A concert announcement mentions the same organization but belongs in a different story. The [decision trace](examples/quickstart/README.md) shows why the matcher keeps them apart.

## OpenAI event extraction and knowledge graph

The original pipeline used OpenAI Chat Completions to turn news text into event mentions. A separate worker grouped entity annotations across reports and built a graph for each story. Run both paths locally with Python 3.10 or newer. The example supplies a synthetic API response and fictional entity annotations, so it needs no API key or network connection.

```sh
python3 -BS -m examples.graph.demo
python3 -BS -m unittest examples.graph.test_graph
```

- [Event extraction](source/worker/bots/event_extraction.py) builds the request, parses JSON, counts tokens and checks the evidence against the report. A publication timestamp alone does not establish when the event happened.
- [Knowledge graph](source/worker/bots/knowledge_graph.py) merges repeated names and ranks the strongest pairs. In the example, “Luma Press” and “LUMA PRESS” become one node. Its edge to Nia Quill has weight **0.72** from 0.9 × 0.8. This measures co-occurrence in a story and cannot establish a real-world relationship.

[Read the example and its limitations](examples/graph/README.md).

## Follow the newsroom replay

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
