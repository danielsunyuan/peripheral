# The Peripheral · offline newsroom replay

The Peripheral was a news intelligence system. The historical service has been decommissioned. This small working reconstruction uses original functions from three Sentinel components and includes two original web utilities for separate inspection. All stories and desks below are fictional.

## Run locally

From this directory with Python 3.10 or later, run

```sh
python3 -BS demo.py
python3 -BS -m unittest -v
python3 -IBS ../../verify.py
```

The first command prints a JSON decision trail. No package installation, credentials, databases or live feeds are needed. If Node and the Babel CLI named babeljs with @babel/preset-typescript are already available, run `(cd ../.. && python3 -BS check_ui.py)` for ten additional UI assertions. That check transpiles the two utilities and their test in a temporary directory. It does not type-check or start a web app.

## Read the decisions

| Input | Outcome | Why |
| --- | --- | --- |
| a | New story | Kite reports a paper garden opening |
| b | Join a | Reed uses a different spelling of the same organization. Four of six unique words overlap |
| c | Suppress repeat | Same desk, date, normalized headline and organization as b |
| d | New story | The same organization announces a concert. The name match alone would merge the two topics |
| e | New story | Another garden headline arrives eleven days later |

The output retains the lead report, member IDs and contributing desks. Desk count shows coverage only. It cannot establish truth or independent sourcing.

## Inspect the implementation

1. Start in [demo.py](demo.py). The fixture, replay loop, deduplication key and thresholds were written for this portfolio exercise.
2. Follow the original [entity normalization](historical/entities.py), [tokenization](historical/names.py) and [Jaccard calculation](historical/clustering.py). The [memory methods](historical/memory.py) compare words, proper names, structured references and explicit timestamps.
3. Compare the score for d against b. Name affinity can reach 1 for both. Joining also requires matching normalized organizations, at least 0.5 token overlap, 0.5 affinity and 0.7 time score. A lead stays fixed to avoid merging a long chain of loosely related stories. The loop compares each new item with every lead, so worst-case work is quadratic.
4. Inspect the independent [formatting](../../ui/sanitize.ts) and [motion](../../ui/motion.ts) utilities. Removing formatting does not make arbitrary HTML safe.

This replay assumes ordered, validated synthetic inputs and UTC timestamps. It omits embeddings, live ingestion, model calls, persistence, maps and publication. Different thresholds, language conventions or input order can change the groups. The tests cover this slice only.

[Source records](PROVENANCE.json) and [component notices](../../notices/) accompany this example.
