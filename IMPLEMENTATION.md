# The Peripheral · historical implementation

The Peripheral was a news intelligence system. It has been decommissioned. This local review package runs its article preparation and story grouping logic against an invented newsroom queue. The source comes from five component snapshots. Ownership and upstream licence clearance are pending.

**Start with [the rendered newspaper](preview.html)**. Open the file directly in a browser. It contains no scripts, live data or remote assets. The historical template includes illustrative market figures and the original pipeline diagram. The synthetic replay supplies the stories. Expand the diagram to see the historical service labels.

## Reproduce the complete replay

Use a POSIX shell with an existing Python 3.13 environment containing NumPy, Beautiful Soup 4, lxml, python-dateutil, langcodes, simplemma and pytest. Set PERIPHERAL_PYTHON to the absolute path of that environment's Python interpreter. The launcher reads its site-packages directory without loading site hooks. Additional package directories may instead be passed after the mode. For rendering, Node, React, React DOM, Babel core, its React and TypeScript presets and the CommonJS transform plugin must already be available. PERIPHERAL_MODULES selects the React dependency directory and defaults to node_modules.

```sh
sh run.sh demo
sh run.sh test
sh run.sh render | cmp - preview.html
python3 -BS check_ui.py
```

The last command requires the Babel CLI named babeljs. The smaller [quickstart](examples/quickstart/) runs without those dependencies.

A successful comparison prints nothing. The saved preview and source remain inspectable without the Atlas dependencies. The Python launcher disables site initialization and automatic pytest plugins, clears inherited configuration and blocks socket connections, binding, name resolution and subprocess creation during replay. Those checks are safeguards, not a security sandbox.

## Follow one report

1. [replay.py](replay.py) supplies seven fictional entries as already parsed feed dictionaries. The [RSS adapter](source/worker/collectors/rss_collector.py) handles field selection, UTC conversion and article identity. [BaseCollector](source/worker/collectors/base_collector.py) filters drafts and media placeholders, strips markup, attaches labels and serializes the original [NewsItem](source/worker/types.py). The replay suppresses one repeated hash.
2. [RoBERTa output handling](source/natural_language_processing/roberta.py) filters injected predictions. [NLP cleanup](source/natural_language_processing/post_process.py) uses real lemmatization, punctuation cleanup and entity deduplication. [Wordlist matching](source/worker/bots/wordlist_bot.py) finds the two garden reports. [Core normalization](source/core/model/entity_utils.py) standardizes organization names. No model weights are loaded.
3. [ItemLevel](source/story_clustering/item_level.py) maps reports to stories and applies the headline gate. [Online clustering](source/story_clustering/online_clustering.py) assigns articles, maintains centroids and decays stale clusters. [Post-optimization](source/story_clustering/post_optimization.py) contains the outlier detector and both merging algorithms. [Keyword extraction](source/story_clustering/keyword_extraction.py) combines entity counts and vocabulary similarities. [offline.py](offline.py) substitutes deterministic token vectors for embeddings and disables persistence.
4. The four surviving reports form three groups, [0, 1], [3] and [4]. [render.cjs](render.cjs) passes these groups to the original [front page](ui/FrontPageTabloid.tsx). It substitutes an ornament for the image, omits search markup and provides local CSS. The React components are transpiled and rendered to static HTML. No Next.js server or full application build is involved.

## Scope and verification

See [coverage](COVERAGE.md) and [per-file provenance](PROVENANCE.json). The ten files under reference/ document the historical persistence models, validation and frontend form handling. They were syntax-checked only. Do not start the historical application. The conflict tests cover stable serialization and ordering, without database writes.

The offline suite passed 271 cases, including nine new replay checks and 262 cases from historical tests. The tests cover timestamps, entity cleanup, keyword extraction, clustering, conflict ordering and incremental output. The performance tests are machine dependent. Synthetic vectors and injected predictions cannot establish production accuracy or latency.

Two original keyword tests failed before the local fixes. Explicit empty vocabularies now stay empty and zero centroids no longer produce arbitrary terms. The HTML normalizer now supplies regex flags by name to avoid accidentally limiting replacements. Original checkouts are unchanged. See PROVENANCE.json for other differences, including excluded network paths, empty demonym tables and dependency adapters.

## Event and graph replay

The [standalone example](examples/graph/README.md) adds 14 standard-library tests for extraction and graph logic. Its synthetic inputs are independent of the newspaper replay.

## Additional recovered components

[The recovery guide](source/recovered/README.md) covers the separate offline pipeline, including early event scoring, entity linking, retrieval evaluation and the interactive explorer. Its 30 Python cases and five JavaScript tests run independently of the suites above.

## Credits

See the [component licences and upstream notices](notices/) and [source records](PROVENANCE.json).
