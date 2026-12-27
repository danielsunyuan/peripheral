# Event extraction and the story graph

This offline companion restores two parts of the archived Python pipeline. From the repository root, run `python3 -BS -m examples.graph.demo` and `python3 -BS -m unittest examples.graph.test_graph`. No key or package installation is needed.

The original OpenAI Chat Completions path parsed structured mentions and claims. Its validation code distinguishes the time a report appeared from the time an event happened. Here a fictional response supplies one claim about a garden workshop. The example uses a new request template and an injected completion function. It includes no live client, original prompt, credentials or production records. Evidence matching confirms only that the quoted text exists.

A separate story worker merged entities across reports and ranked co-occurrences. The example supplies fictional entity annotations independently from the event response. Two spellings of Luma Press resolve to one node. The edge weight is the product of two confidence scores, 0.9 × 0.8. It records a shared story, not a proven relationship or a calibrated probability.

## Provenance

[Provenance](../../PROVENANCE.json) pins the original Sentinel Core source files. The historical functions in [event extraction](../../source/worker/bots/event_extraction.py) and [graph construction](../../source/worker/bots/knowledge_graph.py) were extracted by syntax tree and reformatted. The request adapter, evidence and confidence checks are new. Response decoding and token accounting come from _extract_from_item. The example retains time sanitization and mention validation, with the unused instance parameter removed. Entity merging, sorting, node creation, weighted edges and top pairs come from the original graph builder. The local wrapper caps each category at eight. Geographic data, storage, network calls, runtime timestamps and operational code are omitted. The demo and tests are newly written. See [component and upstream notices](../../notices/).

This subset does not run model inference, event reconciliation or persistent graph storage.
