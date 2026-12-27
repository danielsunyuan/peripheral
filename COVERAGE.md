# Component coverage

The table describes the initial five snapshots. The [additional recovery](RECOVERY.json) records 29 inputs separately because they include overlapping revisions, stashes, archive copies and design references. See the [replay guide](source/recovered/README.md) for included behavior and exclusions.

Tracked counts include gitlinks. Included counts refer to unique source paths, including component notices, tests and reference modules. Excluded counts include gitlinks. New adapters, generated output and the additional EUPL text are separate.

| Component | Tracked | Exact | Adapted | Included | Excluded |
|---|---:|---:|---:|---:|---:|
| sentinel-core | 931 | 17 | 8 | 25 | 906 |
| sentinel-natural-language-processing | 48 | 2 | 4 | 6 | 42 |
| sentinel-story-clustering | 51 | 8 | 2 | 10 | 41 |
| atlas-globe-app | 33 | 2 | 0 | 2 | 31 |
| atlas-web-app | 195 | 5 | 0 | 5 | 190 |
| **Selected total** | **1258** | **34** | **14** | **48** | **1210** |

The 48 entries comprise 20 Python implementation or package files, 8 historical test files, 10 reference modules, 5 UI files and 5 component notices. The source and reference modules plus UI contain 6,037 lines including comments and blanks. Historical tests account for another 2,506 lines.

The remaining 18 snapshots contribute no files. They contain 1,145 tracked entries. Other revisions, historical infrastructure, operational data, agent files, unreviewed licences, surveillance and trading workflows, real incident data, location features, secrets, network clients and external model initialization are outside this package. The original private audit retains the individual decisions.
