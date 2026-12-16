# Changelog

## Unreleased
* [feature] Add read-time dataset snapshots: `GammaFeatureLake.snapshot()`, `read(snapshot)`, `read(..., return_snapshot=True)` and JSON-serialisable `DatasetSnapshot` pin the Delta versions of the index, metadata and every data table so a read can be reproduced exactly after later merges, appends, padding, index writes or consolidation.
* [feature] Add non-destructive time travel with `read(..., as_of=datetime)`, matching `restore_to_timestamp` without modifying the lake.
* [feature] Add `GammaFeatureLake.verify()` to check that a snapshot's pinned versions (and optionally its data fingerprint) are still readable, and named snapshots via `freeze()`, `get_snapshot()` and a lazily created `snapshots` system table.
* [feature] Add optional `FrameIO.table_version()` for resolving latest and as-of Delta versions.

## 0.2.0 (09-22-26)
* [cleanup] Remove unused validation types and stale status scaffolding.
* [feature] Use `polars-io-tools` for native LazyFrame Delta writes.
* [docs] Move the architecture deep dive and diagrams into the project README.
* [bugfix] Restore positional concatenation for persisted, aligned GammaLake sources.
* [bugfix] Preserve out-of-range context required by backward, forward, and nearest as-of reads.
* [feature] Add `GammaFeatureLake.add_runtime_transforms` for deterministic row-local runtime transforms with validation and opt-in runtime-computed-feature security.
* [feature] Push sort-key predicates into the global index and eligible feature scans using `polars-io-tools`, while preserving alignment and runtime/as-of context.
* [feature] Add strict aligned-source concatenation using `polars-io-tools` coordinated predicate pushdown.
* [cleanup] Modernize GammaLake Ruff hygiene, including independent `FeatureMetadata` version lists and `TypeError` for unsupported read inputs.
* [cleanup] Resolve `feature_metadata` once per `GammaFeatureLake.read` to avoid repeated Delta-table scans.
* [cleanup] Remove the unused `debug` parameter from `GammaFeatureLake.read`; reads now always return requested features plus sort keys.
* [cleanup] Restrict feature-table data-skipping statistics to `GammaFeatureLake` sort keys.
* [cleanup] Document efficient `GammaFeatureLake` writes and backfills.
* [feature] Add `GammaFeatureLake.add_index_rows` to extend the index without adding features.
