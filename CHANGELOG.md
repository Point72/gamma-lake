# Changelog

## Unreleased
* [feature] Record write lineage. Every write method accepts `lineage=` (`Lineage`, `SourceRef`, `CodeRef`, `RunRef`), and each write gets a `write_id`. The `write_id` is stored in a new `lineage` system table with automatically captured facts (time, user, host, package versions, Ray job id, sort-key range, row count, tables touched), stamped on `feature_metadata` (new nullable `write_id` and `created_at` columns), and attached to every Delta commit as `gammalake.write_id`. Query it with `GammaFeatureLake.lineage`, `history`, `upstream` and `commits`. `restore_to_timestamp` also restores lineage. Existing lakes need no migration.
* [feature] Add `LineageCapture` to disable or override automatic capture of user, host and environment.
* [feature] Add optional `FrameIO.supports_commit_metadata` and `FrameIO.history` backend hooks.
* [bugfix] `PolarsIO.restore_to_timestamp` no longer fails on tables with no commits after the cutoff.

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
