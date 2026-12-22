# Changelog

## Unreleased
* [feature] Record write lineage. Every write method accepts `lineage=` (`Lineage`, `SourceRef`, `CodeRef`, `RunRef`). Each write's transaction id is its `write_id`: it keys a row of a new `lineage` table, committed and rolled back with the write, holding the caller's lineage and facts the core records (time, operation, owner, features, tables written, row count, sort-key range, feature versions read), plus the user, host, package versions and Ray job id the Python package captures; it is stamped on new `feature_metadata` rows (new nullable `write_id` and `created_at` columns); and it marks every Delta commit of the write, now including the commit that creates a table. Query it with `GammaFeatureLake.lineage`, `lineage_frame`, `history` and `upstream`, or `NativeLake.lineage` and `scan_lineage`. `restore_to_timestamp` also restores the lineage table. Existing lakes need no migration.
* [feature] `LineageCapture` (`GammaFeatureLake.lineage_capture`, `NativeLake(lineage_capture=...)`) turns off or overrides the capture of user, host and environment, and `lineage_path` names the lineage table.
* [feature] The Rust crate records lineage through `AddOptions::lineage`, `Lake::add_index_rows_with_lineage`, `Lake::add_expressions_with_lineage` and `Lake::consolidate_with_lineage`, reads it with `Lake::lineage`, and takes `LakeOptions::lineage_path` and `CreateOptions::tag`.
* [feature] Read and write lakes through a Rust core; `gammalake.native.NativeLake` exposes it directly to Python.
* [feature] The `gamma_lake` Rust crate exposes the core: `Lake` reads and writes lakes over any `TableStore` backend, and `Lake::read_async` reads without blocking.
* [feature] The Rust `Error`, `Op`, `OverlapMode` and `SignalType` enums and the option structs (`LakeOptions`, `AddOptions`, `CreateOptions`, `DeltaOptions`) are `#[non_exhaustive]`.
* [breaking] `GammaFeatureLake` always uses the Rust core. The `run_on_ray_cluster` and `io` fields are removed, along with the `switch`, `wait` and `get` methods, `gammalake.io`, `gammalake.metadata`, `RayObjectReference`, the Python write-path functions (`align_feature_tables`, `update_feature_tables`, `update_index`, `write_metadata`) and the `ray` extra. See [Migrating from 0.2](https://github.com/Point72/gamma-lake/wiki/Migrating-from-0.2).
* [breaking] `add_*` methods return `None`, accept only Polars DataFrames and no longer take `metadata`; writes go to the latest version of each feature. `overlap_mode` takes the place of `metadata` as the positional argument after `owner`.
* [breaking] `add_as_of_features` checks `params`, the `join_asof` arguments that 0.2 passed on when the feature was read, as it writes: a `strategy` other than `backward`, `forward` or `nearest` raises `ValueError`, and arguments other than `strategy`, `tolerance` and `allow_exact_matches` raise `UnsupportedError` unless they cannot change the values read, such as `suffix`.
* [breaking] `GammaFeatureLake.model_copy(update=...)` validates the update. `DEFAULT_INDEX_SCHEMA` is removed; `initialize()` without a schema uses the same default.
* [breaking] Sort keys cannot be float, time, duration or struct columns. Unsigned integer sort keys are stored as signed integers of the same width, and dictionary sort keys as strings.
* [breaking] Datetimes are stored with microsecond precision, zoned datetimes in UTC; arrays are stored as lists and categoricals and enums as strings. Time and duration features raise `UnsupportedError`, as does writing a value that the cast to a feature's stored type would change. Datetime, time and duration features that 0.2 stored as integers keep their types.
* [breaking] A write that conflicts with other writers on each of 10 attempts raises `ConflictError`. Two writers adding the same new feature at once no longer both record it as version 0: the one that runs again writes to it as a later write would.
* [breaking] Errors that 0.2 raised from Polars or `deltalake` are `UnsupportedError`, `ValueError` or `RuntimeError`, or the matching `OSError` subclass, such as `PermissionError`, for I/O failures that come with an operating system error. Once a process has constructed or used a lake, lakes raise `RuntimeError` in any child it forks, including lakes constructed in the child; use the `spawn` or `forkserver` start method.
* [deprecation] `GammaFeatureLake` takes Delta settings as `delta_options=DeltaOptions(compression=..., target_file_size=..., storage_options=...)`; the top-level `compression` and `target_file_size` fields still work but warn: they are moved into `delta_options`, and reading them returns its values. `DeltaOptions` rejects unknown fields.
* [feature] A write commits to a table only if no other writer changed it after the write read it. Otherwise it is rolled back and run again, up to 10 times in all, so concurrent writers adding different features all succeed. Writes from several processes that add index rows still need a lake-wide lock, or the rows added first with `add_index_rows`; see [Concurrent writers](https://github.com/Point72/gamma-lake#concurrent-writers). Reads take no lock and are assumed not to overlap writes. A failed write is rolled back and raises the exception it failed with, noting the step that failed; `PartialWriteError` is raised only when the rollback cannot undo every commit.
* [feature] Add the `lock` option: a per-table lock factory held around every commit.
* [feature] `add_*` methods take `allow_new_index_values=False` to reject, writing nothing, an input with keys not in the index.
* [feature] `base_path` accepts `az://`, `abfss://` and `gs://` URLs as well as local paths and `file://` and `s3://` URLs.
* [bugfix] Rollback undoes only the failed write's commits, preserving other writers' commits. It checks every table first and reverts none if one cannot be reverted without another writer's changes; a table that another writer changes while the rollback runs stops it there.
* [breaking] A feature keeps its kind of signal type: writing a feature or target as an as-of or sparse feature, or an as-of or sparse feature as any other signal type, raises `ValueError` and writes nothing. Features and targets can still be written as each other. 0.2 wrote such writes into the feature's own table, which could leave it misaligned with the index, so that reads returned values at the wrong keys.
* [bugfix] A table that holds a feature or target version and an as-of or sparse version, as 0.2 could leave it, is still padded when the index grows inside its range, so the features and versions in it stay aligned with the index.
* [breaking] Rows are sorted by the primary sort key first, then the other index columns in index order, and `sort_keys` lists them in that order, so tables align with the index wherever the primary sort key is among the index columns.
* [bugfix] Each feature is read the way its own signal type says, also when a table holds features of different signal types, instead of the way the first feature requested from the table is.
* [feature] Store list and struct features; copy-mode overlaps widen numeric types as Polars does.
* [feature] With the `datafusion` extra, `GammaFeatureLake.feature_table` and `NativeLake.feature_table` return features as a DataFusion table for SQL, with filters on sort keys pushed into the scan.
* [feature] Reads scan the files of each Delta table in the order of their sort-key statistics, decoding them in parallel, and sort only tables whose rows are not stored in key order, merging rows stored in a few sorted runs instead. Other Rust backends can do the same through `StoredTable::scan_ordered`.
* [feature] Merge-mode overlaps rewrite the files the input's key range touches with the merged rows in key order, in one Delta write, so merged tables read without sorting. Tables with deletion vectors or without statistics on the primary sort key are still merged with a Delta merge.
* [feature] `GammaFeatureLake.sort_tables` and `NativeLake.sort_tables` rewrite the index and the tables of features or targets whose rows are out of key order, such as tables merged by 0.2, so that reads need not sort them, sorting within `memory_limit` when it is set. Other Rust backends can support it through `StoredTable::rewrite_ordered`.
* [feature] The `GAMMA_LAKE_THREADS` environment variable sets the core's parallelism.
* [cleanup] Lakes written by 0.2.0 read unchanged, and the core writes parquet files with the same settings as the `deltalake` writer.
* [cleanup] `deltalake` is no longer a runtime dependency. `numpy` is a new one, and `pyarrow` 16 and `polars-io-tools` 0.2.6 are the minimum versions.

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
