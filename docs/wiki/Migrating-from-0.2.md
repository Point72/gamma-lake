# Migrating from 0.2

Gamma Lake 0.3 reads and writes lakes through a Rust core instead of Python and Ray. The Delta layout is unchanged: 0.2
and 0.3 open the same lakes, and `make test-compat` checks that each engine reads what the other wrote. 0.3 stores some
column types differently and rejects others; see [Column types](#column-types).

## Installation

Wheels contain the compiled core and are built for Linux (x86_64 and aarch64) and macOS (arm64). Other platforms
[build from source](Build-from-Source), which needs a Rust toolchain. `ray` and `deltalake` are no longer dependencies,
and the `ray` extra is gone. `numpy` is a new dependency, and `pyarrow` 16 and `polars-io-tools` 0.2.6 are the minimum
versions.

## `GammaFeatureLake` fields

Passing a removed field raises a pydantic `ValidationError` (`Extra inputs are not permitted`). `compression` and
`target_file_size` still work, with a `DeprecationWarning`, and are moved into `delta_options`, whether they are
passed to the constructor, assigned or passed to `model_copy(update=...)`; reading them returns the values in
`delta_options`. Unlike 0.2's, `model_copy(update=...)` validates the update, as the constructor validates its arguments.

| 0.2                       | 0.3                                                                                                                            |
| ------------------------- | ------------------------------------------------------------------------------------------------------------------------------ |
| `io=PolarsIO(...)`        | Removed; the core does all I/O. Object store options and credentials go in `delta_options=DeltaOptions(storage_options={...})` |
| `compression=...`         | Deprecated; `delta_options=DeltaOptions(compression=...)`                                                                      |
| `target_file_size=...`    | Deprecated; `delta_options=DeltaOptions(target_file_size=...)`                                                                 |
| `run_on_ray_cluster=True` | Removed; writes run on the core's threads                                                                                      |

`memory_limit` and `lock` are new; see [Native Engine](Native-Engine) and "Concurrent writers" in the README.

## Methods

| 0.2                                                      | 0.3                                                                                                   |
| -------------------------------------------------------- | ----------------------------------------------------------------------------------------------------- |
| `add_features(df, metadata=...)` and the other `add_*`   | `metadata` is removed; writes go to the latest version of each feature. `comments` and `tags` are new |
| `add_*(..., owner, metadata, overlap_mode)`              | `overlap_mode` takes the place of `metadata` after `owner`; pass arguments after `df` by keyword      |
| `add_*` and `add_index_rows` return a list               | They return `None`                                                                                    |
| `add_as_of_features(df, params)`                         | `params` are checked as the feature is written, not when it is read; see [Errors](#errors)            |
| `add_*` and `add_index_rows` with a Ray object reference | Pass a `polars.DataFrame`                                                                             |
| `switch`, `wait` and `get`                               | Removed with Ray                                                                                      |
| Tables merged with `overlap_mode="merge"`                | Read with a sort until `sort_tables()` rewrites them in key order; see [Native Engine](Native-Engine) |

## Modules and functions

| 0.2                                                                                  | 0.3                                                            |
| ------------------------------------------------------------------------------------ | -------------------------------------------------------------- |
| `import gammalake`                                                                   | `import gamma_lake`: the package is renamed                    |
| `gammalake.io` (`FrameIO`, `PolarsIO`)                                               | Removed                                                        |
| `gammalake.metadata`                                                                 | Removed; the core creates and writes the metadata tables       |
| `DEFAULT_INDEX_SCHEMA`                                                               | Removed; `initialize()` without a schema uses the same default |
| `align_feature_tables`, `update_feature_tables`, `update_index` and `write_metadata` | Removed; they were steps of the Python write path              |
| `gammalake._types.RayObjectReference`                                                | Removed                                                        |

## Column types

The core stores Arrow types that Delta supports, and converts or rejects the rest:

| Column                                     | 0.3                                                                                                                                                                                                                                              |
| ------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Sort key: float, time, duration or struct  | Rejected by `initialize`; writes to a lake 0.2 created with a float sort key raise `UnsupportedError`, as do as-of and sparse reads matched on one                                                                                               |
| Sort key: unsigned integer                 | Stored as the signed integer of the same width                                                                                                                                                                                                   |
| Sort key: dictionary or categorical        | Stored as string                                                                                                                                                                                                                                 |
| Sort key or feature: `ns` or `ms` datetime | Stored as `us`; a value with sub-microsecond precision raises `UnsupportedError`                                                                                                                                                                 |
| Sort key or feature: zoned datetime        | Stored as UTC                                                                                                                                                                                                                                    |
| Feature: time or duration                  | Rejected with `UnsupportedError`                                                                                                                                                                                                                 |
| Feature: array                             | Stored as list                                                                                                                                                                                                                                   |
| Feature: categorical or enum               | Stored as string                                                                                                                                                                                                                                 |
| Feature written with a new type            | Appends and merges cast to the stored type; a value the cast would change, such as `3.5` into an integer, raises `UnsupportedError`. A copy-mode overlap stores the feature at the wider of the two types, as concatenating them in Polars would |

0.2 stored `ns` and `ms` datetime, time and duration features as integers and recorded their types in the Delta table
description. 0.3 reads them with those types, as 0.2 does, and writes them the same way, including the copies that
`overlap_mode="copy"` and `consolidate_feature_groups` make, so each version reads what the other wrote. 0.2 recorded no
time zone, so zoned datetimes it stored this way read back naive, in UTC, in both versions, and writing zoned values to
them raises `UnsupportedError`.

## Alignment

0.3 keeps every table that holds a feature or target version aligned with the index, also where 0.2 could not:

- A feature keeps its kind of signal type: writing a feature or target as an as-of or sparse feature, or an as-of or
  sparse feature as any other signal type, raises `ValueError` and writes nothing. Features and targets can still be
  written as each other. 0.2 wrote such writes into the feature's own table, which could leave it misaligned.
- A table that 0.2 left holding a feature or target version and an as-of or sparse version is still padded when the
  index grows inside its range. 0.2 stopped padding it, misaligning the features left in it.
- Rows are sorted by the primary sort key first, then the other index columns in index order, and `sort_keys` lists them
  in that order. 0.2 sorted them in index order, which misaligned tables when the primary sort key was not the first
  index column; such lakes now read in the new order.
- Features of different signal types in one table are each read the way their own signal type says. 0.2 read every
  feature of a table the way the first one requested was read.

Tables 0.2 already misaligned stay so. `NativeLake(base_path, validate=True)` compares every table read by position with
the index and raises on a mismatch.

These guarantees assume that writes from several processes do not overlap and that reads do not overlap writes, as in
0.2: hold a lake-wide lock around each call where they could. See "Concurrent writers" in the README.

## Errors

A write that loses a race with another writer is rolled back, leaving the tables it created unreferenced, and is run
again, planned anew from the lake as the other writer left it, up to 10 times in all. Writes that add features commit to
the shared metadata tables, so writers conflict even when they add different features; the retries let them all succeed,
as in 0.2, but each retry writes the data again. A write that adds no index rows does not commit to the index, though,
so it cannot see index rows that another process adds meanwhile: writes from several processes that add index rows need
a lake-wide lock, or the rows added first with `add_index_rows`, as "Concurrent writers" in the README describes. Two
writers adding the same new feature both succeed too, but where 0.2 recorded both as version 0, the one that runs again
writes to the feature as any later write would, for example as a new version.
A write that conflicts on every attempt raises `ConflictError`, and can be run again. A write that fails otherwise is
rolled back and, as in 0.2, raises the exception it failed with; a note names the step that failed. If the rollback
cannot undo every commit, because another writer has since rewritten a table, the write raises `PartialWriteError`,
which names the tables that may hold part of it. Requests the core cannot serve raise `UnsupportedError`. All three are
importable from `gamma_lake`. Errors that 0.2 raised from Polars or `deltalake` are now `UnsupportedError`, `ValueError`
or `RuntimeError`. I/O failures that come with an operating system error raise the matching `OSError` subclass, such as
`PermissionError`, instead; others, such as object store errors, raise `RuntimeError`.

`add_as_of_features` checks `params`, the `join_asof` arguments that 0.2 passed on when the feature was read, as it
writes: a `strategy` other than `backward`, `forward` or `nearest` raises `ValueError`, and arguments other than
`strategy`, `tolerance` and `allow_exact_matches` raise `UnsupportedError` unless they cannot change the values read,
such as `suffix`.

The core's threads do not survive `fork`. Once a process has constructed or used a lake, lakes raise `RuntimeError` in
any child it forks, including lakes constructed in the child. Start child processes with the `spawn` or `forkserver`
method.
