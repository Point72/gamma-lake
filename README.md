<br />
<a href="https://github.com/point72/gamma-lake#gh-light-mode-only">
  <img src="https://github.com/point72/gamma-lake/raw/main/docs/img/light.png?raw=true#gh-light-mode-only" alt="gamma-lake logo" width="400"></a>
<a href="https://github.com/point72/gamma-lake#gh-dark-mode-only">
  <img src="https://github.com/point72/gamma-lake/raw/main/docs/img/dark.png?raw=true#gh-dark-mode-only" alt="gamma-lake logo" width="400"></a>
<br/>
<br/>

[![Build Status](https://github.com/Point72/gamma-lake/actions/workflows/build.yaml/badge.svg?branch=main&event=push)](https://github.com/Point72/gamma-lake/actions/workflows/build.yaml)
[![codecov](https://codecov.io/gh/Point72/gamma-lake/branch/main/graph/badge.svg)](https://codecov.io/gh/Point72/gamma-lake)
[![License](https://img.shields.io/github/license/Point72/gamma-lake)](https://github.com/Point72/gamma-lake)
[![PyPI](https://img.shields.io/pypi/v/gamma-lake.svg)](https://pypi.python.org/pypi/gamma-lake)

## Overview

Gamma Lake is a **feature store** built on [Delta Lake](https://delta.io/), designed for efficient storage, versioning,
and retrieval of time-indexed features. Reads and writes run in a shared Rust core exposed as a Rust crate and Python
extension; the Python package returns [Polars](https://pola.rs/) DataFrames.

It was built to solve the real-world pain points that teams encounter when using flat Parquet files for ML feature
storage: expensive column additions, no versioning, and painful cross-team collaboration.

## C ABI

`rust/capi` builds `libgamma_lake_capi`, a C ABI over the Rust crate with the
generated header `rust/capi/include/gamma_lake.h` and a hand-written C++ wrapper
`gamma_lake.hpp` beside it. Wheels ship the library under `gammalake/lib` and
both headers under `gammalake/include/gamma_lake`, and the Python extension
links against it rather than compiling the crate in. The tests compile a C and a
C++ program against the installed package to prove the wheel is consumable. Other
projects build against the installed wheel with `gammalake.get_include()`,
`get_library_dirs()`, `get_libraries()`, and `get_prefix()`.

`HATCH_RS_LIBRARY_SOURCE` chooses where the library comes from at build time:
`bundled` (the default, for wheels), `external` (a prebuilt library found
through `HATCH_RS_LIBRARY_ROOT`, pkg-config, or the conda prefix), or `direct`
(compile the crate in).

## Why Gamma Lake?

The most common alternative — storing features in per-day Parquet files — breaks down quickly:

| Problem                                                  | Gamma Lake's answer                                                                                                                               |
| -------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------- |
| Adding a new feature group rewrites *all* existing files | Gamma Lake writes each new feature group to its own Delta table and leaves existing files alone                                                   |
| Multiple teams can't write features in parallel          | Feature groups are separate Delta tables, and a write that conflicts is rolled back and then rerun; see [concurrent writers](#concurrent-writers) |
| No versioning or audit trail                             | Delta Lake's transaction log provides full time-travel and version history                                                                        |
| Cross-group reads require expensive joins                | Gamma Lake maintains a master index; reads are aligned horizontal concatenations                                                                  |
| Experimental features pollute production data            | Features carry `owner` and `version` metadata; `read()` accepts a filtered metadata frame                                                         |

See [performance](https://github.com/Point72/gamma-lake/wiki/Performance) for how Gamma Lake compares with per-day Parquet files.

## Key Features

- **Sortable index** — a master index table ensures all feature groups stay aligned for efficient range-filtered reads
- **Rust core** — reads and writes run in Rust on delta-rs and DataFusion, callable from Python and Rust
- **Feature versioning** — every new feature and new version records its owner and version; read any historical version by
  filtering the metadata frame
- **Multiple signal types** — standard features, as-of features, sparse features, and runtime-computed features
- **Native Delta Lake storage** — ACID transactions, schema enforcement, and time-travel out of the box
- **Local or cloud** — `base_path` accepts a local directory or a `file://`, `s3://`, `az://`, `abfss://` or `gs://` URL
- **Configurable compression** — `zstd` by default, configured through `delta_options`

## Quick Start

```python
import tempfile
from datetime import datetime, timezone

import polars as pl
import pyarrow as pa
from ccflow import ArrowSchema

from gammalake import GammaFeatureLake

# 1. Create and initialise a feature lake
with tempfile.TemporaryDirectory() as tmp:
    lake = GammaFeatureLake(base_path=tmp)
    lake.initialize(
        ArrowSchema.make(
            pa.schema([("timestamp", pa.timestamp("us", tz="UTC")), ("symbol", pa.string())])
        )
    )

    # 2. Build a toy feature DataFrame (timestamp × symbol × features)
    now = datetime(2024, 1, 1, tzinfo=timezone.utc)
    df = pl.DataFrame({
        "timestamp": pl.Series([now]).cast(pl.Datetime("us", "UTC")),
        "symbol":    ["AAPL"],
        "momentum":  [0.42],
        "vol_20d":   [0.18],
    })

    # 3. Write features
    lake.add_features(df, owner="my-team")

    # 4. Read features back
    result = lake.read(["momentum", "vol_20d"])
    print(result)

    # 5. Inspect metadata
    print(lake.feature_metadata_frame().collect())
```

## How Gamma Lake Works

### The index and feature groups

Gamma Lake assumes each feature row has a unique, strictly ordered tuple key. In finance, `(timestamp, symbol)` is a
common choice. A lake stores one master index Delta table and one Delta table per feature group:

![Gamma Lake index and feature groups](docs/assets/gammalake/20250728092757.png)

Dense feature groups persist rows in canonical index order over their covered range. Missing rows inside that range
are stored explicitly for alignment, while a group may remain shorter when the index grows only beyond its latest
update. Reads never need keyed joins: the reader pads any missing trailing values during horizontal concatenation. Delta
files are not assumed to be physically ordered; each source's files are read in the order of their primary-sort-key
statistics, and the source is sorted by the primary sort key, then the other index columns, before assembly only when
its rows still come out of that order.

New sparse tables are not padded, and new as-of tables are. Later writes to either kind can add null rows for index keys
the input does not hold, unless every input row is a new index key. Neither kind is read by position: their read paths
first align them to the bounded master index with as-of and left joins, respectively, before they enter the same
positional assembly path. A feature keeps its kind of signal type, so as-of and sparse features keep tables of their own;
writing a feature as another kind raises, though features and targets can be written as each other. A table that 0.2
left holding versions of both kinds is still padded as a dense feature group, and each feature is read the way its own
signal type says.

### Reading features

A read:

1. Resolves the minimum set of feature-group tables containing the requested features.
1. Applies range and supported sort-key predicates to the master index and each source.
1. Reads each source in the same key order, sorting only sources whose rows are not stored in that order.
1. Takes keys from the master index, drops duplicate keys from feature groups, and concatenates the feature values
   horizontally.

![Reading aligned feature groups using the index](docs/assets/gammalake/20250728093051.png)

This positional concatenation is the central Gamma Lake invariant: it avoids repeated key hashing and multi-way joins
as feature groups accumulate.

Feature groups do not need to end at the same index value:

![Partially updated feature groups](docs/assets/gammalake/20250728093638.png)

The reader pads shorter groups with implicit trailing nulls during horizontal concatenation:

![Concatenated feature groups with implicit nulls](docs/assets/gammalake/20250728093712.png)

The nulls are not stored in the shorter Delta tables. A useful mental model separates persisted values from the
implicit aligned tail:

![Persisted and implicit Gamma Lake values](docs/assets/gammalake/20250728093901.png)

### Adding new rows and feature groups

When incoming keys extend beyond the current range, Gamma Lake writes the feature values and appends the keys to the
master index once. Untouched dense groups may remain shorter because their missing trailing values are implicit.
Adding or updating a dense group writes explicit alignment rows for gaps inside that group's covered range.

For example, appending values that continue a partially updated group requires no other table changes:

![New values that continue an existing feature group](docs/assets/gammalake/20250728093926.png)

![Feature group after a straightforward append](docs/assets/gammalake/20250728094124.png)

If an append skips index values inside the group's covered range, Gamma Lake stores null alignment rows for those
internal gaps:

![New values with gaps in the covered range](docs/assets/gammalake/20250728094155.png)

![Feature group padded across internal gaps](docs/assets/gammalake/20250728094204.png)

Independent updates to multiple groups can run together:

![Simultaneous updates to multiple feature groups](docs/assets/gammalake/20250728094723.png)

![Feature groups after simultaneous updates](docs/assets/gammalake/20250728094834.png)

The resulting read remains positionally aligned:

![Concatenated result after simultaneous updates](docs/assets/gammalake/20250728094920.png)

New keys can also fall inside the existing master-index range:

![New index values inside the existing range](docs/assets/gammalake/20250728095001.png)

Groups covering that range receive explicit alignment rows where needed. Groups whose covered prefix ends before the
new key remain untouched:

![Feature groups after inserting a new index value](docs/assets/gammalake/20250728095036.png)

The read result combines stored values with implicit trailing nulls:

![Read result after inserting a new index value](docs/assets/gammalake/20250728095341.png)

![Stored and implicit null values after the update](docs/assets/gammalake/20250728100128.png)

Backfills can therefore be expensive. Adding a new secondary-key value across historical primary-key periods may
require alignment updates to many feature groups; adding it only for future periods does not.

To write only to keys already in the index, pass `allow_new_index_values=False` to an `add_*` method: an input holding
any new key raises `ValueError` and writes nothing.

If incoming rows overlap existing rows, `overlap_mode="copy"` creates a new versioned Delta table, while
`overlap_mode="merge"` performs an in-place Delta merge. Both paths preserve the alignment invariant.

Consider an update to a partially populated feature group:

![Partially populated feature group before an overlap](docs/assets/gammalake/20250728100359.png)

![Overlapping feature values](docs/assets/gammalake/20250728100441.png)

The default copy mode creates a new version while retaining the previous table:

![Versioned copy of an overlapping feature group](docs/assets/gammalake/20250728100529.png)

Merge mode instead updates the current physical table:

![Merged overlapping feature group](docs/assets/gammalake/20250728100701.png)

Default reads select the latest feature version. Copy mode preserves earlier physical tables that can be selected by
filtering the metadata frame. Merge mode reuses the current table and does not retain pre-merge values as a separate
feature version.

### Lazy reads

`read(..., materialized=False)` returns a LazyFrame. Explicit `start` and `end` arguments are applied by the Rust
read. Predicates added later to the LazyFrame on sort keys (comparisons, `is_in`, `is_between` and null tests) are
pushed into the native scan; Polars applies every predicate to the result.

### Querying with DataFusion

With the `datafusion` extra (`pip install gamma-lake[datafusion]`), `feature_table()` returns features as a table for
[DataFusion](https://datafusion.apache.org/python/) SQL:

```python
import datafusion

ctx = datafusion.SessionContext()
ctx.register_table("features", lake.feature_table(["feature_a", "feature_b"]))
ctx.sql("SELECT symbol, avg(feature_a) FROM features WHERE timestamp >= '2024-01-01' GROUP BY symbol").to_polars()
```

`SELECT *` returns what `read()` returns, and filters on sort keys are pushed into the read. The `datafusion` package
must have the same major version as the DataFusion gamma-lake is built with (55); see
[Native Engine](https://github.com/Point72/gamma-lake/wiki/Native-Engine#querying-with-datafusion) for details.

### Concurrent writers

Gamma Lake assumes that writes to a lake do not overlap, and that reads do not overlap writes. It runs writes from one
process one at a time and leaves the rest to the caller:

- Writes from several processes must hold one lake-wide lock around each `add_*`, `add_index_rows`,
  `consolidate_feature_groups`, `annotate`, `restore_to_timestamp` and `sort_tables` call: a file lock on a shared file system, for
  example, or a lock service for an object store. Without one, writes are assumed to run one at a time; two that
  overlap can misalign the lake's tables when either adds index rows, even if they write different keys and features.
  Writes that add no index rows, as `allow_new_index_values=False` ensures, may overlap one another.
- Reads take no lock. A read that overlaps a write, from this process or another, can see part of the write, with
  tables misaligned with the index. Hold the lake-wide lock around reads too, or read only while no write runs.

Reading through a `gammalake.native.NativeLake` opened with `validate=True` detects misaligned tables.

A write commits to several Delta tables: the feature tables first, then the index, then the metadata tables, so
metadata becomes visible only after the feature and index writes succeed. Each commit is atomic, and writes to one
lake from a single process run one at a time.

A write commits to a table only if the table has not changed since the write read it. If another process committed to it
in between, the write stops there and the tables it already committed to are [rolled back](#transactions-and-rollback).
The write is then run again, planned anew from the lake as the other process left it, up to 10 times in all, after a
random wait of up to 50 ms that doubles with each attempt, to at most 1 s. Every write commits to the shared metadata
tables, so concurrent writers conflict even when they add different features; the retries let them all succeed, but each
retry writes the data again. If two writers add the same new feature, the one that runs again writes to it as any later
write would, for example as a new version. A write that conflicts on every attempt raises `ConflictError`, and the lake
is unchanged, so the write can be run again. If a rollback cannot complete, the write raises `PartialWriteError`
instead, and the lake holds part of the write.

For writers in several processes on an object store without atomic commits, also pass `lock`: a callable that takes the
absolute path or URL of a table and returns a context manager. Gamma Lake enters it around each commit to that table, so
commits to one table from different processes run one at a time. Reads take no lock.

The `lock` option serialises commits to one table; it is not the lake-wide lock above, and it does not make a write
atomic. A write plans where its rows go in the index before it commits, and a write that adds no index rows, like
`consolidate_feature_groups`, reads the index without committing to it. If another process extends the index in
between, the tables can end up misaligned, even when the two writes touch different keys and features. That is why
writes that may overlap need the lake-wide lock, or index rows added up front with `add_index_rows` and
`allow_new_index_values=False` on the writes that run at the same time.

```python
import hashlib

from filelock import FileLock

def table_lock(table: str) -> FileLock:
    return FileLock(f"/shared/locks/{hashlib.sha1(table.encode()).hexdigest()}.lock")

lake = GammaFeatureLake(base_path="s3://my-bucket/features", lock=table_lock)
```

An exception raised by the lock propagates unchanged once the write is rolled back. If part of the write committed and
could not be rolled back, a `PartialWriteError` is raised instead, with the lock's exception as its cause. A table
whose lock failed to release after its commit counts as committed, and is rolled back with the others.

### Metadata and versioning

Every new feature, and every new version of one, records its name, version, owner, table address, signal type, and
optional feature parameters. Appending rows to the latest version records nothing new.
`read()` selects the latest version by default; pass a filtered metadata frame to select an owner or historical
version explicitly.

| Concept               | Implementation                                                    |
| --------------------- | ----------------------------------------------------------------- |
| Master index          | One Delta table containing every configured sort-key tuple        |
| Dense feature group   | Canonically ordered rows; missing trailing index values implicit  |
| As-of or sparse group | Sparse physical table aligned to the index during reads           |
| New index rows        | Extend the index once; preserve aligned prefixes                  |
| Overlapping rows      | Versioned copy or Delta merge                                     |
| Cross-group assembly  | Predicate-distributed positional horizontal concatenation         |
| Versioning            | Append-only metadata records owner and version per feature column |
| Write tracking        | Append-only transaction log; failed writes are rolled back        |

### Transactions and rollback

Each `add_*` write of rows is recorded in the append-only `transaction_log` table as `pending`, then `success`. A
transaction's current status is its row with the latest `updated_at`. If a write fails after committing to some
tables, it is recorded as `failed`, its commits are undone on each table it committed to, and it is recorded as
`rolled_back`; the write then fails as if it had committed nothing. Tables it created are left in place,
unreferenced, so reads never see them. A write [run again](#concurrent-writers) after a conflict records each attempt
as a transaction of its own. A `failed` or `rolled_back` row that cannot be written, even after waiting and retrying,
is not reported, as the write raises its own error, so the log can still show such a write as `pending`.

Rollback identifies the failed write's commits by transaction id and preserves unrelated writers' commits. If the
write cannot be undone without removing another writer's changes, it is not rolled back; it remains `failed` and raises
`PartialWriteError` naming the affected tables. Every table is checked before any is reverted, so this normally leaves
the tables as the write left them; a table that another writer changes while the rollback runs stops it there, after
the tables already reverted. Other operations, such as `annotate`, `consolidate_feature_groups`, `sort_tables` and
runtime-feature methods, are not logged.

## Documentation

| Document                                                                             | Description                                                 |
| ------------------------------------------------------------------------------------ | ----------------------------------------------------------- |
| [Architecture](#how-gamma-lake-works)                                                | Index design, feature groups, and append/merge semantics    |
| [Best practices](https://github.com/Point72/gamma-lake/wiki/Best-Practices)          | Recommended versioning, update, and parallel-write patterns |
| [Performance](https://github.com/Point72/gamma-lake/wiki/Performance)                | Comparison with per-day Parquet files                       |
| [Benchmarking](https://github.com/Point72/gamma-lake/blob/main/docs/benchmarking.md) | Running the read/write benchmarks                           |
| [Native engine](https://github.com/Point72/gamma-lake/wiki/Native-Engine)            | Rust reads and writes, from Python and Rust                 |
| [Migrating from 0.2](https://github.com/Point72/gamma-lake/wiki/Migrating-from-0.2)  | Removed and moved options, methods and modules              |

## Core API

`gammalake.native.NativeLake` exposes the same core with a different contract, for example accepting any Arrow data;
see [Native Engine](https://github.com/Point72/gamma-lake/wiki/Native-Engine#gammafeaturelake-or-nativelake).

```python
from datetime import date

from gammalake import GammaFeatureLake

lake = GammaFeatureLake(base_path="s3://my-bucket/features")

# One-time setup
lake.initialize(schema)

# Writing
lake.add_features(df, owner="team-a")          # standard features
lake.add_targets(df, owner="team-a")           # target/label columns
lake.add_as_of_features(df, params, owner=...) # point-in-time safe features
lake.add_sparse_features(df, owner=...)        # sparse / infrequently-updated features

# Runtime features require an explicit opt-in because stored expressions are executable.
trusted_lake = GammaFeatureLake(base_path="s3://my-bucket/features", enable_runtime_computed_features=True)
trusted_lake.add_runtime_computed_features(exprs, ...)                     # arbitrary Polars expressions
trusted_lake.add_runtime_transforms(["feature_a"], ["abs", "reciprocal"])  # named row-local transforms

# Reading
lake.read(["feature_a", "feature_b"])                        # latest versions
lake.read(["feature_a"], start=date(2023, 1, 1), end=date(2024, 1, 1))  # date range, inclusive
lake.read(lake.feature_metadata_frame()                      # specific owner/version
          .filter(pl.col("owner") == "team-a").collect())

# Metadata inspection
lake.feature_metadata_frame().collect()   # features, versions, owners
lake.table_metadata_frame().collect()     # Delta table details
lake.transaction_log_frame().collect()    # status history of every write
lake.index_frame().collect()              # master index
```

## Installation

`gamma-lake` can be installed via [pip](https://pip.pypa.io) or [conda](https://docs.conda.io/en/latest/), the two primary package managers for the Python ecosystem.

To install `gamma-lake` via **pip**, run this command in your terminal:

```bash
pip install gamma-lake
```

To install `gamma-lake` via **conda**, run this command in your terminal:

```bash
conda install gamma-lake -c conda-forge
```

## Getting Started

See [our wiki!](https://github.com/Point72/gamma-lake/wiki)

## Development

Check out the [contribution guide](https://github.com/Point72/gamma-lake/wiki/Contribute) for more information.

## License

Apache-2.0 — see [LICENSE](LICENSE) for details.

> [!NOTE]
> This library was generated using [copier](https://copier.readthedocs.io/en/stable/) from the [Base Python Project Template repository](https://github.com/python-project-templates/base).
