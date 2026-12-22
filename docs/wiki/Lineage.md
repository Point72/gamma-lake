# Lineage and Write History

Gamma Lake records where every write came from and when. Every write is a transaction with an id, its `write_id`.
The id:

- names the write in the transaction log (`transaction_id`);
- marks every Delta commit the write makes, as the `gammaLakeTag` key of the commit's `commitInfo`;
- is stored with `created_at` in the `feature_metadata` rows the write creates;
- keys the write's row in the `lineage` table, which holds what you passed as `lineage=` plus facts the core records
  about the write.

______________________________________________________________________

## Recording Provenance

Every write method accepts `lineage=`: `add_features`, `add_targets`, `add_as_of_features`, `add_sparse_features`,
`add_index_rows`, `add_runtime_computed_features`, `add_runtime_transforms` and `consolidate_feature_groups`. It
takes a `Lineage` object or a plain `dict` with the same fields. Every field is optional.

```python
from datetime import datetime, UTC
from gammalake import CodeRef, Lineage, RunRef, SourceRef

lake.add_features(
    prices,
    owner="pricing",
    lineage=Lineage(
        sources=[SourceRef(uri="s3://vendor/eod/2024-06-03.parquet", kind="file", etag="9b2c...")],
        upstream_snapshots=["snapshot-id-of-an-input-dataset"],
        code=CodeRef(repo="github.com/acme/pipelines", git_sha="1f3e0c2"),
        run=RunRef(job_id="eod-prices-2024-06-03"),
        parameters={"adjustment": "split"},
        description="EOD prices, split adjusted",
        tags={"vendor": "acme"},
        knowledge_time=datetime(2024, 6, 3, 22, 0, tzinfo=UTC),
    ),
)
```

`knowledge_time` is when the data became available in the real world. It is separate from the primary sort key (event
time) and from `written_at` (when the data reached the lake), so you can tell apart "data for June 3rd" (the
sort key), "known at 22:00 on June 3rd" (`knowledge_time`) and "loaded on June 4th" (`written_at`).

`upstream_snapshots` holds plain string snapshot ids, so lineage does not depend on any particular snapshot
implementation.

To correlate a write with an orchestrator, put the orchestrator's id in `run.job_id`; the `write_id` is always the
transaction id.

______________________________________________________________________

## What Is Captured Automatically

| Column                     | Meaning                                                                                 |
| -------------------------- | --------------------------------------------------------------------------------------- |
| `write_id`, `written_at`   | Transaction id of the write and the UTC time its lineage row was written                |
| `operation`                | `add`, `add_index_rows`, `add_expressions` (runtime-computed features) or `consolidate` |
| `signal_type`, `owner`     | As passed to the write method                                                           |
| `feature_names`            | Features written (empty for `add_index_rows`)                                           |
| `table_addrs`              | Feature tables written, including new tables, padded tables and consolidated tables     |
| `row_count`                | Input rows after de-duplication and null-key filtering                                  |
| `range_start`, `range_end` | Minimum and maximum primary sort key of the input                                       |
| `inputs`                   | JSON: feature versions read by runtime-computed registrations and consolidations        |
| `user`, `host`             | OS user and hostname                                                                    |
| `environment`              | JSON: Python, gamma-lake, polars and pyarrow versions                                   |
| `run.ray_job_id`           | Filled in when Ray is initialized in the writing process and you did not set it         |

Nested values (`sources`, `inputs`, `code`, `run`, `parameters`, `tags`, `environment`) are stored as JSON strings so
the table schema stays stable as `Lineage` gains fields. Decode them with `pl.col("sources").str.json_decode()`.

Use `lineage_capture` to control what is recorded, for example for privacy in shared or open-source environments:

```python
from gammalake import GammaFeatureLake, LineageCapture

lake = GammaFeatureLake(
    base_path="s3://bucket/lake",
    lineage_capture=LineageCapture(capture_user=False, capture_host=False),  # or user="svc-pipeline"
)
```

______________________________________________________________________

## Querying Lineage

```python
lake.lineage()                                     # every write, oldest first
lake.lineage(features=["close"], start=..., end=...)  # writes of these features overlapping a sort-key range
lake.lineage(written_after=datetime(2024, 6, 1, tzinfo=UTC))

lake.history("close")    # one row per write of "close": version in effect, written_at, sources, ...
lake.upstream("close_z")  # provenance graph: runtime roots, previous versions, snapshots, external sources
lake.lineage_frame()      # the raw table as a LazyFrame; filters on scalar columns are pushed into the scan
```

`history(feature)` includes appends that did not create a new version. They carry the current version forward.

`upstream(feature, version=None, max_depth=None)` returns one row per edge, walked breadth first:

- `feature`: a stored feature that a runtime-computed feature reads, at the version recorded when it was registered;
- `previous_version`: the prior version of the same feature, whose rows an overlap or consolidation carried forward;
- `snapshot`: an `upstream_snapshots` entry on a write to that version;
- `source`: a `sources` entry on a write to that version. `detail` holds the full `SourceRef` JSON.

To find the Delta commits of a write, look for its `write_id` under `gammaLakeTag` in each table's commit history,
for example with `deltalake.DeltaTable(path).history()`. The commit that creates a table is marked too.

______________________________________________________________________

## Guarantees and Compatibility

- The lineage row is part of the write's transaction. It is committed after the data, index and metadata tables,
  so a reader never sees lineage for data that is not there, and a write that fails is rolled back with its lineage
  row. Runtime-computed registrations and consolidations, which are not rolled back, raise `PartialWriteError` if
  their lineage row cannot be written after their metadata was.
- `restore_to_timestamp` restores the lineage table along with the rest of the lake.
- Lakes created before lineage existed need no migration. Their `feature_metadata` gains the nullable `write_id` and
  `created_at` columns on the next write, and rows written earlier keep nulls. The `lineage` table is created on
  the next write, or by calling `initialize()` again. Until then, `lineage()` returns an empty frame. gamma-lake 0.2
  keeps reading and writing such lakes; other tools that append to `feature_metadata` directly must append with
  `schema_mode="merge"` once the columns exist.
- The Rust crate takes lineage as a JSON object in `AddOptions::lineage`, `Lake::add_index_rows_with_lineage`,
  `Lake::add_expressions_with_lineage` and `Lake::consolidate_with_lineage`, and reads it back with `Lake::lineage`.
