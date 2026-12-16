# Lineage and Write History

Gamma Lake records where every write came from and when. Each call to a write method gets a `write_id`. The id is:

- stored in the `write_id` and `created_at` columns of the `feature_metadata` rows the write creates;
- attached to every Delta commit the write makes, as the `gammalake.write_id` commit metadata key;
- the key of one row in the `lineage` system table, which holds what you passed as `lineage=` plus facts
  captured automatically.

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

Set `Lineage.write_id` to use your own id, for example one from an orchestrator, instead of a generated UUID.

______________________________________________________________________

## What Is Captured Automatically

| Column                     | Meaning                                                                                |
| -------------------------- | -------------------------------------------------------------------------------------- |
| `write_id`, `written_at`   | Id of the write and the UTC time it started (equal to `feature_metadata.created_at`)   |
| `operation`                | The method that made the write, e.g. `add_features` or `consolidate_feature_groups`    |
| `signal_type`, `owner`     | As passed to the write method                                                          |
| `feature_names`            | Features written (empty for `add_index_rows`)                                          |
| `table_addrs`              | Feature tables written, including new tables from copy-mode overlaps and consolidation |
| `row_count`                | Input rows after de-duplication and null-key filtering                                 |
| `range_start`, `range_end` | Minimum and maximum primary sort key of the input                                      |
| `inputs`                   | JSON: feature versions read by runtime registrations and consolidations                |
| `user`, `host`             | OS user and hostname                                                                   |
| `environment`              | JSON: Python, gamma-lake, polars, deltalake, polars-io-tools and pyarrow versions      |
| `run.ray_job_id`           | Filled in when Ray is initialized and you did not set it                               |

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

`LineageCapture(enabled=False)` stops writing lineage rows and tagging commits. `feature_metadata.write_id` and
`created_at` are still filled in.

______________________________________________________________________

## Querying Lineage

```python
lake.lineage()                                     # every write, oldest first
lake.lineage(features=["close"], start=..., end=...)  # writes of these features overlapping a sort-key range
lake.lineage(written_after=datetime(2024, 6, 1, tzinfo=UTC))

lake.history("close")    # one row per write of "close": version in effect, written_at, sources, ...
lake.upstream("close_z")  # provenance graph: runtime roots, previous versions, snapshots, external sources
lake.commits(write_id)    # every Delta commit (table, version, operation) a write made
```

`history(feature)` includes appends that did not create a new version. They carry the current version forward.

`upstream(feature, version=None, max_depth=None)` returns one row per edge, walked breadth first:

- `feature`: a stored feature that a runtime-computed feature is evaluated from;
- `previous_version`: the prior version of the same feature, whose rows an overlap or consolidation carried forward;
- `snapshot`: an `upstream_snapshots` entry on a write to that version;
- `source`: a `sources` entry on a write to that version. `detail` holds the full `SourceRef` JSON.

`commits(write_id)` reads the Delta commit history of every table in the lake, so it gets slower as the lake grows.
Use it for audits, not in hot paths.

______________________________________________________________________

## Guarantees and Compatibility

- The lineage row is written **last**, after the data, index, `table_metadata` and `feature_metadata` writes all
  succeed, so a failed write leaves no lineage row. If the lineage write itself fails, the data is already visible.
  You can still find it through `feature_metadata.write_id` and the commit tags.
- `restore_to_timestamp` restores the lineage table along with the rest of the lake.
- Lakes created before lineage existed need no migration. Their `feature_metadata` gains the nullable `write_id` and
  `created_at` columns on the next write, and rows written earlier keep nulls. The `lineage` table is created on
  the next write, or by calling `initialize()` again. Until then, `lineage()` returns an empty frame.
- Commit tagging needs a `FrameIO` that forwards `commit_properties` (`PolarsIO` does). Custom backends opt in by
  setting `supports_commit_metadata = True` and implementing `history()`. Other backends are called exactly as before,
  and lineage rows are still written.
