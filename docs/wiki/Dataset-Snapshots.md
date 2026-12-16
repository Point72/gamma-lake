# Dataset Snapshots

A model is only reproducible if you can read back exactly the data it was trained on. `read()` always scans the
**latest** Delta version of every table, and pinning a feature `version` in a filtered `feature_metadata` frame pins the
feature's metadata, not its data:

- `overlap_mode="merge"` keeps the same `table_addr` for the new version and rewrites rows in place.
- Copy-mode writes, alignment padding and `add_index_rows()` append rows to existing feature tables and to the index.
- `consolidate_feature_groups()` publishes new versions that point at a new table.

So a read of "version 0" can return different rows next week. A `DatasetSnapshot` records the Delta version of the
index, the metadata tables and every data table a read used, so the read can be reproduced bit-for-bit later.

______________________________________________________________________

## Freezing a training set

```python
df, snapshot = lake.read(["feature_0", "feature_1"], targets=["fwd_return"], start=start, end=end, return_snapshot=True)
model.fit(df)

# Save it next to the model (or log it to your experiment tracker)
Path("model/dataset_snapshot.json").write_text(snapshot.to_json(indent=2))
```

Later, possibly after many merges, appends and index writes:

```python
from gammalake import DatasetSnapshot

snapshot = DatasetSnapshot.from_json(Path("model/dataset_snapshot.json").read_text())
assert lake.read(snapshot).equals(df)
```

`read(snapshot)` reads every table at its pinned version, on both the local and the Ray path, for every signal type
(features, targets, as-of, sparse and runtime-computed features, which are pinned together with their root features).
Snapshot reads are read-only and refuse to scan any table the snapshot did not pin.

`lake.snapshot(features, targets=None, start=None, end=None, as_of=None)` builds the same object without reading
feature data. It accepts a list of names or a filtered `feature_metadata` frame, exactly like `read()`.

### What a snapshot contains

| Field                                                                 | Meaning                                                                                                                                   |
| --------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------- |
| `snapshot_id`                                                         | Stable UUID; use it to reference the dataset from lineage records or experiment tags                                                      |
| `created_at`, `as_of`                                                 | When the snapshot was taken, and the time-travel cutoff (if any)                                                                          |
| `base_path`, `sort_keys`, `primary_sort_key`, `start`, `end`          | Which lake and which slice was read                                                                                                       |
| `index_version`, `feature_metadata_version`, `table_metadata_version` | Delta versions of the system tables                                                                                                       |
| `features[]`                                                          | `feature_name`, `version`, `table_addr`, `owner`, `signal_type`, `feature_params`, plus the pinned `table_version` and the column `dtype` |
| `fingerprint`                                                         | Optional row count, columns and hash of the result (see below)                                                                            |
| `gammalake_version`, `polars_version`                                 | Library versions at snapshot time                                                                                                         |

Use `snapshot.to_dict()` for a JSON-compatible dict. For experiment trackers with short tag limits, tag the run with
`snapshot.snapshot_id` and log the full JSON as an artifact.

### Fingerprints

`snapshot.with_fingerprint(df)` attaches the row count, column order and a SHA-256 of Polars row hashes of `df`. It is
opt-in because it hashes the full frame. The hash is only compared when the Polars version matches the one that
produced it, because Polars does not guarantee stable row hashes across versions.

______________________________________________________________________

## Non-destructive time travel

```python
from datetime import UTC, datetime

cutoff = datetime(2026, 3, 1, tzinfo=UTC)
df = lake.read(["feature_0"], as_of=cutoff)
df, snapshot = lake.read(["feature_0"], as_of=cutoff, return_snapshot=True)
```

`as_of` resolves every system and data table to its last commit at or before the cutoff and reads at those versions.
It returns what `restore_to_timestamp(cutoff)` would leave behind, without modifying the lake. The cutoff must be
timezone-aware. A cutoff before the lake (or the earliest retained commit) raises `ValueError`.

______________________________________________________________________

## Named snapshots

```python
lake.freeze("churn-model-v3", snapshot)
snapshot = lake.get_snapshot("churn-model-v3")  # or lake.get_snapshot(snapshot.snapshot_id)
lake.snapshots_frame().collect()  # name, snapshot_id, frozen_at, snapshot (JSON)
```

Named snapshots live in a `snapshots` Delta table under the lake's base path. It is created on the first `freeze()`,
so existing lakes need no migration. Names are unique. `restore_to_timestamp()` does not touch this table.

______________________________________________________________________

## Retention: keep snapshots readable

A snapshot only records versions; the data stays in the Delta tables. Two Delta settings decide how long a version stays
readable:

- `delta.logRetentionDuration` (default 30 days): how long commit history is kept. Older versions can no longer be
  loaded once their log entries are cleaned up at checkpoint time.
- `delta.deletedFileRetentionDuration` (default 7 days): the minimum age at which `VACUUM` may delete data files that
  newer versions no longer reference. Merge-mode writes and restores make old files unreferenced, so `VACUUM` can break
  snapshots of merged tables.

If models must stay reproducible for longer, raise both settings on the lake's tables, avoid `VACUUM`, or keep a copy of
the training frame. Check a snapshot before relying on it:

```python
report = lake.verify(snapshot)  # replays every pinned version from the Delta log and checks dtypes
report = lake.verify(snapshot, deep=True)  # also re-reads the data and compares the fingerprint
if not report:
    print(report.errors)
```

______________________________________________________________________

## Caveats

- A snapshot is consistent when no writer is committing to the lake while it is taken, the same assumption plain
  `read()` makes.
- `read(snapshot)` checks that the lake's sort keys match, but not that `base_path` matches. Copies of a lake keep their
  Delta versions, so a snapshot can be read from a copy.
- Custom `FrameIO` backends need `table_version()` and must accept an integer `version=` in `scan_delta()` to use
  snapshots. Plain reads are unaffected.
