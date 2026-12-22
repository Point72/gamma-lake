"""Reads of lakes whose Delta files were rearranged outside gamma-lake.

Reads of the index and dense tables scan files in the order of their key statistics and sort
only when the rows come out of order. Each layout here breaks one assumption of that fast path,
and every read must still match a sorted reference.
"""

import datetime as dt
import functools
import json
import os
import threading
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from deltalake import DeltaTable, write_deltalake
from polars.testing import assert_frame_equal

from gamma_lake import GammaFeatureLake, gamma_lake as native
from gamma_lake.tests._model import KEYS

DAYS, SYMBOLS, APPENDS = 40, [f"S{i:02d}" for i in range(30)], 4
T0 = dt.datetime(2024, 1, 1, tzinfo=dt.UTC)


def chunk(days, rng) -> pl.DataFrame:
    n = len(days) * len(SYMBOLS)
    return pl.DataFrame(
        {
            "timestamp": [T0 + dt.timedelta(days=int(d)) for d in days for _ in SYMBOLS],
            "symbol": SYMBOLS * len(days),
            "f1": rng.standard_normal(n),
            "f2": rng.standard_normal(n),
        },
        schema_overrides={"timestamp": pl.Datetime("us", "UTC")},
    )


@pytest.fixture
def appended(tmp_path) -> tuple[GammaFeatureLake, pl.DataFrame]:
    """A lake appended in key order, and its rows sorted by the keys."""
    rng = np.random.default_rng(0)
    fs = GammaFeatureLake(base_path=str(tmp_path)).initialize()
    frames = [chunk(days, rng) for days in np.array_split(np.arange(DAYS), APPENDS)]
    for frame in frames:
        fs.add_features(frame)
    return fs, pl.concat(frames).sort(KEYS)


def tables(fs: GammaFeatureLake) -> list[str]:
    """The index and the feature tables, the tables read in key order."""
    addrs = fs.feature_metadata_frame().collect()["table_addr"].unique().to_list()
    return [fs.index, *map(fs.get_path, addrs)]


def stored(path: str) -> pl.DataFrame:
    """The rows of a table as stored, sorted by the keys."""
    return pl.from_arrow(DeltaTable(path).to_pyarrow_table()).sort(KEYS)


def rewrite(path: str, pieces: list[pl.DataFrame]) -> None:
    """Replaces a table's files with one file per piece, committed in the order given.

    The pieces are written in one chunk each: delta-rs writes the batches of a table of
    several chunks in any order.
    """
    for i, piece in enumerate(pieces):
        write_deltalake(path, piece.rechunk().to_arrow(), mode="append" if i else "overwrite")


def split(data: pl.DataFrame, parts: int) -> list[pl.DataFrame]:
    size = -(-data.height // parts)
    return [data.slice(i, size) for i in range(0, data.height, size)]


def z_order(path: str) -> None:
    DeltaTable(path).optimize.z_order(["symbol", "timestamp"])


def by_secondary_key(path: str) -> None:
    """Every file spans every timestamp."""
    rewrite(path, split(stored(path).sort(["symbol", "timestamp"]), 5))


def equal_primary_ranges(path: str) -> None:
    """Files with the same timestamp range, the later symbols committed first."""
    data = stored(path)
    later = pl.col("symbol") >= SYMBOLS[len(SYMBOLS) // 2]
    rewrite(path, [data.filter(later), data.filter(~later)])


def shuffled(path: str) -> None:
    rewrite(path, [stored(path).sample(fraction=1.0, shuffle=True, seed=1)])


def reversed_commits(path: str) -> None:
    """Sorted files with disjoint ranges, committed last first."""
    rewrite(path, split(stored(path), 4)[::-1])


def split_mid_day(path: str) -> None:
    """Two files sharing a timestamp, the later one committed first."""
    data = stored(path)
    mid = data.height // 2 + len(SYMBOLS) // 3
    rewrite(path, [data.slice(mid), data.slice(0, mid)])


def shuffled_within_files(path: str) -> None:
    """Disjoint key ranges and clean statistics, but rows out of order inside each file."""
    rewrite(path, [piece.sample(fraction=1.0, shuffle=True, seed=i) for i, piece in enumerate(split(stored(path), 4))])


def interleaved(path: str) -> None:
    """Files whose timestamp ranges overlap: even days in one, odd days in the other."""
    data = stored(path)
    even = pl.col("timestamp").dt.ordinal_day() % 2 == 0
    rewrite(path, [data.filter(even), data.filter(~even)])


LAYOUTS = [
    None,
    z_order,
    by_secondary_key,
    equal_primary_ranges,
    shuffled,
    reversed_commits,
    split_mid_day,
    shuffled_within_files,
    interleaved,
]
READS = [
    pytest.param(["f1", "f2"], None, None, id="all"),
    pytest.param(["f2"], T0 + dt.timedelta(days=9), T0 + dt.timedelta(days=30), id="window"),
]


def assert_reads_match(fs: GammaFeatureLake, ref: pl.DataFrame, features: list[str], start=None, end=None, sorted_=None, fell_back=False) -> None:
    """The read matches ``ref``, scanning tables in the order of their files' statistics unless ``fell_back``.

    With ``sorted_``, the read sorted some tables when true and none when false.
    """
    expected = ref.filter(pl.col("timestamp").is_between(start or T0, end or ref["timestamp"].max())).select(KEYS + features)
    before = native._sorted_scans(), native._ordered_scan_fallbacks()
    assert_frame_equal(fs.read(features, start=start, end=end).select(expected.columns), expected)
    assert (native._ordered_scan_fallbacks() > before[1]) == fell_back
    if sorted_ is not None:
        assert (native._sorted_scans() > before[0]) == sorted_


# Layouts whose files each hold their rows in key order, ranked by their statistics into key order.
IN_ORDER = {None, reversed_commits, split_mid_day}


@pytest.mark.parametrize("features, start, end", READS)
@pytest.mark.parametrize("layout", LAYOUTS, ids=lambda layout: layout.__name__ if layout else "appended")
def test_rearranged_tables_read_the_same(appended, layout, features, start, end):
    fs, ref = appended
    for path in tables(fs) if layout else []:
        layout(path)
    assert_reads_match(fs, ref, features, start, end, sorted_=layout not in IN_ORDER)


def assert_files_in_key_order(path: str) -> None:
    """The table's files, read in the order of their key bounds, hold their rows in key order."""
    files = [pl.read_parquet(uri, columns=KEYS) for uri in DeltaTable(path).file_uris()]
    files.sort(key=lambda f: (f["timestamp"].min(), f["timestamp"].max(), f["symbol"].min(), f["symbol"].max()))
    rows = pl.concat(files)
    assert rows.equals(rows.sort(KEYS)), path


def test_merges_write_their_files_in_key_order(appended):
    """A merge over part of the range and past its end leaves files that read in key order by their statistics."""
    fs, ref = appended
    merged = chunk(np.arange(10, DAYS + 10), np.random.default_rng(1))
    fs.add_features(merged, overlap_mode="merge")
    ref = pl.concat([ref.filter(pl.col("timestamp") < merged["timestamp"].min()), merged]).sort(KEYS)
    for path in tables(fs):
        assert_files_in_key_order(path)
    assert_reads_match(fs, ref, ["f1", "f2"], sorted_=False)


def test_sort_tables_sorts_within_the_memory_limit(appended):
    fs, ref = appended
    fs = fs.model_copy(update={"memory_limit": 1 << 20})
    for path in tables(fs):
        shuffled(path)
    assert len(fs.sort_tables()) == len(tables(fs))
    for path in tables(fs):
        assert_files_in_key_order(path)
    assert_reads_match(fs, ref, ["f1", "f2"], sorted_=False)


def test_sort_tables_leaves_tables_in_key_order_alone(appended):
    fs, _ = appended
    assert fs.sort_tables() == []


@pytest.mark.parametrize("locked", [False, True], ids=["unlocked", "locked"])
@pytest.mark.parametrize("layout", [shuffled, z_order, interleaved, equal_primary_ranges], ids=lambda layout: layout.__name__)
def test_sort_tables_rewrites_tables_out_of_order(appended, layout, locked):
    fs, ref = appended
    if locked:
        fs = fs.model_copy(update={"lock": functools.partial(lambda guard, path: guard, threading.Lock())})
    metadata = fs.feature_metadata_frame().collect().sort("feature_name")
    fs.annotate(metadata.with_columns(comment=pl.Series(["one", "two"]), tags=pl.Series([["a"], ["b"]])))
    described = fs.describe(fs.feature_metadata_frame())
    for path in tables(fs):
        layout(path)
    assert sorted(fs.sort_tables()) == sorted(os.path.relpath(path, fs.base_path) for path in tables(fs))
    for path in tables(fs):
        assert_files_in_key_order(path)
    assert fs.sort_tables() == []
    assert_reads_match(fs, ref, ["f1", "f2"], sorted_=False)
    assert_frame_equal(fs.describe(fs.feature_metadata_frame()), described)


@pytest.mark.parametrize("features, start, end", READS)
def test_files_without_key_statistics_read_the_same(appended, features, start, end):
    """Files committed out of key order, some without statistics on the keys to rank them by."""
    fs, ref = appended
    for path in tables(fs):
        first, *rest = split(stored(path), 4)[::-1]
        rewrite(path, [first])
        DeltaTable(path).alter.set_table_properties({"delta.dataSkippingStatsColumns": "symbol"})
        for piece in rest:
            write_deltalake(path, piece.rechunk().to_arrow(), mode="append")
        live = set(pl.DataFrame(DeltaTable(path).get_add_actions())["path"])
        logged = [json.loads(line) for log in Path(path, "_delta_log").glob("*.json") for line in log.read_text().splitlines()]
        stats = [json.loads(a["add"]["stats"])["minValues"] for a in logged if "add" in a and a["add"]["path"] in live]
        assert sorted("timestamp" in s for s in stats) == [False] * len(rest) + [True]
    assert_reads_match(fs, ref, features, start, end, fell_back=True)
