"""Reads with the cuDF engine match reads through the native core."""

import os

import deltalake
import numpy as np
import polars as pl
import pyarrow as pa
import pytest
from polars.testing import assert_frame_equal

from gammalake import GammaFeatureLake
from gammalake.native import NativeLake
from gammalake.tests._model import frame, keys, ts

cudf = pytest.importorskip("cudf")

from gammalake import gpu
from gammalake.gpu import read_cudf

SYMBOLS = "abc"
DENSE = ["f1", "f2", "g1", "m", "e1", "e2"]
ALL = [*DENSE, "a", "s", "r"]


def metadata_row(path: str, name: str, like: str) -> None:
    """Registers ``name`` at the table and version of ``like``, as a lake whose table gained a column has it."""
    table = deltalake.DeltaTable(os.path.join(path, "feature_metadata")).to_pyarrow_table()
    row = table.filter(pa.compute.equal(table["feature_name"], like))
    row = row.set_column(row.schema.get_field_index("feature_name"), "feature_name", pa.array([name], row.schema.field("feature_name").type))
    deltalake.write_deltalake(os.path.join(path, "feature_metadata"), row, mode="append")


@pytest.fixture(scope="module")
def lake(tmp_path_factory) -> GammaFeatureLake:
    path = str(tmp_path_factory.mktemp("lake"))
    lake = GammaFeatureLake(base_path=path, enable_runtime_computed_features=True).initialize()
    lake.add_features(frame(keys(range(1, 11), SYMBOLS), f1=1, f2=2, e1=4))
    lake.add_features(frame(keys(range(11, 21), SYMBOLS), f1=1, f2=2, e1=4))
    lake.add_features(frame(keys(range(1, 16), SYMBOLS), g1=5))
    lake.add_features(frame(keys(range(1, 21), SYMBOLS), m=3))
    lake.add_features(frame(keys(range(5, 9), "ab"), m=7), overlap_mode="merge")
    # Merges keep rows in key order; tables merged by gamma-lake 0.2 or rewritten outside the lake may not.
    addr = lake.feature_metadata_frame().filter(pl.col("feature_name") == "m").collect()["table_addr"][0]
    stored = deltalake.DeltaTable(os.path.join(path, addr)).to_pyarrow_table()
    shuffled = stored.take(pa.array(np.random.default_rng(0).permutation(stored.num_rows)))
    deltalake.write_deltalake(os.path.join(path, addr), shuffled, mode="overwrite")
    lake.add_targets(frame(keys(range(1, 21), SYMBOLS), t=6))
    lake.add_as_of_features(frame(keys(range(1, 21, 3), SYMBOLS), a=8), params={"strategy": "backward"})
    lake.add_sparse_features(frame(keys(range(2, 21, 5), "b"), s=9))
    lake.add_runtime_computed_features([(pl.col("f1") * 2 + pl.col("g1")).alias("r")])
    # e1's table gains a column e2 in files written after the existing ones, as tables written by gamma-lake 0.2 can.
    lake.add_index_rows(frame(keys(range(21, 26), SYMBOLS)))
    addr = lake.feature_metadata_frame().filter(pl.col("feature_name") == "e1").collect()["table_addr"][0]
    deltalake.write_deltalake(
        os.path.join(path, addr), frame(keys(range(21, 26), SYMBOLS), e1=4, e2=10).to_arrow(), mode="append", schema_mode="merge"
    )
    metadata_row(path, "e2", "e1")
    return lake


def check(lake, features, targets=None, start=None, end=None) -> None:
    expected = lake.read(features, targets, start=start, end=end)
    read = read_cudf(lake, features, targets, start, end)
    assert isinstance(read, cudf.DataFrame)
    assert_frame_equal(pl.from_arrow(read.to_arrow()), expected)


WINDOWS = [(None, None), (ts(4), None), (None, ts(17)), (ts(6), ts(8)), (ts(14), ts(23)), (ts(9), ts(3))]


@pytest.mark.parametrize(("start", "end"), WINDOWS)
@pytest.mark.parametrize(
    "features",
    [["f1"], ["f2", "f1"], DENSE, ["g1"], ["m"], ["e2", "e1"], ["a"], ["s"], ["r"], ALL],
    ids=["one", "two", "dense", "short", "merged", "added-column", "as-of", "sparse", "runtime", "all"],
)
def test_reads_match_the_core(lake, features, start, end):
    check(lake, features, start=start, end=end)


def test_targets_and_a_native_lake(lake):
    check(lake, ["f1", "g1"], ["t"], ts(2), ts(12))
    native = NativeLake(lake.base_path, runtime_computed_features=True)
    assert_frame_equal(pl.from_arrow(read_cudf(native, ALL, ["t"]).to_arrow()), native.read(ALL, ["t"]))


def test_the_merged_table_is_stored_out_of_key_order(lake):
    addr = lake.feature_metadata_frame().filter(pl.col("feature_name") == "m").collect()["table_addr"][0]
    table = gpu._Table(os.path.join(lake.base_path, addr), "timestamp", [])
    stored = cudf.concat([cudf.read_parquet(path, columns=["timestamp", "symbol"]) for path, _ in table.files], ignore_index=True)
    assert not gpu._is_sorted(stored, ["timestamp", "symbol"])


def test_validating_lakes_and_tables_with_deletion_vectors_read_through_the_core(lake, monkeypatch):
    native = NativeLake(lake.base_path, validate=True)
    assert_frame_equal(pl.from_arrow(read_cudf(native, DENSE).to_arrow()), native.read(DENSE))

    class WithDeletionVectors(gpu._Table):
        def __init__(self, *args):
            super().__init__(*args)
            self.deletion_vectors = True

    monkeypatch.setattr(gpu, "_Table", WithDeletionVectors)
    check(lake, ALL, start=ts(3), end=ts(22))
