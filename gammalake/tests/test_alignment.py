"""Writes of every signal type keep every table read by position aligned with the index."""

import random

import polars as pl
import pyarrow as pa
import pytest
from ccflow import ArrowSchema
from polars.testing import assert_frame_equal

from gammalake import GammaFeatureLake
from gammalake.native import NativeLake
from gammalake.tests._model import KEYS, Model, frame, keys

FIELDS = {"timestamp": pa.timestamp("us", tz="UTC"), "symbol": pa.string()}
WRITES = {"feature": "add_features", "target": "add_targets", "sparse_feature": "add_sparse_features"}


def write(lake: GammaFeatureLake, signal_type: str, df: pl.DataFrame, overlap_mode: str) -> None:
    if signal_type == "as_of_feature":
        lake.add_as_of_features(df, params={"strategy": "backward"}, overlap_mode=overlap_mode)
    else:
        getattr(lake, WRITES[signal_type])(df, overlap_mode=overlap_mode)


def check(path: str, lake: GammaFeatureLake, model: Model) -> None:
    """Every version of every feature reads aligned, and the latest ones read as the model says."""
    native = NativeLake(path, validate=True)
    metadata = lake.feature_metadata_frame().collect().sort("version")
    for name, version in metadata.select("feature_name", "version").iter_rows():
        native.read_versions({name: version})
    latest = {row["feature_name"]: row for row in metadata.iter_rows(named=True)}
    names = sorted(latest)
    if not names:
        return
    read = native.read_versions({name: latest[name]["version"] for name in names}).sort(KEYS)
    # As-of features carry values forward, which the model does not.
    exact = [name for name in names if latest[name]["signal_type"] != "as_of_feature"]
    assert_frame_equal(read.select(*exact, *KEYS), model.read(exact))


def test_a_sparse_write_of_a_feature_after_the_index_grew_pads_its_table(tmp_path):
    lake = GammaFeatureLake(base_path=str(tmp_path)).initialize()
    lake.add_features(frame(keys([1, 2], "a"), px=1, vol=10))
    lake.add_features(frame(keys([3, 4], "a"), other=1))
    lake.add_sparse_features(frame(keys([5], "a"), px=1))
    read = NativeLake(str(tmp_path), validate=True).read(["px", "vol"]).sort(KEYS)
    assert read["px"].to_list() == [1.0, 2.0, None, None, 5.0]
    assert read["vol"].to_list() == [10.0, 20.0, None, None, None]


def test_lazy_reads_of_features_sharing_a_table_read_each_its_own_way(tmp_path):
    lake = GammaFeatureLake(base_path=str(tmp_path)).initialize()
    lake.add_features(frame(keys([1, 2, 3], "a"), f=1, g=2))
    lake.add_as_of_features(frame(keys([2], "a"), f=10), params={"allow_exact_matches": False}, overlap_mode="merge")
    scan = NativeLake(str(tmp_path), validate=True).scan(["f", "g"])
    assert scan.select("g").collect()["g"].to_list() == [2.0, 4.0, 6.0]
    assert scan.select("f").collect()["f"].to_list() == [None, 1.0, 20.0]
    assert scan.collect().select("f", "g").rows() == [(None, 2.0), (1.0, 4.0), (20.0, 6.0)]


def random_writes(path: str, layout: list[str], seed: int, steps: int) -> None:
    """``steps`` random writes of random signal types, each followed by :func:`check`."""
    rng = random.Random(seed)
    schema = ArrowSchema.make(pa.schema([(key, FIELDS[key]) for key in layout]))
    lake, model = GammaFeatureLake(base_path=path).initialize(schema), Model()
    for _ in range(steps):
        # Writes past the end of the index, as daily appends are, then overlapping ones.
        top = max((d for d, _ in model.index), default=0)
        low = top + 1 if top < 24 and rng.random() < 0.4 else rng.randint(1, min(max(top, 1), 28))
        rows = [(d, s) for d in range(low, min(low + rng.randint(0, 3), 31) + 1) for s in "abc" if rng.random() < 0.6] or [(low, "a")]
        if rng.random() < 0.1:
            lake.add_index_rows(frame(rows))
            model.add(rows)
        elif rng.random() < 0.05:
            latest = lake.feature_metadata_frame().collect().sort("version").unique("feature_name", keep="last")
            dense = latest.filter(pl.col("signal_type").is_in(["feature", "target"]))["feature_name"].to_list()
            if len(dense) > 1:
                lake.consolidate_feature_groups(rng.sample(dense, 2))
        else:
            scales = {name: rng.randint(1, 9) for name in rng.sample("fgh", rng.randint(1, 2))}
            signal_type = rng.choice(["feature", "target", "sparse_feature", "as_of_feature"])
            write(lake, signal_type, frame(rows, **scales), rng.choice(["copy", "merge"]))
            model.add(rows, **scales)
        check(path, lake, model)


@pytest.mark.parametrize("layout", [["timestamp", "symbol"], ["symbol", "timestamp"]])
@pytest.mark.parametrize("seed", range(4))
def test_random_writes_keep_every_table_aligned(tmp_path, layout, seed):
    random_writes(str(tmp_path), layout, seed, steps=20)
