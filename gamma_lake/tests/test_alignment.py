"""Writes of every signal type keep every table read by position aligned with the index."""

import random

import polars as pl
import pyarrow as pa
import pytest
from ccflow import ArrowSchema
from polars.testing import assert_frame_equal

from gamma_lake import GammaFeatureLake
from gamma_lake.native import NativeLake
from gamma_lake.tests._model import KEYS, Model, frame, keys

FIELDS = {"timestamp": pa.timestamp("us", tz="UTC"), "symbol": pa.string()}
WRITES = {"feature": "add_features", "target": "add_targets", "sparse_feature": "add_sparse_features"}
# The features of each kind of signal type; a feature keeps its kind.
NAMES = {"dense": "fgh", "sparse_feature": "st", "as_of_feature": "ab"}
KIND = {name: group for group, names in NAMES.items() for name in names}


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


def kind(signal_type: str) -> str:
    return "dense" if signal_type in ("feature", "target") else signal_type


@pytest.mark.parametrize(
    ("stored", "written"),
    [(s, w) for s in ("feature", "sparse_feature", "as_of_feature") for w in ("feature", "sparse_feature", "as_of_feature") if s != w],
)
def test_writes_that_change_the_kind_of_a_feature_raise_and_write_nothing(tmp_path, stored, written):
    lake = GammaFeatureLake(base_path=str(tmp_path)).initialize()
    write(lake, stored, frame(keys([1, 2], "a"), px=1, vol=10), "copy")
    lake.add_features(frame(keys([3, 4], "a"), other=1))
    metadata, index = lake.feature_metadata_frame().collect(), lake.index_frame().collect()
    for rows, overlap_mode in ((keys([5], "a"), "copy"), (keys([2], "a"), "copy"), (keys([2], "a"), "merge")):
        with pytest.raises(ValueError, match="only features and targets can be written as each other"):
            write(lake, written, frame(rows, px=1), overlap_mode)
    assert_frame_equal(lake.feature_metadata_frame().collect(), metadata)
    assert_frame_equal(lake.index_frame().collect(), index)


def random_writes(path: str, layout: list[str], seed: int, steps: int) -> None:
    """``steps`` random writes of random signal types, each followed by :func:`check`.

    A write of a feature as another kind of signal type raises and leaves the lake as it was,
    which the next check confirms.
    """
    rng = random.Random(seed)
    schema = ArrowSchema.make(pa.schema([(key, FIELDS[key]) for key in layout]))
    lake, model = GammaFeatureLake(base_path=path).initialize(schema), Model()
    for _ in range(steps):
        # Writes past the end of the index, as daily appends are, then overlapping ones.
        top = max((d for d, _ in model.index), default=0)
        low = top + 1 if top < 24 and rng.random() < 0.4 else rng.randint(1, min(max(top, 1), 28))
        rows = [(d, s) for d in range(low, min(low + rng.randint(0, 3), 31) + 1) for s in "abc" if rng.random() < 0.6] or [(low, "a")]
        overlap_mode = rng.choice(["copy", "merge"])
        stored = sorted(lake.feature_metadata_frame().collect()["feature_name"].unique())
        if rng.random() < 0.1:
            lake.add_index_rows(frame(rows))
            model.add(rows)
        elif rng.random() < 0.05:
            latest = lake.feature_metadata_frame().collect().sort("version").unique("feature_name", keep="last")
            dense = latest.filter(pl.col("signal_type").is_in(["feature", "target"]))["feature_name"].to_list()
            if len(dense) > 1:
                lake.consolidate_feature_groups(rng.sample(dense, 2))
        elif rng.random() < 0.1 and stored:
            name = rng.choice(stored)
            signal_type = rng.choice([t for t in ("feature", "target", "sparse_feature", "as_of_feature") if kind(t) != KIND[name]])
            with pytest.raises(ValueError, match="only features and targets can be written as each other"):
                write(lake, signal_type, frame(rows, **{name: 1}), overlap_mode)
        else:
            group = rng.choice(list(NAMES))
            signal_type = rng.choice(["feature", "target"]) if group == "dense" else group
            scales = {name: rng.randint(1, 9) for name in rng.sample(NAMES[group], rng.randint(1, 2))}
            write(lake, signal_type, frame(rows, **scales), overlap_mode)
            model.add(rows, **scales)
        check(path, lake, model)


@pytest.mark.parametrize("layout", [["timestamp", "symbol"], ["symbol", "timestamp"]])
@pytest.mark.parametrize("seed", range(4))
def test_random_writes_keep_every_table_aligned(tmp_path, layout, seed):
    random_writes(str(tmp_path), layout, seed, steps=20)
