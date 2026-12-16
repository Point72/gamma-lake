"""Read features into a cuDF frame on the GPU.

:func:`read_cudf` returns what :meth:`gammalake.GammaFeatureLake.read` returns, as a ``cudf.DataFrame``. Dense features
(features and targets) are decoded from their Parquet files by cuDF; everything else is read through the native core
and copied to the GPU. It needs the ``gpu`` extra (``cudf-cu12``).
"""

from __future__ import annotations

import datetime as dt
import os
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from typing import TYPE_CHECKING, Any
from urllib.parse import unquote, urlparse

import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq

from gammalake.native import NativeLake, Row, UnsupportedError

if TYPE_CHECKING:
    import cudf

    from gammalake.gamma_feature_lake import GammaFeatureLake

__all__ = ("read_cudf",)

_DENSE = ("feature", "target")
_OPS = {">=": lambda low, high, v: high is None or high >= v, "<=": lambda low, high, v: low is None or low <= v}


def _cudf():
    try:
        import cudf
    except ImportError as error:
        raise ImportError("read_cudf needs cuDF; install gamma-lake[gpu]") from error
    return cudf


def _local(location: str) -> str:
    parsed = urlparse(location)
    if parsed.scheme in ("", "file"):
        return unquote(parsed.path) if parsed.scheme else location
    raise UnsupportedError(f"read_cudf reads local lakes only, not {location!r}")


@lru_cache(maxsize=65536)
def _footer(path: str, size: int) -> tuple[pq.FileMetaData, pa.Schema]:
    """The Parquet footer of ``path`` and its Arrow schema; Delta files never change, so ``size`` only guards the cache."""
    metadata = pq.ParquetFile(path).metadata
    return metadata, metadata.schema.to_arrow_schema()


def _without_zone(arrow_type: pa.DataType) -> pa.DataType:
    return pa.timestamp(arrow_type.unit) if pa.types.is_timestamp(arrow_type) else arrow_type


def _physical(bound: pa.Array, arrow_type: pa.DataType) -> Any:
    """``bound`` as the raw value Parquet statistics of a column of ``arrow_type`` hold, or ``None``."""
    if pa.types.is_string(arrow_type) or pa.types.is_large_string(arrow_type):
        return bound.cast(arrow_type)[0].as_py().encode()
    if pa.types.is_integer(arrow_type) or pa.types.is_temporal(arrow_type):
        value = bound.cast(arrow_type)
        if not pa.types.is_integer(arrow_type):
            value = value.view(pa.int64() if arrow_type.bit_width == 64 else pa.int32())
        return value[0].as_py()
    return None


def _scalar(bound: pa.Array, arrow_type: pa.DataType) -> Any:
    """``bound`` as a scalar to compare with a cuDF column read from a Parquet column of ``arrow_type``."""
    arrow_type = _without_zone(arrow_type)
    value = bound.cast(arrow_type)
    return value[0].as_py() if pa.types.is_string(arrow_type) or pa.types.is_large_string(arrow_type) else value.to_numpy(zero_copy_only=False)[0]


class _Table:
    """A Delta table's latest files that ``bounds`` on ``key`` can select, in key order."""

    def __init__(self, path: str, key: str, bounds: list[tuple[str, pa.Array]]):
        from deltalake import DeltaTable

        self.path, self.key, self.bounds = path, key, bounds
        table = DeltaTable(path)
        self.schema = pa.schema(table.schema().to_arrow())
        actions = pa.table(table.get_add_actions(flatten=True))
        vectors = [name for name in actions.column_names if name.startswith("deletionVector")]
        enabled = "deletionVectors" in (table.protocol().reader_features or [])
        self.deletion_vectors = any(actions[name].null_count < len(actions) for name in vectors) or (enabled and not vectors and len(actions) > 0)
        rows = actions.to_pylist()
        low, high = f"min.{key}", f"max.{key}"
        stat_type = actions.schema.field(low).type if low in actions.column_names else None
        if stat_type is not None and (pa.types.is_integer(stat_type) or pa.types.is_temporal(stat_type)):
            if pa.types.is_timestamp(stat_type):
                # Delta statistics hold timestamps truncated to milliseconds.
                for row in rows:
                    if row[high] is not None:
                        row[high] += dt.timedelta(milliseconds=1)
            values = {op: bound.cast(stat_type)[0].as_py() for op, bound in bounds}
            rows = [row for row in rows if all(_OPS[op](row[low], row[high], v) for op, v in values.items())]
            known = sorted((row for row in rows if row[low] is not None and row[high] is not None), key=lambda row: (row[low], row[high]))
            rows = known + [row for row in rows if row[low] is None or row[high] is None]
        self.files = [(os.path.join(path, unquote(row["path"])), row["size_bytes"]) for row in rows]

    def read(self, columns: list[str], keys: list[str]) -> cudf.DataFrame:
        """The ``keys`` and ``columns`` of the rows within the bounds, sorted by ``keys``."""
        cudf = _cudf()
        wanted = list(dict.fromkeys([*keys, self.key, *columns]))
        groups: list[tuple[pa.Schema, list[str], list[list[int]]]] = []
        for path, size in self.files:
            footer, arrow = _footer(path, size)
            row_groups = self._row_groups(footer, arrow)
            if not row_groups:
                continue
            # cuDF 26.10 can segfault reading files with mismatched schemas (allow_mismatched_pq_schemas), so
            # consecutive files are read together only when their schemas match.
            if groups and groups[-1][0] == arrow:
                groups[-1][1].append(path)
                groups[-1][2].append(row_groups)
            else:
                groups.append((arrow, [path], [row_groups]))
        frames = []
        for arrow, paths, row_groups in groups:
            frame = cudf.read_parquet(paths, columns=[c for c in wanted if c in arrow.names], row_groups=row_groups)
            frames.append(_with_nulls(frame, wanted, self.schema))
        frame = cudf.concat(frames, ignore_index=True) if frames else _with_nulls(cudf.DataFrame(), wanted, self.schema)
        if self.bounds and len(frame):
            column = frame[self.key]
            arrow_type = self.schema.field(self.key).type
            mask = None
            for op, bound in self.bounds:
                value = _scalar(bound, arrow_type)
                term = column >= value if op == ">=" else column <= value
                mask = term if mask is None else mask & term
            frame = frame[mask]
        if not _is_sorted(frame, keys):
            frame = frame.sort_values(keys, na_position="first")
        return frame[list(dict.fromkeys([*keys, *columns]))].reset_index(drop=True)

    def _row_groups(self, footer: pq.FileMetaData, arrow: pa.Schema) -> list[int]:
        groups = list(range(footer.num_row_groups))
        paths = [footer.schema.column(i).path for i in range(footer.num_columns)]
        if not self.bounds or self.key not in paths:
            return groups
        index = paths.index(self.key)
        if footer.schema.column(index).physical_type not in ("INT32", "INT64", "BYTE_ARRAY"):
            return groups
        values = {op: _physical(bound, arrow.field(self.key).type) for op, bound in self.bounds}
        if any(v is None for v in values.values()):
            return groups
        kept = []
        for group in groups:
            stats = footer.row_group(group).column(index).statistics
            if stats is None or not stats.has_min_max or all(_OPS[op](stats.min_raw, stats.max_raw, v) for op, v in values.items()):
                kept.append(group)
        return kept


def _with_nulls(frame: cudf.DataFrame, columns: list[str], schema: pa.Schema) -> cudf.DataFrame:
    """``frame`` with null columns, typed as in ``schema``, for the ``columns`` it lacks."""
    cudf = _cudf()
    missing = [c for c in columns if c not in frame.columns]
    if missing:
        nulls = cudf.DataFrame.from_arrow(pa.table({c: pa.nulls(len(frame), _without_zone(schema.field(c).type)) for c in missing}))
        frame = cudf.concat([frame.reset_index(drop=True), nulls], axis=1) if len(frame.columns) else nulls
    return frame[columns]


def _is_sorted(frame: cudf.DataFrame, keys: list[str]) -> bool:
    """Whether the rows of ``frame`` are in ascending order of ``keys``, nulls first."""
    import pylibcudf as plc

    table = plc.Table([frame[key]._column.plc_column for key in keys])
    return plc.sorting.is_sorted(table, [plc.types.Order.ASCENDING] * len(keys), [plc.types.NullOrder.BEFORE] * len(keys))


def _pad(frame: cudf.DataFrame, rows: int) -> cudf.DataFrame:
    """``frame`` with null rows appended up to ``rows``."""
    if len(frame) >= rows:
        return frame
    cudf = _cudf()
    schema = frame.head(0).to_arrow().schema
    nulls = cudf.DataFrame.from_arrow(pa.table({f.name: pa.nulls(rows - len(frame), f.type) for f in schema}))
    return cudf.concat([frame, nulls], ignore_index=True)


def _cast(column: cudf.Series, dtype: pl.DataType) -> cudf.Series:
    """``column`` as ``dtype``, for the types the Delta backend stores as longs."""
    if isinstance(dtype, pl.Time):
        raise UnsupportedError(f"cuDF has no time type for {column.name!r}", column.name)
    if isinstance(dtype, pl.Datetime):
        target = f"datetime64[{dtype.time_unit}]"
        if getattr(column.dtype, "tz", None) is None and str(column.dtype) != target:
            column = column.astype(target)
        if dtype.time_zone is not None and getattr(column.dtype, "tz", None) is None:
            column = column.dt.tz_localize(dtype.time_zone)
    elif isinstance(dtype, pl.Duration) and str(column.dtype) != f"timedelta64[{dtype.time_unit}]":
        column = column.astype(f"timedelta64[{dtype.time_unit}]")
    return column


def _native(lake: GammaFeatureLake | NativeLake) -> tuple[NativeLake, str]:
    if isinstance(lake, NativeLake):
        return lake, "index"
    return lake._native_lake(), lake.index_path


def read_cudf(
    lake: GammaFeatureLake | NativeLake,
    features: list[str],
    targets: list[str] | None = None,
    start=None,
    end=None,
    *,
    index_path: str | None = None,
) -> cudf.DataFrame:
    """Read the latest versions of ``features`` and ``targets`` aligned to the index, as a ``cudf.DataFrame``.

    The result has the columns and rows of :meth:`NativeLake.read`: the resolved features in request order (and the
    features runtime-computed ones read), then the sort keys. Dense tables are decoded by cuDF: each table's files are
    pruned with the Delta statistics and Parquet row-group statistics of the primary sort key, read in key order, sorted
    on the GPU if their rows are not in key order (as after a merge), and lined up with the index by position. Files
    written before a column was added read that column as nulls, and tables shorter than the index are padded with
    nulls. Columns the Delta backend stores as longs are cast back to their types.

    As-of, sparse and runtime-computed features, tables with deletion vectors, and every read of a lake opened with
    ``validate=True`` are read through the native core and copied to the GPU.

    Known limitations: it reads the latest Delta version of each table, which the native core pins per read, so it
    is not safe while writers overlap the read without the lake-wide lock. Only local lakes are read. ``Time`` columns
    and Delta column mapping are not supported, and ``Date`` columns come back as cuDF datetimes.

    Args:
        lake: The lake to read.
        features: Feature names, as for :meth:`NativeLake.read`.
        targets: Target names.
        start: Inclusive lower bound on the primary sort key.
        end: Inclusive upper bound on the primary sort key.
        index_path: The index table's address, by default that of ``lake``, or ``"index"`` for a ``NativeLake``.

    Returns:
        A ``cudf.DataFrame`` on the current device.

    Raises:
        ImportError: If cuDF is not installed.
        UnsupportedError: If the lake is not local or a column has no cuDF type.
    """
    cudf = _cudf()
    native, default_index = _native(lake)
    if native._validate:
        return cudf.DataFrame.from_arrow(pa.RecordBatchReader.from_stream(native.read_arrow(features, targets, start, end)).read_all())
    rows: list[Row] = [tuple(row) for row in native._lake.resolve(features, targets)]
    keys, key = native.sort_keys, native.primary_sort_key
    location = _local(native.location)
    bounds = [(op, value) for _, op, value in native._window(start, end)[0]]

    by_table: dict[str, list[str]] = {}
    fallback: list[Row] = []
    for row in rows:
        if row[2] in _DENSE:
            by_table.setdefault(row[1], []).append(row[0])
        else:
            fallback.append(row)
    # Planning the read schema in the core and replaying Delta logs release the GIL, so they run concurrently.
    with ThreadPoolExecutor(min(32, len(by_table) + 2)) as pool:
        schema = pool.submit(native.read_schema, features, targets)
        opened = {addr: pool.submit(_Table, os.path.join(location, addr), key, bounds) for addr in by_table}
        index_table = _Table(os.path.join(location, index_path or default_index), key, bounds)
        tables = {addr: table.result() for addr, table in opened.items()}
        schema = schema.result()
    if index_table.deletion_vectors:
        index = cudf.DataFrame.from_arrow(native.index(start, end).sort(keys).to_arrow())
    else:
        index = index_table.read([], keys)

    frames = [index]
    columns: dict[str, int] = dict.fromkeys(keys, 0)
    for addr, names in by_table.items():
        if tables[addr].deletion_vectors:
            fallback.extend(row for row in rows if row[1] == addr and row[2] in _DENSE)
        else:
            columns.update(dict.fromkeys(names, len(frames)))
            frames.append(tables[addr].read(names, keys)[names])
    if fallback:
        read = pa.RecordBatchReader.from_stream(native._read_rows(fallback, start, end)).read_all()
        cpu = cudf.DataFrame.from_arrow(read.select([c for c in read.column_names if c not in columns]))
        columns.update(dict.fromkeys(cpu.columns, len(frames)))
        frames.append(cpu)
    length = max(len(frame) for frame in frames)
    frames = [_pad(frame, length) for frame in frames]
    return cudf.DataFrame({name: _cast(frames[columns[name]][name], dtype) for name, dtype in schema.items()})
