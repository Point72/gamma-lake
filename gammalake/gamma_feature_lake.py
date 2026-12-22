"""Polars-facing Gamma Lake API."""

from __future__ import annotations

import copy
import json
import os
import sys
import uuid
import warnings
from collections.abc import Callable, Iterable, Mapping, Sequence
from contextlib import AbstractContextManager, suppress
from datetime import datetime
from functools import singledispatchmethod, wraps
from typing import Any, Literal

import ccflow
import polars as pl
import pyarrow as pa
import pydantic
from ccflow import ArrowSchema, BaseModel
from ccflow.exttypes.polars import PolarsExpression
from packaging import version
from pydantic import ConfigDict, Field, PrivateAttr, model_validator, validate_call

from gammalake.abstract import BaseFeatureLake, Comparable, MissingFeaturesException, UninitializedDeltaLakeException
from gammalake.lineage import Lineage, LineageCapture
from gammalake.native import ConflictError, DeltaOptions, NativeLake, PartialWriteError, UnsupportedError

__all__ = ("ConflictError", "DeltaOptions", "GammaFeatureLake", "PartialWriteError", "UnsupportedError")

_MOVED_DELTA_OPTIONS = ("compression", "target_file_size")
# The files that validate GammaFeatureLake's fields, whose frames a deprecation warning skips to point at the caller.
_VALIDATION_FILES = (__file__, *(os.path.join(os.path.dirname(module.__file__), "") for module in (ccflow, pydantic)))


def _warn_moved(moved: Iterable[str]) -> None:
    """Warn that the ``moved`` options belong in ``delta_options``, at the first frame outside ``_VALIDATION_FILES``.

    ``warnings.warn(skip_file_prefixes=...)`` does this from Python 3.12.
    """
    frame, stacklevel = sys._getframe(1), 2
    while frame.f_back is not None and frame.f_code.co_filename.startswith(_VALIDATION_FILES):
        frame, stacklevel = frame.f_back, stacklevel + 1
    warnings.warn(f"{sorted(moved)} moved to delta_options", DeprecationWarning, stacklevel=stacklevel)


class GammaFeatureLake(BaseFeatureLake, BaseModel):
    """
    A feature store implementation based on Delta Lake, which focuses on supporting a sortable index on a polars frame and efficient appends/reads.

    Reads and writes go through the native core (:class:`gammalake.native.NativeLake`). Overlapping uploads either write
    the overlapping features to a new table (``overlap_mode="copy"``) or merge them into the existing one (``"merge"``).
    """

    base_path: str = Field(
        description="A local directory or a file://, s3://, az://, abfss:// or gs:// URL, identifying the root directory for storing the "
        "DeltaTables associated with this class."
    )
    feature_metadata_path: str = Field("feature_metadata", description="The name of the DeltaTable holding feature metadata.")
    table_metadata_path: str = Field("table_metadata", description="The name of the DeltaTable holding table metadata.")
    transaction_log_path: str = Field(
        "transaction_log", description="The name of the DeltaTable holding the transaction log, which tracks the status of every write."
    )
    index_path: str = Field("index", description="The name of the DeltaTable holding the global index.")
    lineage_path: str = Field(
        "lineage", description="The name of the DeltaTable holding one lineage row per write; created by the first write when missing."
    )
    lineage_capture: LineageCapture = Field(
        default_factory=LineageCapture, description="Which facts about the machine performing a write (user, host, environment) are recorded."
    )
    table_name_prefix: str = Field(
        "",
        description="Optional prefix prepended to the address of every data table this lake creates. "
        "Useful for integration tests to ensure each test's data tables are isolated and can be cleaned up by prefix.",
    )
    primary_sort_key: str = Field("timestamp", description="The name of the primary key in the index used for comparisons when inserting features.")
    delta_options: DeltaOptions = Field(default_factory=DeltaOptions, description="Configuration for the default Delta storage backend.")
    memory_limit: int | None = Field(
        None,
        description="Bytes a read may hold while sorting the tables it reads; beyond it the sorts spill to the system temporary "
        "directory. None sorts in memory. As-of and sparse tables are read into memory outside the limit, as is a whole lazy "
        "read filtered by a predicate with a literal per row, such as a Series. The frame read() returns is held in memory either way.",
    )
    enable_runtime_computed_features: bool = Field(
        False,
        description="Enables runtime-computed features. Their Polars expressions can run code when read, so anyone who can write "
        "the feature metadata can run code in every process that enables this.",
    )
    lock: Callable[[str], AbstractContextManager] | None = Field(
        None,
        repr=False,
        exclude=True,
        description="Called with the absolute path or URL of each table a write commits to; the context manager it returns is held "
        "around that commit. Writers in several processes on an object store without atomic commits need one. Reads take no lock. "
        "It is not a lake-wide lock: writes are assumed not to overlap writes from other processes, and reads not to overlap "
        "writes, unless the caller holds one around each call; see 'Concurrent writers' in the README.",
    )
    _native: NativeLake | None = PrivateAttr(default=None)

    model_config = ConfigDict(arbitrary_types_allowed=True, hide_input_in_errors=True)

    @model_validator(mode="before")
    @classmethod
    def move_delta_options(cls, values):
        """Accept 0.2's ``compression`` and ``target_file_size`` fields, now in ``delta_options``."""
        if not isinstance(values, dict) or not values.keys() & _MOVED_DELTA_OPTIONS:
            return values
        moved = {k: values[k] for k in _MOVED_DELTA_OPTIONS if k in values}
        delta = values.get("delta_options") or {}
        if isinstance(delta, DeltaOptions):
            delta = delta.model_dump(exclude_unset=True)
        if clash := sorted(moved.keys() & delta.keys()):
            raise ValueError(f"{clash} set both directly and in delta_options; set them in delta_options only")
        _warn_moved(moved)
        return {**{k: v for k, v in values.items() if k not in moved}, "delta_options": {**delta, **moved}}

    @model_validator(mode="after")
    def check(self) -> GammaFeatureLake:
        """Open the lake if it is initialized, which checks that ``primary_sort_key`` is an index column."""
        with suppress(UninitializedDeltaLakeException):
            self._native_lake()
        return self

    def ensure_deltalake_is_initialized(func):
        """A decorator that delegates to an overridable method, and verifies that the proper initialization steps took place"""

        @wraps(func)
        def wrapper(self, *args, **kwargs):
            try:
                self._native_lake()
            except UninitializedDeltaLakeException:
                raise UninitializedDeltaLakeException("Please call '.initialize(...)' on your feature store before using this method!") from None
            return func(self, *args, **kwargs)

        return wrapper

    @property
    def sort_keys(self) -> list[str] | None:
        """The index table's column names, or ``None`` if the lake is not initialized."""
        try:
            return self._native_lake().sort_keys
        except UninitializedDeltaLakeException:
            return None

    @property
    def index(self) -> str:
        """Convenience method to find the correct path for this feature store's index table."""
        return os.path.join(self.base_path, self.index_path)

    @property
    def feature_metadata(self) -> str:
        """Convenience method to find the correct path for this feature store's feature metadata table"""
        return os.path.join(self.base_path, self.feature_metadata_path)

    @property
    def table_metadata(self) -> str:
        """Convenience method to find the correct path for this feature store's table metadata table"""
        return os.path.join(self.base_path, self.table_metadata_path)

    @property
    def transaction_log(self) -> str:
        """Convenience method to find the correct path for this feature store's transaction log table"""
        return os.path.join(self.base_path, self.transaction_log_path)

    @property
    def lineage_table(self) -> str:
        """Convenience method to find the correct path for this feature store's lineage table"""
        return os.path.join(self.base_path, self.lineage_path)

    @property
    def compression(self) -> str:
        """Deprecated: ``delta_options.compression``."""
        _warn_moved(["compression"])
        return self.delta_options.compression

    @property
    def target_file_size(self) -> int | None:
        """Deprecated: ``delta_options.target_file_size``."""
        _warn_moved(["target_file_size"])
        return self.delta_options.target_file_size

    def _apply_filters_to_lazy_frame(self, df: pl.LazyFrame, start: Comparable | None = None, end: Comparable | None = None) -> pl.LazyFrame:
        """Apply optional filters to a lazyframe, and return it"""
        if start is not None:
            df = df.filter(pl.col(self.primary_sort_key) >= start)
        if end is not None:
            df = df.filter(pl.col(self.primary_sort_key) <= end)
        return df

    @ensure_deltalake_is_initialized
    def table_metadata_frame(self, start: Comparable | None = None, end: Comparable | None = None) -> pl.LazyFrame:
        """This feature store's table metadata table."""
        return self._apply_filters_to_lazy_frame(self._native_lake().scan_table_metadata(), start, end)

    @ensure_deltalake_is_initialized
    def transaction_log_frame(self) -> pl.LazyFrame:
        """This feature store's transaction log. A transaction's current status is its row with the latest ``updated_at``."""
        return self._native_lake().scan_transaction_log()

    @ensure_deltalake_is_initialized
    def lineage_frame(self) -> pl.LazyFrame:
        """This feature store's lineage table: one row per write. Empty for lakes created before it existed, until their next write."""
        return self._native_lake().scan_lineage()

    @ensure_deltalake_is_initialized
    def lineage(
        self,
        features: list[str] | None = None,
        start: Comparable | None = None,
        end: Comparable | None = None,
        written_after: datetime | None = None,
        written_before: datetime | None = None,
    ) -> pl.DataFrame:
        """Return lineage rows for writes, oldest first.

        ``write_id`` is also the ``transaction_id`` of the write in the transaction log and marks
        every Delta commit the write made (``gammaLakeTag`` in the commit's ``commitInfo``). Nested
        columns (``sources``, ``inputs``, ``code``, ``run``, ``parameters``, ``tags``,
        ``environment``) are JSON strings; decode them with ``pl.col(...).str.json_decode()``.

        Args:
            features: Only writes that wrote at least one of these features.
            start: Only writes whose primary-sort-key range ends at or after ``start``.
            end: Only writes whose primary-sort-key range starts at or before ``end``.
            written_after: Only writes made at or after this time.
            written_before: Only writes made at or before this time.

        """
        lf = self.lineage_frame()
        if features is not None:
            lf = lf.filter(pl.col("feature_names").list.eval(pl.element().is_in(features)).list.any())
        if start is not None:
            lf = lf.filter(pl.col("range_end").is_null() | (pl.col("range_end") >= start))
        if end is not None:
            lf = lf.filter(pl.col("range_start").is_null() | (pl.col("range_start") <= end))
        if written_after is not None:
            lf = lf.filter(pl.col("written_at") >= written_after)
        if written_before is not None:
            lf = lf.filter(pl.col("written_at") <= written_before)
        return lf.collect().sort("written_at")

    @ensure_deltalake_is_initialized
    def history(self, feature: str) -> pl.DataFrame:
        """Return the write timeline of one feature, oldest first.

        Each row is a write that touched ``feature``, with the feature ``version`` and ``table_addr``
        in effect after it. Writes that do not create a new version, such as appends, carry the
        current version forward. Versions created before lineage was recorded appear once, with
        null ``written_at`` and ``write_id``.

        Raises:
            MissingFeaturesException: If ``feature`` is not registered.

        """
        metadata = self.feature_metadata_frame().filter(pl.col("feature_name") == feature).collect()
        if metadata.is_empty():
            raise MissingFeaturesException(f"Feature not found in lake: {feature}")
        stamps = {"write_id": pl.String, "created_at": pl.Datetime("us", "UTC")}
        metadata = metadata.with_columns(**{name: pl.lit(None, dtype=dtype) for name, dtype in stamps.items() if name not in metadata.columns})
        versions = metadata.select("version", "table_addr", "signal_type", "write_id", "created_at", "owner")
        writes = self.lineage(features=[feature]).drop("signal_type", "feature_names", "table_addrs")
        unstamped = metadata.filter(pl.col("write_id").is_null())["version"].max()
        timeline = (
            writes.join(versions.select("write_id", "version").filter(pl.col("write_id").is_not_null()), on="write_id", how="left")
            .sort("written_at")
            .with_columns(pl.col("version").forward_fill().fill_null(pl.lit(unstamped, pl.Int64)))
            .join(versions.select("version", "table_addr", "signal_type"), on="version", how="left")
        )
        unrecorded = versions.join(writes.select("write_id"), on="write_id", how="anti").rename({"created_at": "written_at"})
        return (
            pl.concat([unrecorded, timeline], how="diagonal_relaxed")
            .sort("written_at", "version", nulls_last=False)
            .select(
                "version", "table_addr", "signal_type", "written_at", "write_id", *[c for c in writes.columns if c not in ("written_at", "write_id")]
            )
        )

    @ensure_deltalake_is_initialized
    def upstream(self, feature: str, version: int | None = None, max_depth: int | None = None) -> pl.DataFrame:
        """Walk the provenance graph of a feature version (latest by default), breadth first.

        Edges are, by ``kind``:

        - ``feature``: a stored feature a runtime-computed feature reads, at the version recorded
          in the ``inputs`` of the write that registered it.
        - ``previous_version``: the prior version of the same feature, whose rows an overlap or a
          consolidation carried into this version.
        - ``snapshot``: an entry of ``Lineage.upstream_snapshots`` on a write to this version.
        - ``source``: an entry of ``Lineage.sources`` on a write to this version; ``detail`` holds it as JSON.

        ``feature`` and ``previous_version`` edges are followed; ``depth`` is the distance from the
        requested feature.

        Raises:
            MissingFeaturesException: If ``feature`` (or ``version``) is not registered.

        """
        schema = {
            "feature_name": pl.String,
            "version": pl.Int64,
            "depth": pl.Int64,
            "kind": pl.String,
            "upstream": pl.String,
            "upstream_version": pl.Int64,
            "write_id": pl.String,
            "detail": pl.String,
        }
        metadata = self.feature_metadata_frame().collect()
        edges, seen, queue = [], set(), [(feature, version, 1)]
        while queue:
            name, ver, depth = queue.pop(0)
            rows = metadata.filter(pl.col("feature_name") == name)
            ver = rows["version"].max() if ver is None else ver
            if rows.filter(pl.col("version") == ver).is_empty():
                raise MissingFeaturesException(f"Feature version not found in lake: {name}@{ver}")
            if (name, ver) in seen or (max_depth is not None and depth > max_depth):
                continue
            seen.add((name, ver))
            found = []
            writes = self.history(name).filter(pl.col("version") == ver)
            if rows.filter(pl.col("version") == ver)["signal_type"][0] == "runtime_computed":
                for write in writes.iter_rows(named=True):
                    found.extend(("feature", i["feature_name"], i["version"], write["write_id"], None) for i in json.loads(write["inputs"] or "[]"))
            elif ver > 0:
                found.append(("previous_version", name, ver - 1, None, None))
            for write in writes.iter_rows(named=True):
                found.extend(("snapshot", snapshot, None, write["write_id"], None) for snapshot in write["upstream_snapshots"] or [])
                found.extend(("source", src["uri"], None, write["write_id"], json.dumps(src)) for src in json.loads(write["sources"] or "[]"))
            for kind, upstream, upstream_version, write_id, detail in found:
                edges.append((name, ver, depth, kind, upstream, upstream_version, write_id, detail))
                if kind in ("feature", "previous_version"):
                    queue.append((upstream, upstream_version, depth + 1))
        return pl.DataFrame(edges, schema=schema, orient="row")

    @ensure_deltalake_is_initialized
    def feature_metadata_frame(self, start: Comparable | None = None, end: Comparable | None = None) -> pl.LazyFrame:
        """This feature store's feature metadata table."""
        return self._apply_filters_to_lazy_frame(self._native_lake().scan_feature_metadata(), start, end)

    @ensure_deltalake_is_initialized
    def index_frame(self, start: Comparable | None = None, end: Comparable | None = None) -> pl.LazyFrame:
        """This feature store's index table, between ``start`` and ``end`` inclusive."""
        return self._native_lake().scan_index(start, end)

    def get_path(self, addr) -> str:
        """Convenience method to join a feature store's base path to a provided table address"""
        return os.path.join(self.base_path, addr)

    def gen_table_addr(self) -> str:
        """Generate a feature-table address."""
        return f"{self.table_name_prefix}delta_{uuid.uuid4().hex[:8]}"

    @ensure_deltalake_is_initialized
    def annotate(self, annotations: pl.DataFrame) -> None:
        """Attach comments and tags to features one physical table at a time.

        ``annotations`` matches the feature metadata schema with a string ``comment``
        column and a list-of-strings ``tags`` column added.
        """
        expected_schema = {**self.feature_metadata_frame().collect_schema(), "comment": pl.String, "tags": pl.List(pl.String)}
        if dict(annotations.schema) != expected_schema:
            raise ValueError(
                "annotations schema does not match the expected annotation schema. Pass the feature_metadata frame "
                "(from feature_metadata_frame()) for the features you want to annotate, with two columns added: "
                "a string `comment` column and a list-of-strings `tags` column.\n"
                f"  expected: {expected_schema}\n  received: {dict(annotations.schema)}"
            )
        annotations = (
            annotations.with_columns(pl.col("tags").fill_null([]))
            .filter(pl.col("comment").is_not_null() | (pl.col("tags").list.len() > 0))
            .sort("version", descending=True)
            .unique(subset=["table_addr", "feature_name"], keep="first", maintain_order=True)
        )
        self._native_lake().annotate(annotations.select("feature_name", "table_addr", "comment", "tags").rows())

    @ensure_deltalake_is_initialized
    def describe(self, features_metadata: pl.LazyFrame) -> pl.DataFrame:
        """Return selected feature metadata with physical-table annotations appended.

        Annotations are stored per ``(table_addr, feature_name)``, so feature metadata
        versions sharing a physical table receive the same annotation.
        """
        metadata = features_metadata.collect()
        stored = metadata.filter((pl.col("signal_type") != "runtime_computed") & pl.col("table_addr").is_not_null() & (pl.col("table_addr") != "n/a"))
        pairs = stored.select("feature_name", "table_addr").unique(maintain_order=True).rows()
        annotations = self._native_lake().annotations(pairs)
        described = metadata.join(annotations, on=["feature_name", "table_addr"], how="left")
        return described.with_columns(pl.col("tags").fill_null(pl.lit([], dtype=pl.List(pl.String))))

    def initialize(self, schema: ArrowSchema | None = None) -> GammaFeatureLake:
        """
        Create the index and metadata tables with the provided index schema, where they do not exist yet.
        """
        schema = schema or ArrowSchema.make(pa.schema([("timestamp", pa.timestamp("us", tz="UTC")), ("symbol", pa.string())]))
        if self.primary_sort_key not in schema.schema.names:
            raise ValueError(f"The provided primary sort key: {self.primary_sort_key} does not exist in the schema keys: {schema.schema.names}")
        self._native = NativeLake.create(self.base_path, schema.schema, **self._native_options())
        return self

    @ensure_deltalake_is_initialized
    def restore_to_timestamp(self, timestamp: datetime) -> GammaFeatureLake:
        """Reverts the lake to its state at ``timestamp`` and returns it; see :meth:`NativeLake.restore_to_timestamp`.

        The lineage table is restored too, so writes after ``timestamp`` leave no lineage rows.

        Args:
            timestamp: Timezone-aware cutoff; commits after it are reverted.

        """
        self._native_lake().restore_to_timestamp(timestamp)
        return self

    @singledispatchmethod
    @ensure_deltalake_is_initialized
    def read(self, *arg) -> pl.DataFrame:
        """Abstract base dispatch method for sequential reads of feature tables"""
        raise TypeError(
            "Invalid input types! Please pass a list of string feature names OR a filtered feature_metadata_table object, and optional start/end Comparables."
        )

    @read.register
    @ensure_deltalake_is_initialized
    def _(
        self,
        features: pl.DataFrame | None = None,
        start: Comparable | None = None,
        end: Comparable | None = None,
        materialized: bool = True,
    ) -> pl.DataFrame:
        duplicates = features.filter(features["feature_name"].is_duplicated())["feature_name"].unique().to_list()
        if duplicates:
            raise ValueError(
                f"feature_metadata DataFrame contains the same feature at multiple versions: {duplicates}. Make separate read() calls per version."
            )
        return self._native_lake().read_selected(features, start, end) if materialized else self._native_lake().scan_selected(features, start, end)

    @read.register
    @ensure_deltalake_is_initialized
    def _(
        self,
        features: list,
        targets: list | None = None,
        start: Comparable | None = None,
        end: Comparable | None = None,
        materialized: bool = True,
    ) -> pl.DataFrame:
        """
        Given a list of features, identifies the delta tables with the most up-to-date versions of those features,
        and reads them aligned to the index. Pass ``materialized=False`` to apply downstream filters lazily: filters
        on sort keys are pushed down into the index and every feature table. As-of joins retain right-hand
        carry-forward context, while runtime-computed reads apply downstream filters after computation so
        neighbouring-row semantics are preserved.
        """
        return self._native_lake().read(features, targets, start, end) if materialized else self._native_lake().scan(features, targets, start, end)

    @ensure_deltalake_is_initialized
    def feature_table(self, features: list[str], targets: list[str] | None = None):
        """The latest versions of ``features`` and ``targets`` as a table for DataFusion SQL.

        Needs the ``datafusion`` extra. See :meth:`NativeLake.feature_table`::

            ctx = datafusion.SessionContext()
            ctx.register_table("features", lake.feature_table(["f1", "f2"]))
            ctx.sql("SELECT * FROM features WHERE timestamp >= '2024-01-01'").to_polars()
        """
        return self._native_lake().feature_table(features, targets)

    def __setattr__(self, name: str, value: Any) -> None:
        if name in _MOVED_DELTA_OPTIONS:
            _warn_moved([name])
            name, value = "delta_options", {**self.delta_options.model_dump(exclude_unset=True), name: value}
        if name in type(self).model_fields:
            # Validating the assignment reopens the lake with the new configuration.
            self._native = None
        super().__setattr__(name, value)

    def __getstate__(self):
        # The native handle is a cache that cannot be pickled.
        state = super().__getstate__()
        private = state.get("__pydantic_private__")
        if private and private.get("_native") is not None:
            state = {**state, "__pydantic_private__": {**private, "_native": None}}
        return state

    def __copy__(self) -> GammaFeatureLake:
        copied = super().__copy__()
        copied._native = None
        return copied

    def __deepcopy__(self, memo: dict[int, Any] | None = None) -> GammaFeatureLake:
        # Copies what pickling would, so not the native handle. The copy shares the lock, which guards tables it shares.
        memo = {} if memo is None else memo
        memo[id(self.lock)] = self.lock
        copied = type(self).__new__(type(self))
        copied.__setstate__(copy.deepcopy(self.__getstate__(), memo))
        return copied

    def model_copy(self, *, update: Mapping[str, Any] | None = None, deep: bool = False) -> GammaFeatureLake:
        """A copy of the lake, which opens the lake itself rather than sharing this one's handle.

        Unlike pydantic's ``model_copy``, ``update`` is validated as the constructor's arguments are, and
        ``compression`` and ``target_file_size`` in it replace those in ``delta_options``.
        """
        copied = super().model_copy(deep=deep)
        if not update:
            return copied
        values = {name: getattr(copied, name) for name in copied.model_fields_set}
        if (moved := update.keys() & _MOVED_DELTA_OPTIONS) and "delta_options" not in update:
            values["delta_options"] = copied.delta_options.model_dump(exclude_unset=True, exclude=moved)
        return type(self).model_validate({**values, **update})

    def _native_options(self) -> dict[str, Any]:
        return {
            "index_path": self.index_path,
            "feature_metadata_path": self.feature_metadata_path,
            "table_metadata_path": self.table_metadata_path,
            "transaction_log_path": self.transaction_log_path,
            "lineage_path": self.lineage_path,
            "lineage_capture": self.lineage_capture,
            "primary_sort_key": self.primary_sort_key,
            "table_name_prefix": self.table_name_prefix,
            "delta_options": self.delta_options,
            "memory_limit": self.memory_limit,
            "runtime_computed_features": self.enable_runtime_computed_features,
            "lock": self.lock,
        }

    def _native_lake(self) -> NativeLake:
        """The native lake for this lake's configuration, opened on demand."""
        if self._native is not None:
            return self._native
        self._native = NativeLake(self.base_path, **self._native_options())
        return self._native

    @ensure_deltalake_is_initialized
    def _get_latest_feature_tables(self, feature_columns, feature_metadata: pl.DataFrame):
        pure_feature_columns = pl.Series("feature_name", list(set(feature_columns) - set(self.sort_keys)), dtype=pl.String)
        latest = feature_metadata.sort("version", descending=True, nulls_last=True).unique(subset=["feature_name"], keep="first")
        return latest.join(pure_feature_columns.to_frame(), how="right", on="feature_name")

    @validate_call(config=ConfigDict(arbitrary_types_allowed=True))
    def _add(
        self,
        df: pl.DataFrame,
        signal_type,
        owner: str = "missing_owner",
        feature_params: dict | None = None,
        overlap_mode: str = "copy",
        comments: Mapping[str, str] | None = None,
        tags: Mapping[str, Sequence[str]] | None = None,
        allow_new_index_values: bool = True,
        lineage: Lineage | dict | None = None,
    ) -> None:
        """Writes the columns of ``df`` as ``signal_type`` features.

        Each call scans the index once, so write every column and secondary key of a period in one
        call rather than several (see the Best-Practices wiki page).

        Args:
            overlap_mode: ``"copy"`` writes features that already exist to a new table, leaving the old
                one as it was; ``"merge"`` upserts into the existing table.
            allow_new_index_values: If ``False``, raise ``ValueError`` and write nothing when ``df`` holds
                keys that are not in the index.
            lineage: Provenance recorded in the write's row of the ``lineage`` table.

        """
        annotated = [*(comments or {}), *(tags or {})]
        if unknown := sorted({name for name in annotated if name not in df.columns or name in self.sort_keys}):
            raise ValueError(f"comments and tags name columns that are not written features: {unknown}")
        native = self._native_lake()
        if allow_new_index_values and set(df.columns) <= set(self.sort_keys):
            native.add_index_rows(df, lineage)
        else:
            native._add(df, signal_type, owner, overlap_mode, feature_params, comments, tags, allow_new_index_values, lineage)

    @ensure_deltalake_is_initialized
    def add_targets(
        self,
        df: pl.DataFrame,
        owner: str = "missing_owner",
        overlap_mode: Literal["copy", "merge"] = "copy",
        comments: Mapping[str, str] | None = None,
        tags: Mapping[str, Sequence[str]] | None = None,
        *,
        allow_new_index_values: bool = True,
        lineage: Lineage | dict | None = None,
    ) -> None:
        """Add target columns to the lake; see :meth:`add_features`."""
        self._add(
            df=df,
            signal_type="target",
            owner=owner,
            overlap_mode=overlap_mode,
            comments=comments,
            tags=tags,
            allow_new_index_values=allow_new_index_values,
            lineage=lineage,
        )

    @ensure_deltalake_is_initialized
    def add_features(
        self,
        df: pl.DataFrame,
        owner: str = "missing_owner",
        overlap_mode: Literal["copy", "merge"] = "copy",
        comments: Mapping[str, str] | None = None,
        tags: Mapping[str, Sequence[str]] | None = None,
        *,
        allow_new_index_values: bool = True,
        lineage: Lineage | dict | None = None,
    ) -> None:
        """Add feature columns to the lake.

        Each call scans and appends to the global index once, so batch related columns and
        complete primary-sort-key periods rather than splitting them across calls. See the
        ``Best-Practices`` wiki page for write-shape and backfill guidance.

        ``comments`` and ``tags`` map written columns to the comment and tags of the versions
        written, as :meth:`annotate` stores them. A feature given a comment but no tags keeps
        the tags stored with its table, and the reverse.

        Keys of ``df`` that are not in the index are added to it. With
        ``allow_new_index_values=False``, they raise ``ValueError`` instead, and nothing is written.

        ``lineage`` (a :class:`~gammalake.Lineage` or an equivalent ``dict``) records where the data
        came from in the write's row of the ``lineage`` table; see :meth:`lineage`.
        """
        self._add(
            df=df,
            signal_type="feature",
            owner=owner,
            overlap_mode=overlap_mode,
            comments=comments,
            tags=tags,
            allow_new_index_values=allow_new_index_values,
            lineage=lineage,
        )

    @ensure_deltalake_is_initialized
    @validate_call(config=ConfigDict(arbitrary_types_allowed=True))
    def add_index_rows(self, df: pl.DataFrame, lineage: Lineage | dict | None = None) -> None:
        """Extend the global index without adding features.

        No feature or table metadata is created. Tables holding a feature or target version are
        padded where the new rows fall inside their covered range; other tables are left
        untouched.

        Args:
            df: A DataFrame containing the sort-key columns. Other columns are ignored.
            lineage: Provenance recorded in the write's row of the ``lineage`` table.

        """
        self._native_lake().add_index_rows(df.select(self.sort_keys), lineage)

    @ensure_deltalake_is_initialized
    def sort_tables(self) -> list[str]:
        """Rewrite the tables whose rows are out of key order, so that reads need not sort them.

        See :meth:`NativeLake.sort_tables`.

        Returns:
            The addresses of the tables rewritten.
        """
        return self._native_lake().sort_tables()

    @ensure_deltalake_is_initialized
    def consolidate_feature_groups(self, features: list[str], lineage: Lineage | dict | None = None) -> str | None:
        """Merge the current FeatureGroup tables for the given features into one table.

        Only ``"feature"`` and ``"target"`` signal types may be consolidated. Each feature
        gets a new version in the new table, with its comment and tags.

        Args:
            features: Feature names to consolidate. They should share an update cadence.
            lineage: Provenance recorded in the ``lineage`` table. The consolidated feature versions
                are recorded as its ``inputs``.

        Returns:
            The new table address, or ``None`` if the features are already consolidated.

        Raises:
            MissingFeaturesException: If any requested feature does not exist.
            ValueError: If any requested feature has a non-consolidatable signal type.
        """
        return self._native_lake().consolidate_feature_groups(features, lineage)

    @ensure_deltalake_is_initialized
    def add_as_of_features(
        self,
        df: pl.DataFrame,
        params: dict,
        owner: str = "missing_owner",
        overlap_mode: Literal["copy", "merge"] = "copy",
        comments: Mapping[str, str] | None = None,
        tags: Mapping[str, Sequence[str]] | None = None,
        *,
        allow_new_index_values: bool = True,
        lineage: Lineage | dict | None = None,
    ) -> None:
        """Add as-of feature columns; see :meth:`add_features` for ``comments`` and ``tags``."""
        self._add(
            df=df,
            signal_type="as_of_feature",
            owner=owner,
            feature_params=params,
            overlap_mode=overlap_mode,
            comments=comments,
            tags=tags,
            allow_new_index_values=allow_new_index_values,
            lineage=lineage,
        )

    @ensure_deltalake_is_initialized
    def add_sparse_features(
        self,
        df: pl.DataFrame,
        owner: str = "missing_owner",
        overlap_mode: Literal["copy", "merge"] = "copy",
        comments: Mapping[str, str] | None = None,
        tags: Mapping[str, Sequence[str]] | None = None,
        *,
        allow_new_index_values: bool = True,
        lineage: Lineage | dict | None = None,
    ) -> None:
        """Add sparse features to this FeatureLake.

        Sparse features are stored without null sentinel rows — only rows with actual values
        are written to the physical Delta table.  At read time they are left-joined back to the
        global index, so every index row is returned with ``null`` where the sparse feature has
        no observation.

        Use sparse features for data that is genuinely sparse (e.g. corporate actions, earnings
        events, issuer attributes) where storing a null for every missing index row would be
        wasteful.  For slowly-changing data where you want the last known value carried forward,
        use :meth:`add_as_of_features` instead. See :meth:`add_features` for ``comments`` and
        ``tags``.
        """
        self._add(
            df=df,
            signal_type="sparse_feature",
            owner=owner,
            overlap_mode=overlap_mode,
            comments=comments,
            tags=tags,
            allow_new_index_values=allow_new_index_values,
            lineage=lineage,
        )

    @ensure_deltalake_is_initialized
    def add_runtime_computed_features(
        self, exprs: list[PolarsExpression], owner: str = "missing_owner", lineage: Lineage | dict | None = None
    ) -> None:
        """Add (and possibly increment the version) a serialized expression representing an adhoc runtime feature computation.

        The latest versions of the stored features the expressions read are recorded as the ``inputs``
        of the write's row of the ``lineage`` table.
        """
        self._native_lake().add_runtime_computed_features(exprs, owner, lineage)

    @ensure_deltalake_is_initialized
    def add_runtime_transforms(
        self, features: list[str], transforms: list[str], owner: str = "missing_owner", lineage: Lineage | dict | None = None
    ) -> None:
        """Register row-local transforms over stored features as runtime features.

        This convenience wrapper over :meth:`add_runtime_computed_features` registers every
        ``(feature, transform)`` pair as ``<feature>__<transform>``. Numeric outputs use
        ``Float64`` and propagate nulls; ``reciprocal`` also returns null for zero. ``missing``,
        ``nan``, and ``nonzero`` return booleans. ``positive`` and ``negative`` clamp to the
        non-negative part of the value and its negation, respectively, rather than returning
        sign predicates. ``sign`` returns ``-1``, ``0``, or ``1``, and ``signed_log1p`` computes
        ``sign(x) * log1p(abs(x))``.

        Args:
            features: Names of registered features to transform. Except when only ``missing`` is
                requested, each feature must be numeric when read.
            transforms: Transform names applied to every feature. Supported names are ``abs``,
                ``missing``, ``nan``, ``negative``, ``nonzero``, ``positive``, ``reciprocal``,
                ``sign``, ``signed_log1p``, and ``squared``.
            owner: Owner recorded for each generated runtime feature.
            lineage: Provenance recorded in the write's row of the ``lineage`` table.

        Raises:
            ValueError: If either list is empty or contains duplicates, a transform is unknown,
                a generated name conflicts with a sort key, runtime-computed features are
                disabled, a root feature is unregistered, or an output name is already registered.

        """
        for name, values in (("features", features), ("transforms", transforms)):
            if not values or len(values) != len(set(values)):
                raise ValueError(f"{name} must be a non-empty list without duplicates")

        builders = {
            "abs": lambda column: column.cast(pl.Float64).abs(),
            "missing": lambda column: column.is_null(),
            "nan": lambda column: column.cast(pl.Float64).is_nan(),
            "negative": lambda column: (-column.cast(pl.Float64)).clip(lower_bound=0),
            "nonzero": lambda column: column.cast(pl.Float64) != 0,
            "positive": lambda column: column.cast(pl.Float64).clip(lower_bound=0),
            "reciprocal": lambda column: pl.when(column.cast(pl.Float64) != 0).then(1 / column.cast(pl.Float64)),
            "sign": lambda column: column.cast(pl.Float64).sign(),
            "signed_log1p": lambda column: column.cast(pl.Float64).sign() * column.cast(pl.Float64).abs().log1p(),
            "squared": lambda column: column.cast(pl.Float64).pow(2),
        }
        if unknown := sorted(set(transforms) - set(builders)):
            raise ValueError(f"Unknown runtime transforms: {unknown}. Supported transforms: {sorted(builders)}")

        generated_names = {f"{feature}__{transform}" for feature in features for transform in transforms}
        if conflicts := sorted(generated_names & set(self.sort_keys)):
            raise ValueError(f"Runtime transform feature names conflict with sort keys: {conflicts}")

        expressions = [builders[transform](pl.col(feature)).alias(f"{feature}__{transform}") for feature in features for transform in transforms]
        self.add_runtime_computed_features(expressions, owner=owner, lineage=lineage)

    @staticmethod
    def merge(
        left: GammaFeatureLake,
        right: GammaFeatureLake,
        left_features: list | pl.DataFrame,
        right_features: list | pl.DataFrame,
        left_targets: list | None = None,
        right_targets: list | None = None,
        start: Comparable | None = None,
        end: Comparable | None = None,
        suffix: str = "_right",
    ) -> pl.DataFrame:
        """Read from two GammaFeatureLakes with the same sort keys and full-outer-join their outputs.

        The join runs on Polars' streaming engine. Both reads are sorted on ``sort_keys``; on
        Polars 1.37.0 and later they are declared sorted on ``primary_sort_key``, so the join merges
        them instead of building a hash table.

        Args:
            left: First GammaFeatureLake instance.
            right: Second GammaFeatureLake instance.  Must have the same ``sort_keys`` as *left*.
            left_features: Feature names to read from *left*, either as a list of strings or a
                pre-filtered ``feature_metadata`` DataFrame (e.g. to pin a specific version).
            right_features: Feature names to read from *right*, either as a list of strings or a
                pre-filtered ``feature_metadata`` DataFrame.
            left_targets: Target names to read from *left*.  Ignored when ``left_features`` is a
                DataFrame (targets are encoded in the metadata frame).  Defaults to ``[]``.
            right_targets: Target names to read from *right*.  Ignored when ``right_features`` is a
                DataFrame.  Defaults to ``[]``.
            start: Inclusive lower bound on ``primary_sort_key``.  Applied to both lakes.
            end: Inclusive upper bound on ``primary_sort_key``.  Applied to both lakes.
            suffix: Suffix appended to non-key columns whose names clash between the two lakes.

        Returns:
            A ``pl.DataFrame`` containing all rows from both lakes, sorted on ``sort_keys``.
            Rows present in only one lake have nulls in the columns sourced from the other.

        Raises:
            ValueError: If the two lakes have different ``sort_keys``.
        """
        if left.sort_keys != right.sort_keys:
            raise ValueError(f"Cannot merge two GammaFeatureLakes with different sort_keys: {left.sort_keys!r} vs {right.sort_keys!r}")

        def _read_lazy(lake: GammaFeatureLake, features: list | pl.DataFrame, targets: list | None) -> pl.LazyFrame:
            if isinstance(features, pl.DataFrame):
                return lake.read(features, start=start, end=end, materialized=False)
            return lake.read(features, targets, start=start, end=end, materialized=False)

        on = left.sort_keys
        left_lf = _read_lazy(left, left_features, left_targets)
        right_lf = _read_lazy(right, right_features, right_targets)

        if version.parse(pl.__version__) >= version.parse("1.37.0"):
            left_lf = left_lf.set_sorted(left.primary_sort_key)
            right_lf = right_lf.set_sorted(right.primary_sort_key)

        return left_lf.join(right_lf, on=on, how="full", coalesce=True, suffix=suffix).collect(engine="streaming")
