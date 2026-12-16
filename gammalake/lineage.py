"""Write lineage for GammaFeatureLake.

Every write to a lake is identified by a ``write_id``. The id is stamped on the
``feature_metadata`` rows the write creates, attached to every Delta commit the write makes
(as ``gammalake.write_id`` commit metadata), and keys one row in the ``lineage`` system table
which records where the data came from (:class:`Lineage`) along with automatically captured
facts about the write itself.
"""

from __future__ import annotations

import getpass
import json
import socket
import sys
from datetime import datetime
from importlib.metadata import PackageNotFoundError, version as package_version
from typing import Any

import polars as pl
from ccflow import BaseModel
from deltalake import CommitProperties
from pydantic import Field

from gammalake.io import FrameIO

__all__ = (
    "WRITE_ID_COMMIT_KEY",
    "CodeRef",
    "Lineage",
    "LineageCapture",
    "RunRef",
    "SourceRef",
)

WRITE_ID_COMMIT_KEY = "gammalake.write_id"
"""Delta commit custom-metadata key holding the id of the lake write that made the commit."""

_OPERATION_COMMIT_KEY = "gammalake.operation"
_PACKAGES = ("gamma-lake", "polars", "deltalake", "polars-io-tools", "pyarrow")
_JSON_COLUMNS = ("sources", "inputs", "code", "run", "parameters", "tags", "environment")


class SourceRef(BaseModel):
    """An external input a write was derived from (a file, table, API, vendor feed, ...)."""

    uri: str = Field(description="Location or identifier of the source, e.g. ``s3://bucket/prices.parquet`` or ``vendor://prices/eod``.")
    kind: str | None = Field(None, description="Free-form source type, e.g. ``file``, ``delta``, ``api``, ``gammalake``.")
    version: str | None = Field(None, description="Version of the source that was read (Delta version, object version id, API revision, ...).")
    etag: str | None = Field(None, description="Content hash or ETag of the source that was read.")
    snapshot_id: str | None = Field(None, description="Snapshot identifier of the source, e.g. a GammaLake dataset snapshot id.")
    extracted_at: datetime | None = Field(None, description="When the source was read.")
    as_of: datetime | None = Field(None, description="The as-of / effective time the source was queried at.")
    attributes: dict[str, str] = Field(default_factory=dict, description="Additional source-specific attributes.")


class CodeRef(BaseModel):
    """The code that produced a write."""

    repo: str | None = Field(None, description="Repository URL or name.")
    git_sha: str | None = Field(None, description="Commit hash of the code.")
    entrypoint: str | None = Field(None, description="Script, module, or function that performed the write.")
    package_versions: dict[str, str] = Field(default_factory=dict, description="Versions of packages relevant to the computation.")


class RunRef(BaseModel):
    """The job or run that produced a write."""

    job_id: str | None = Field(None, description="Scheduler / orchestrator job or task id.")
    ray_job_id: str | None = Field(None, description="Ray job id. Captured automatically when Ray is initialized and this is unset.")
    mlflow_run_id: str | None = Field(None, description="MLflow run id.")
    attributes: dict[str, str] = Field(default_factory=dict, description="Additional run attributes, e.g. pipeline name or DAG run id.")


class Lineage(BaseModel):
    """User-supplied provenance for a single lake write.

    Pass an instance (or an equivalent ``dict``) as ``lineage=`` to any ``add_*`` method or to
    ``consolidate_feature_groups``. All fields are optional.
    """

    sources: list[SourceRef] = Field(default_factory=list, description="External inputs the written data was derived from.")
    upstream_snapshots: list[str] = Field(default_factory=list, description="Ids of dataset snapshots the written data was derived from.")
    code: CodeRef | None = Field(None, description="The code that produced the data.")
    run: RunRef | None = Field(None, description="The job or run that produced the data.")
    parameters: dict[str, Any] = Field(default_factory=dict, description="Parameters of the computation. Must be JSON-serializable.")
    description: str | None = Field(None, description="Free-text description of the write.")
    tags: dict[str, str] = Field(default_factory=dict, description="Free-form string tags for searching and grouping writes.")
    knowledge_time: datetime | None = Field(
        None,
        description="When the written data became available in the real world. Distinct from the primary sort key (event time) "
        "and from ``written_at`` (when it reached the lake).",
    )
    write_id: str | None = Field(None, description="Use this id for the write instead of generating one, e.g. to correlate with an orchestrator.")


class LineageCapture(BaseModel):
    """Controls what GammaFeatureLake records automatically for each write."""

    enabled: bool = Field(
        True, description="Write lineage rows and tag Delta commits. ``write_id``/``created_at`` are always stamped on feature metadata."
    )
    capture_user: bool = Field(True, description="Record the OS user performing the write.")
    capture_host: bool = Field(True, description="Record the hostname performing the write.")
    capture_environment: bool = Field(True, description="Record Python and package versions, and the Ray job id when available.")
    user: str | None = Field(None, description="Record this user instead of the OS user.")
    host: str | None = Field(None, description="Record this host instead of the machine hostname.")


class _CommitTaggingIO(FrameIO):
    """Delegates to another FrameIO, attaching commit metadata to every Delta write and merge."""

    def __init__(self, inner: FrameIO, custom_metadata: dict[str, str]):
        self.inner = inner
        self.custom_metadata = custom_metadata

    def _commit_properties(self) -> CommitProperties:
        return CommitProperties(custom_metadata=self.custom_metadata)

    def write_delta(self, df, target, *, delta_write_options=None, **kwargs):
        options = {"commit_properties": self._commit_properties(), **(delta_write_options or {})}
        return self.inner.write_delta(df, target, delta_write_options=options, **kwargs)

    def merge_delta(self, df, target, on, matched_predicate=None, when_matched_update=None, when_not_matched_insert=None, **kwargs):
        kwargs.setdefault("commit_properties", self._commit_properties())
        return self.inner.merge_delta(df, target, on, matched_predicate, when_matched_update, when_not_matched_insert, **kwargs)

    def scan_delta(self, target, **kwargs):
        return self.inner.scan_delta(target, **kwargs)

    def is_deltatable(self, target):
        return self.inner.is_deltatable(target)

    def annotate_table(self, table_addr, annotations):
        return self.inner.annotate_table(table_addr, annotations)

    def describe_table(self, table_addr, feature_names):
        return self.inner.describe_table(table_addr, feature_names)

    def restore_to_timestamp(self, target, timestamp):
        return self.inner.restore_to_timestamp(target, timestamp)

    def history(self, target):
        return self.inner.history(target)


def tag_commits(io: FrameIO, write_id: str, operation: str) -> FrameIO:
    """Return ``io`` wrapped so its Delta commits carry ``write_id``, if the backend supports commit metadata."""
    if not getattr(io, "supports_commit_metadata", False):
        return io
    return _CommitTaggingIO(io, {WRITE_ID_COMMIT_KEY: write_id, _OPERATION_COMMIT_KEY: operation})


def coerce_lineage(lineage: Lineage | dict | None) -> Lineage:
    """Validate the ``lineage=`` argument of a write method."""
    if lineage is None:
        return Lineage()
    if isinstance(lineage, Lineage):
        return lineage
    if isinstance(lineage, dict):
        return Lineage.model_validate(lineage)
    raise TypeError(f"lineage must be a Lineage, a dict, or None; got {type(lineage).__name__}")


def _safe(fn) -> str | None:
    try:
        return fn()
    except (AttributeError, KeyError, OSError, RuntimeError):
        return None


def _ray_job_id() -> str | None:
    ray = sys.modules.get("ray")
    if ray is None or not ray.is_initialized():
        return None
    return _safe(lambda: ray.get_runtime_context().get_job_id())


def _environment() -> dict[str, str]:
    env = {"python": sys.version.split()[0]}
    for package in _PACKAGES:
        try:
            env[package] = package_version(package)
        except PackageNotFoundError:
            continue
    return env


def lineage_schema(primary_sort_key_dtype: pl.DataType) -> dict[str, pl.DataType]:
    """Schema of the ``lineage`` system table. Nested values are stored as JSON strings for schema stability."""
    return {
        "write_id": pl.String,
        "written_at": pl.Datetime("us", "UTC"),
        "operation": pl.String,
        "signal_type": pl.String,
        "owner": pl.String,
        "feature_names": pl.List(pl.String),
        "table_addrs": pl.List(pl.String),
        "row_count": pl.Int64,
        "range_start": primary_sort_key_dtype,
        "range_end": primary_sort_key_dtype,
        "knowledge_time": pl.Datetime("us", "UTC"),
        "description": pl.String,
        "upstream_snapshots": pl.List(pl.String),
        "user": pl.String,
        "host": pl.String,
        **dict.fromkeys(_JSON_COLUMNS, pl.String),
    }


def build_lineage_row(
    *,
    lineage: Lineage,
    capture: LineageCapture,
    write_id: str,
    written_at: datetime,
    operation: str,
    primary_sort_key_dtype: pl.DataType,
    signal_type: str | None = None,
    owner: str | None = None,
    feature_names: list[str] | None = None,
    table_addrs: list[str] | None = None,
    row_count: int | None = None,
    range_start: Any = None,
    range_end: Any = None,
    inputs: list[dict] | None = None,
) -> pl.DataFrame:
    """Combine user lineage with automatically captured write facts into one ``lineage`` table row."""
    run = lineage.run
    if capture.capture_environment and (run is None or run.ray_job_id is None) and (ray_job_id := _ray_job_id()) is not None:
        run = (run or RunRef()).model_copy(update={"ray_job_id": ray_job_id})

    def dump(model):
        return None if model is None else model.model_dump_json(exclude_defaults=True, exclude={"type_"})

    row = {
        "write_id": write_id,
        "written_at": written_at,
        "operation": operation,
        "signal_type": signal_type,
        "owner": owner,
        "feature_names": sorted(feature_names or []),
        "table_addrs": sorted(set(table_addrs or [])),
        "row_count": row_count,
        "range_start": range_start,
        "range_end": range_end,
        "knowledge_time": lineage.knowledge_time,
        "description": lineage.description,
        "upstream_snapshots": lineage.upstream_snapshots,
        "user": capture.user or (_safe(getpass.getuser) if capture.capture_user else None),
        "host": capture.host or (_safe(socket.gethostname) if capture.capture_host else None),
        "sources": json.dumps([json.loads(dump(source)) for source in lineage.sources]),
        "inputs": json.dumps(inputs or [], default=str),
        "code": dump(lineage.code),
        "run": dump(run),
        "parameters": json.dumps(lineage.parameters, default=str, sort_keys=True),
        "tags": json.dumps(lineage.tags, sort_keys=True),
        "environment": json.dumps(_environment()) if capture.capture_environment else None,
    }
    return pl.DataFrame({key: [value] for key, value in row.items()}, schema=lineage_schema(primary_sort_key_dtype), strict=False)
