"""Write lineage for Gamma Lake.

Every write to a lake is a transaction with an id, the ``write_id``. The id marks every Delta
commit the write makes (the ``gammaLakeTag`` key of the commit's ``commitInfo``), names the
write in the transaction log (``transaction_id``), is stamped with ``created_at`` on the
``feature_metadata`` rows the write creates, and keys one row of the ``lineage`` table. That row
records where the data came from (:class:`Lineage`) along with facts the core captures about
the write itself.
"""

from __future__ import annotations

import getpass
import json
import socket
import sys
from datetime import UTC, datetime, timedelta
from importlib.metadata import PackageNotFoundError, version as package_version
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

__all__ = (
    "WRITE_ID_COMMIT_KEY",
    "CodeRef",
    "Lineage",
    "LineageCapture",
    "RunRef",
    "SourceRef",
)

WRITE_ID_COMMIT_KEY = "gammaLakeTag"
"""Key of a Delta commit's ``commitInfo`` holding the ``write_id`` of the lake write that made it."""

_PACKAGES = ("gamma-lake", "polars", "pyarrow")


class SourceRef(BaseModel):
    """An external input a write was derived from (a file, table, API, vendor feed, ...)."""

    model_config = ConfigDict(extra="forbid")

    uri: str = Field(description="Location or identifier of the source, e.g. ``s3://bucket/prices.parquet`` or ``vendor://prices/eod``.")
    kind: str | None = Field(None, description="Free-form source type, e.g. ``file``, ``delta``, ``api``, ``gammalake``.")
    version: str | None = Field(None, description="Version of the source that was read (Delta version, object version id, API revision, ...).")
    etag: str | None = Field(None, description="Content hash or ETag of the source that was read.")
    snapshot_id: str | None = Field(None, description="Snapshot identifier of the source, e.g. a Gamma Lake dataset snapshot id.")
    extracted_at: datetime | None = Field(None, description="When the source was read.")
    as_of: datetime | None = Field(None, description="The as-of / effective time the source was queried at.")
    attributes: dict[str, str] = Field(default_factory=dict, description="Additional source-specific attributes.")


class CodeRef(BaseModel):
    """The code that produced a write."""

    model_config = ConfigDict(extra="forbid")

    repo: str | None = Field(None, description="Repository URL or name.")
    git_sha: str | None = Field(None, description="Commit hash of the code.")
    entrypoint: str | None = Field(None, description="Script, module, or function that performed the write.")
    package_versions: dict[str, str] = Field(default_factory=dict, description="Versions of packages relevant to the computation.")


class RunRef(BaseModel):
    """The job or run that produced a write."""

    model_config = ConfigDict(extra="forbid")

    job_id: str | None = Field(None, description="Scheduler / orchestrator job or task id.")
    ray_job_id: str | None = Field(None, description="Ray job id. Captured automatically when Ray is initialized and this is unset.")
    mlflow_run_id: str | None = Field(None, description="MLflow run id.")
    attributes: dict[str, str] = Field(default_factory=dict, description="Additional run attributes, e.g. pipeline name or DAG run id.")


class Lineage(BaseModel):
    """Provenance supplied by the caller for a single lake write.

    Pass an instance (or an equivalent ``dict``) as ``lineage=`` to any ``add_*`` method or to
    ``consolidate_feature_groups``. All fields are optional.
    """

    model_config = ConfigDict(extra="forbid")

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
        "and from ``written_at`` (when it reached the lake). Must be timezone-aware.",
    )


class LineageCapture(BaseModel):
    """Controls what the Python package records about the machine performing each write."""

    model_config = ConfigDict(extra="forbid")

    capture_user: bool = Field(True, description="Record the OS user performing the write.")
    capture_host: bool = Field(True, description="Record the hostname performing the write.")
    capture_environment: bool = Field(True, description="Record Python and package versions, and the Ray job id when available.")
    user: str | None = Field(None, description="Record this user instead of the OS user.")
    host: str | None = Field(None, description="Record this host instead of the machine hostname.")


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


def _micros(value: datetime) -> int:
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("Lineage.knowledge_time must be a timezone-aware datetime")
    return (value - datetime(1970, 1, 1, tzinfo=UTC)) // timedelta(microseconds=1)


def lineage_json(lineage: Lineage | dict | None, capture: LineageCapture | None = None) -> str:
    """The ``lineage`` argument of the core's writes: ``lineage`` and the facts ``capture`` selects, as a JSON object."""
    if lineage is None:
        lineage = Lineage()
    elif isinstance(lineage, dict):
        lineage = Lineage.model_validate(lineage)
    elif not isinstance(lineage, Lineage):
        raise TypeError(f"lineage must be a Lineage, a dict, or None; got {type(lineage).__name__}")
    capture = capture or LineageCapture()
    run = lineage.run
    if capture.capture_environment and (run is None or run.ray_job_id is None) and (ray_job_id := _ray_job_id()) is not None:
        run = (run or RunRef()).model_copy(update={"ray_job_id": ray_job_id})
    dump = lineage.model_dump(mode="json", exclude_defaults=True, exclude={"run", "knowledge_time"})
    payload = {
        **dump,
        "user": capture.user or (_safe(getpass.getuser) if capture.capture_user else None),
        "host": capture.host or (_safe(socket.gethostname) if capture.capture_host else None),
        "run": None if run is None else run.model_dump(mode="json", exclude_defaults=True),
        "knowledge_time": None if lineage.knowledge_time is None else _micros(lineage.knowledge_time),
        "environment": _environment() if capture.capture_environment else None,
    }
    return json.dumps({key: value for key, value in payload.items() if value is not None}, sort_keys=True)
