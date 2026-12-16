"""Read-time dataset snapshots: pin the exact Delta versions a read used so it can be reproduced later."""

from __future__ import annotations

import hashlib
import uuid
from datetime import UTC, date, datetime
from decimal import Decimal
from typing import Any

import polars as pl
from pydantic import BaseModel, Field, field_serializer, field_validator

from gammalake.io import FrameIO

__all__ = ("DatasetSnapshot", "SnapshotFeature", "SnapshotFingerprint", "SnapshotVerification")

_BOUND_TYPES = {"datetime": datetime, "date": date, "int": int, "float": float, "str": str, "decimal": Decimal}
_BOUND_PARSERS = {"datetime": datetime.fromisoformat, "date": date.fromisoformat, "int": int, "float": float, "str": str, "decimal": Decimal}


def _gammalake_version() -> str:
    from gammalake import __version__

    return __version__


def frame_hash(df: pl.DataFrame) -> str:
    """Order- and column-sensitive SHA-256 over Polars row hashes. Only comparable across identical Polars versions."""
    return hashlib.sha256(df.hash_rows(seed=0, seed_1=1, seed_2=2, seed_3=3).to_numpy().tobytes()).hexdigest()


class SnapshotFeature(BaseModel):
    """One resolved feature in a snapshot, with the physical Delta version of the table it was read from."""

    feature_name: str
    version: int | None = None
    table_addr: str | None = None
    owner: str | None = None
    signal_type: str | None = None
    feature_params: str | None = None
    table_version: int | None = Field(None, description="Delta version of ``table_addr``; ``None`` for runtime-computed features.")
    dtype: str | None = Field(None, description="Polars dtype of the column in the pinned table version; ``None`` for runtime-computed features.")


class SnapshotFingerprint(BaseModel):
    """Optional summary of the frame a snapshot produced, used by ``GammaFeatureLake.verify(..., deep=True)``."""

    row_count: int
    columns: list[str]
    hash: str
    polars_version: str = Field(default_factory=lambda: pl.__version__)


class DatasetSnapshot(BaseModel):
    """Everything needed to reproduce a ``GammaFeatureLake.read`` bit-for-bit, without storing any feature data.

    Serialise with :meth:`to_json` / :meth:`to_dict` and restore with :meth:`from_json` / :meth:`from_dict`. Plain pydantic
    (rather than ccflow) models keep the JSON free of Python import paths, so persisted snapshots survive refactors.
    """

    snapshot_id: str = Field(default_factory=lambda: str(uuid.uuid4()), description="Stable identifier for referencing this snapshot.")
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    as_of: datetime | None = Field(None, description="Time-travel cutoff used to resolve versions, or ``None`` for the latest versions.")
    base_path: str
    sort_keys: list[str]
    primary_sort_key: str
    start: Any = None
    end: Any = None
    index_version: int
    feature_metadata_version: int
    table_metadata_version: int
    features: list[SnapshotFeature]
    fingerprint: SnapshotFingerprint | None = None
    gammalake_version: str = Field(default_factory=_gammalake_version)
    polars_version: str = Field(default_factory=lambda: pl.__version__)

    @field_serializer("start", "end")
    def _dump_bound(self, value: Any) -> dict | None:
        if value is None:
            return None
        kind = next(name for name, kind_type in _BOUND_TYPES.items() if type(value) is kind_type)
        return {"type": kind, "value": value.isoformat() if isinstance(value, date) else str(value) if isinstance(value, Decimal) else value}

    @field_validator("start", "end", mode="before")
    @classmethod
    def _load_bound(cls, value: Any) -> Any:
        if isinstance(value, dict) and set(value) == {"type", "value"}:
            return _BOUND_PARSERS[value["type"]](value["value"])
        if value is not None and type(value) not in _BOUND_TYPES.values():
            raise ValueError(f"Snapshot bounds must be one of {sorted(_BOUND_TYPES)}, got {type(value)!r}")
        return value

    @property
    def feature_names(self) -> list[str]:
        """Output feature columns in read order (sort keys excluded)."""
        return [feature.feature_name for feature in self.features]

    def metadata_frame(self) -> pl.DataFrame:
        """The pinned ``feature_metadata`` rows, in read order."""
        return pl.DataFrame(
            [
                feature.model_dump(include={"feature_name", "version", "table_addr", "owner", "signal_type", "feature_params"})
                for feature in self.features
            ],
            schema={
                "feature_name": pl.String,
                "version": pl.Int64,
                "table_addr": pl.String,
                "owner": pl.String,
                "signal_type": pl.String,
                "feature_params": pl.String,
            },
            orient="row",
        )

    def table_versions(self) -> dict[str, int]:
        """Pinned Delta version of every physical data table, keyed by table address."""
        return {feature.table_addr: feature.table_version for feature in self.features if feature.table_version is not None}

    def with_fingerprint(self, df: pl.DataFrame) -> DatasetSnapshot:
        """Return a copy carrying a row count and hash of ``df``, the frame produced by reading this snapshot."""
        return self.model_copy(update={"fingerprint": SnapshotFingerprint(row_count=df.height, columns=df.columns, hash=frame_hash(df))})

    def to_dict(self) -> dict:
        """JSON-compatible dict, e.g. for experiment trackers."""
        return self.model_dump(mode="json")

    def to_json(self, **kwargs: Any) -> str:
        """JSON string, suitable for saving next to a model artifact."""
        return self.model_dump_json(**kwargs)

    @classmethod
    def from_dict(cls, data: dict) -> DatasetSnapshot:
        """Inverse of :meth:`to_dict`."""
        return cls.model_validate(data)

    @classmethod
    def from_json(cls, data: str | bytes) -> DatasetSnapshot:
        """Inverse of :meth:`to_json`."""
        return cls.model_validate_json(data)


class SnapshotVerification(BaseModel):
    """Result of ``GammaFeatureLake.verify``. Truthy when every pinned table version is still readable."""

    snapshot_id: str
    deep: bool
    errors: dict[str, str] = Field(default_factory=dict, description="Problem description keyed by table path (or ``'data'`` for deep checks).")

    @property
    def ok(self) -> bool:
        """Whether verification found no problems."""
        return not self.errors

    def __bool__(self) -> bool:
        return self.ok


class PinnedIO(FrameIO):
    """Read-only ``FrameIO`` that serves every scan at a pinned Delta version and refuses unpinned paths and writes."""

    def __init__(self, inner: FrameIO, versions: dict[str, int]):
        self.inner = inner
        self.versions = versions

    def scan_delta(self, target, **kwargs):
        if target not in self.versions:
            raise KeyError(f"{target} is not pinned by this snapshot")
        return self.inner.scan_delta(target, version=self.versions[target], **kwargs)

    def is_deltatable(self, target):
        return self.inner.is_deltatable(target)

    def write_delta(self, df, target, *, delta_write_options=None, **kwargs):
        raise PermissionError("Snapshot reads are read-only")

    def merge_delta(self, df, target, on, matched_predicate=None, when_matched_update=None, when_not_matched_insert=None, **kwargs):
        raise PermissionError("Snapshot reads are read-only")
