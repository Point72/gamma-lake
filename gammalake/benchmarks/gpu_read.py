"""Benchmark the cuDF read engine against the CPU read, both ending in a float32 tensor on the GPU.

Run as a script on a machine with cuDF and torch::

    python -m gammalake.benchmarks.gpu_read --root /local/disk/gl-bench

Each case builds a synthetic lake once (reused if it exists), checks that ``read_cudf`` returns what
``GammaFeatureLake.read`` returns, then times one first run and the median of ``--runs`` warm runs.
``--cpu-only`` times the CPU path alone, for example under ``taskset`` with ``GAMMA_LAKE_THREADS``.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import statistics
import time
from collections.abc import Callable

import numpy as np
import polars as pl

__all__ = ("CASES", "build", "main")

START = dt.datetime(2015, 1, 1, tzinfo=dt.UTC)
# name: (days, symbols, tables, features per table, appends, merged days)
CASES = {
    "a_4x5": (2000, 500, 4, 5, 20, 0),
    "b_16x2": (2000, 500, 16, 2, 20, 0),
    "c_wide_8x8": (2000, 2500, 8, 8, 8, 0),
    "d_merged": (2000, 500, 1, 5, 20, 600),
}
WINDOW_DAYS = 20


def _chunk(rng: np.random.Generator, days: range, symbols: int, names: list[str], state: np.ndarray) -> pl.DataFrame:
    """Rows of ``days`` holding rounded random walks per symbol, continuing from ``state``."""
    steps = rng.standard_normal((len(days), symbols, len(names))) * 0.01
    walks = np.round(state + np.cumsum(steps, axis=0), 3)
    state[:] = walks[-1]
    timestamps = pl.datetime_range(START + dt.timedelta(days=days.start), START + dt.timedelta(days=days.stop - 1), "1d", eager=True, time_zone="UTC")
    data = {
        "timestamp": np.repeat(timestamps.to_numpy(), symbols),
        "symbol": np.tile(np.array([f"S{i:05d}" for i in range(symbols)]), len(days)),
    }
    data |= {name: walks[:, :, i].reshape(-1) for i, name in enumerate(names)}
    return pl.DataFrame(data).with_columns(pl.col("timestamp").dt.cast_time_unit("us").dt.replace_time_zone("UTC"))


def build(path: str, days: int, symbols: int, tables: int, per_table: int, appends: int, merged: int):
    """A lake of ``tables`` dense tables written in ``appends`` appends, with ``merged`` days merged in place."""
    from gammalake import GammaFeatureLake

    lake = GammaFeatureLake(base_path=path)
    groups = [[f"t{t:02d}_f{f}" for f in range(per_table)] for t in range(tables)]
    names = [n for group in groups for n in group]
    if os.path.exists(os.path.join(path, "index")):
        return lake, names
    lake.initialize()
    rng = np.random.default_rng(0)
    state = np.full((symbols, len(names)), 100.0)
    step = days // appends
    for i, first in enumerate(range(0, days, step)):
        chunk = _chunk(rng, range(first, min(first + step, days)), symbols, names, state)
        if i == 0:
            for group in groups:
                lake.add_features(chunk.select("timestamp", "symbol", *group))
        else:
            lake.add_features(chunk)
    if merged:
        first = days // 2
        lake.add_features(_chunk(rng, range(first, first + merged), symbols, names, state), overlap_mode="merge")
    return lake, names


def _median(run: Callable[[], dict[str, float]], runs: int) -> tuple[dict[str, float], dict[str, float]]:
    first = run()
    warm = [run() for _ in range(runs)]
    return first, {k: statistics.median(w[k] for w in warm) for k in first}


def _cpu(lake, names: list[str], start, end) -> Callable[[], dict[str, float]]:
    import torch

    def run() -> dict[str, float]:
        t0 = time.perf_counter()
        frame = lake.read(names, start=start, end=end)
        t1 = time.perf_counter()
        tensor = frame.select(names).to_torch(dtype=pl.Float32).cuda()
        torch.cuda.synchronize()
        t2 = time.perf_counter()
        del tensor
        return {"read": t1 - t0, "tensor": t2 - t0}

    return run


def _gpu(lake, names: list[str], start, end) -> Callable[[], dict[str, float]]:
    import cupy
    import torch

    from gammalake.gpu import read_cudf

    def run() -> dict[str, float]:
        t0 = time.perf_counter()
        frame = read_cudf(lake, names, start=start, end=end)
        cupy.cuda.runtime.deviceSynchronize()
        t1 = time.perf_counter()
        tensor = torch.from_dlpack(frame[names].to_cupy(dtype=np.float32, na_value=np.nan))
        torch.cuda.synchronize()
        t2 = time.perf_counter()
        del frame, tensor
        return {"read": t1 - t0, "tensor": t2 - t0}

    return run


def _sizes(lake, names: list[str], start, end) -> tuple[float, float]:
    """MB on disk of the files a read touches (before row-group pruning) and MB decoded."""
    from gammalake.gpu import _Table

    native = lake._native_lake()
    bounds = [(op, value) for _, op, value in native._window(start, end)[0]]
    addrs = {row[1] for row in native._lake.resolve(names, [])} | {lake.index_path}
    disk = sum(size for addr in addrs for _, size in _Table(os.path.join(lake.base_path, addr), native.primary_sort_key, bounds).files)
    decoded = lake.read(names, start=start, end=end).estimated_size()
    return disk / 1e6, decoded / 1e6


def startup() -> dict[str, float]:
    """Seconds to import cuDF and run its first operation, and to initialise CUDA in torch."""
    t0 = time.perf_counter()
    import cudf

    cudf.Series([1.0, 2.0]).sum()
    t1 = time.perf_counter()
    import torch

    torch.zeros(1).cuda()
    torch.cuda.synchronize()
    return {"cudf": t1 - t0, "torch_cuda": time.perf_counter() - t1}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", required=True, help="directory for the benchmark lakes, on local disk")
    parser.add_argument("--cases", nargs="*", default=list(CASES))
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--cpu-only", action="store_true")
    parser.add_argument("--out", help="write the results as JSON here")
    args = parser.parse_args()
    # Without GPUDirect Storage, KvikIO falls back to POSIX reads anyway; compatibility mode does so without cuFile warnings.
    os.environ.setdefault("KVIKIO_COMPAT_MODE", "ON")

    results = {"startup": startup() if not args.cpu_only else None, "threads": os.environ.get("GAMMA_LAKE_THREADS"), "cases": []}
    for case in args.cases:
        days, symbols, tables, per_table, appends, merged = CASES[case]
        t0 = time.perf_counter()
        lake, names = build(os.path.join(args.root, case), days, symbols, tables, per_table, appends, merged)
        print(f"{case}: lake ready in {time.perf_counter() - t0:.1f}s", flush=True)
        window_start = START + dt.timedelta(days=days * 3 // 4)
        for read, (start, end) in {"full": (None, None), "window": (window_start, window_start + dt.timedelta(days=WINDOW_DAYS - 1))}.items():
            if not args.cpu_only:
                from polars.testing import assert_frame_equal

                from gammalake.gpu import read_cudf

                assert_frame_equal(pl.from_arrow(read_cudf(lake, names, start=start, end=end).to_arrow()), lake.read(names, start=start, end=end))
            disk, decoded = _sizes(lake, names, start, end)
            row = {"case": case, "read": read, "rows": lake.read(names[:1], start=start, end=end).height, "features": len(names)}
            row |= {"disk_mb": disk, "decoded_mb": decoded}
            row["cpu_first"], row["cpu"] = _median(_cpu(lake, names, start, end), args.runs)
            if not args.cpu_only:
                row["gpu_first"], row["gpu"] = _median(_gpu(lake, names, start, end), args.runs)
            print(json.dumps(row), flush=True)
            results["cases"].append(row)
    if args.out:
        with open(args.out, "w") as file:
            json.dump(results, file, indent=1)


if __name__ == "__main__":
    main()
