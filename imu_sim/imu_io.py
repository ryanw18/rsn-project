"""Load a real IMU recording from CSV into the standard SI layout.

Standard layout: time (s, starting at 0), acc_x/y/z (m/s^2), gyr_x/y/z (rad/s).
Column names and units are auto-detected where possible; override them when
the guess is wrong (the guesses are printed).
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from .virtual_imu import ACC, GYR, G

# Normalised names (lower-case, punctuation removed): "Acc_X (g)" -> "accxg".
# Single-letter prefixes are only accepted before the axis ("ax", "gx").
_ACC_LONG = "acc|accel|accelerometer|acceleration"
_GYR_LONG = "gyr|gyro|gyroscope|omega|angvel|angularvelocity|rotationrate"
_ACC_PREFIX = (_ACC_LONG, "a")
_GYR_PREFIX = (_GYR_LONG, "g|w")


def _norm(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(name).lower())


def _find_axes(columns, prefix: tuple[str, str]) -> list[str] | None:
    """Find x/y/z columns. Long prefixes ("acc", "gyro", ...) are tried first;
    single letters ("ax", "gx") only when the whole name is that short form
    plus an optional unit, so "GyroX" can never be read as "g" + "y"."""
    long, short = prefix
    normed = {_norm(c): c for c in columns}
    patterns = (
        lambda axis: rf"^(({long}){axis}|{axis}({long})).*$",
        lambda axis: rf"^({short}){axis}(g|ms2|mps2|mss|rads|rps|degs|dps|\d.*)?$",
    )
    for make in patterns:
        found = []
        for axis in "xyz":
            pat = re.compile(make(axis))
            hits = [orig for n, orig in normed.items() if pat.match(n)]
            if not hits:
                break
            found.append(sorted(hits, key=len)[0])
        else:
            return found
    return None


def _find_time(columns) -> str | None:
    for c in columns:
        n = _norm(c)
        if n in ("t", "time", "times", "timestamp", "timestamps", "seconds", "sec", "elapsed") \
                or n.startswith("time") or n.startswith("timestamp"):
            return c
    return None


def _info(msg: str) -> None:
    print(f"  imu: {msg}", file=sys.stderr)


def load_imu_csv(path: str | Path, *, time_col: str | None = None,
                 acc_cols: list[str] | None = None, gyr_cols: list[str] | None = None,
                 time_unit: str = "auto", acc_unit: str = "auto", gyr_unit: str = "auto",
                 rate: float | None = None) -> pd.DataFrame:
    """Read an IMU CSV.

    time_unit: auto | s | ms | us | ns     acc_unit: auto | g | m/s2
    gyr_unit:  auto | rad/s | deg/s        rate: sample rate if there is no time column
    """
    raw = pd.read_csv(path, sep=None, engine="python")
    cols = list(raw.columns)

    acc_cols = acc_cols or _find_axes(cols, _ACC_PREFIX)
    gyr_cols = gyr_cols or _find_axes(cols, _GYR_PREFIX)
    if not acc_cols or not gyr_cols:
        raise ValueError(
            f"Could not identify accelerometer/gyroscope columns in {path}.\n"
            f"Columns found: {cols}\nPass them explicitly, e.g. "
            "--acc-cols AccX AccY AccZ --gyr-cols GyrX GyrY GyrZ")
    _info(f"accelerometer columns {acc_cols}, gyroscope columns {gyr_cols}")

    # ---- time ----
    time_col = time_col or _find_time(cols)
    if time_col is None:
        if not rate:
            raise ValueError("No time column found; pass --time-col or --imu-rate.")
        t = np.arange(len(raw)) / rate
        _info(f"no time column, assuming {rate} Hz")
    else:
        tc = raw[time_col]
        if not np.issubdtype(tc.dtype, np.number):
            t = (pd.to_datetime(tc) - pd.to_datetime(tc).iloc[0]).dt.total_seconds().to_numpy()
            time_unit = "s"
        else:
            t = tc.to_numpy(dtype=float)
        if time_unit == "auto":
            dt = np.median(np.diff(t))
            for unit, scale in (("s", 1.0), ("ms", 1e-3), ("us", 1e-6), ("ns", 1e-9)):
                if 1e-4 <= dt * scale <= 0.5:
                    time_unit = unit
                    break
            else:
                raise ValueError(f"Cannot infer time unit (median step {dt}); pass --time-unit.")
            _info(f"time column '{time_col}' interpreted as {time_unit}")
        t = (t - t[0]) * {"s": 1.0, "ms": 1e-3, "us": 1e-6, "ns": 1e-9}[time_unit]

    acc = raw[acc_cols].to_numpy(dtype=float)
    gyr = raw[gyr_cols].to_numpy(dtype=float)

    if acc_unit == "auto":
        mag = np.nanmedian(np.linalg.norm(acc, axis=1))
        acc_unit = "g" if mag < 3.0 else "m/s2"
        _info(f"median |acc| = {mag:.2f} -> assuming {acc_unit}")
    if acc_unit == "g":
        acc = acc * G
    if gyr_unit == "auto":
        p99 = np.nanpercentile(np.abs(gyr), 99)
        gyr_unit = "deg/s" if p99 > 15.0 else "rad/s"
        _info(f"99th pct |gyr| = {p99:.1f} -> assuming {gyr_unit} (override with --gyr-unit)")
    if gyr_unit == "deg/s":
        gyr = np.deg2rad(gyr)

    df = pd.DataFrame({"time": t, **{c: acc[:, i] for i, c in enumerate(ACC)},
                       **{c: gyr[:, i] for i, c in enumerate(GYR)}})
    df = df.dropna().drop_duplicates("time").sort_values("time").reset_index(drop=True)
    return df
