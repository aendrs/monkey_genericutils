"""
Minimal readers for behavioral annotation files (e.g., BORIS exports).
"""

import re
import pandas as pd

from .utils import convert_hhmmss_to_seconds


_PLAYER_PREFIX_RE = re.compile(r"^player\s*#\d+\s*:\s*", flags=re.IGNORECASE)


def _to_seconds(value):
    """Convert a numeric timestamp or 'hh:mm:ss.sss' string to float seconds."""
    if isinstance(value, str):
        value = value.strip()
        if ":" in value:
            return float(convert_hhmmss_to_seconds(value))
    return float(value)


def parse_boris_sources(source_str):
    """
    Parse a BORIS ``Source`` field into a list of media paths.

    Handles single or multi-player entries such as
    ``"player #1: /path/cam0.mp4; player #2: /path/cam1.mp4;"`` as well as
    plain semicolon-separated paths.
    """
    if source_str is None or (isinstance(source_str, float) and pd.isna(source_str)):
        return []
    paths = []
    for part in str(source_str).split(";"):
        cleaned = _PLAYER_PREFIX_RE.sub("", part.strip()).strip()
        if cleaned:
            paths.append(cleaned)
    return paths


def read_boris_csv(filepath, behaviors=None, state_only=True, min_duration=0.0):
    """
    Read a BORIS tabular CSV export into a standardized DataFrame.

    Supports both standard BORIS columns (``Start (s)``, ``Stop (s)``,
    ``Behavior``, ``Behavior type``, ``Duration (s)``, ``Source``) and
    simplified CSVs using ``Start time`` / ``Stop time``.

    Parameters
    ----------
    filepath : str
        Path to the BORIS CSV file
    behaviors : iterable of str, optional
        If provided, keep only rows whose ``Behavior`` is in this collection
    state_only : bool, optional
        If True (default) and a ``Behavior type`` column is present, keep only
        ``STATE`` events
    min_duration : float, optional
        Minimum bout duration in seconds (strictly greater than ``min_duration``
        when ``min_duration > 0``). Default is 0.0.

    Returns
    -------
    pandas.DataFrame
        DataFrame with columns: ``['behavior', 'start', 'stop', 'duration', 'sources']``
    """
    df = pd.read_csv(filepath)

    if "Behavior" not in df.columns:
        raise ValueError("CSV is missing required 'Behavior' column")

    if "Start (s)" in df.columns and "Stop (s)" in df.columns:
        start_col, stop_col = "Start (s)", "Stop (s)"
    elif "Start time" in df.columns and "Stop time" in df.columns:
        start_col, stop_col = "Start time", "Stop time"
    else:
        raise ValueError(
            "CSV must contain ('Start (s)', 'Stop (s)') or ('Start time', 'Stop time') columns"
        )

    if state_only and "Behavior type" in df.columns:
        df = df[df["Behavior type"] == "STATE"]

    if behaviors is not None:
        df = df[df["Behavior"].isin(behaviors)]

    columns = ["behavior", "start", "stop", "duration", "sources"]
    if df.empty:
        return pd.DataFrame(columns=columns)

    starts = df[start_col].map(_to_seconds)
    stops = df[stop_col].map(_to_seconds)

    if "Duration (s)" in df.columns:
        durations = pd.to_numeric(df["Duration (s)"], errors="coerce").fillna(stops - starts)
    else:
        durations = stops - starts

    source_col = None
    for candidate in ("Source", "Media file name"):
        if candidate in df.columns:
            source_col = candidate
            break

    if source_col is not None:
        sources = df[source_col].map(parse_boris_sources)
    else:
        sources = pd.Series([[] for _ in range(len(df))], index=df.index)

    out = pd.DataFrame(
        {
            "behavior": df["Behavior"].values,
            "start": starts.values,
            "stop": stops.values,
            "duration": durations.values,
            "sources": sources.values,
        }
    )

    if min_duration > 0:
        out = out[out["duration"] > min_duration]

    return out.reset_index(drop=True)
