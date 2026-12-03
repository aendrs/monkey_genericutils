"""
Utility functions for the monkey_genericutils package.
"""

import datetime
import math
import numpy as np


def format_seconds_to_hhmmss(seconds):
    """Format a duration in seconds as 'hh:mm:ss.sss'."""
    seconds = float(seconds)
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = seconds % 60
    return f"{hours:02d}:{minutes:02d}:{secs:06.3f}"


def create_clip_cut_table(tstartsecs, tendsecs, basetime=10, align_to_grid=False, as_strings=False):
    """
    Split a [tstartsecs, tendsecs] interval into clip segments of roughly ``basetime`` seconds.

    By default (``align_to_grid=False``), all segments stay strictly within
    ``[tstartsecs, tendsecs]``: full ``basetime`` chunks are taken while at least
    ``2 * basetime`` remains, and any remainder in ``[1.5 * basetime, 2 * basetime)``
    is split into two equal halves (shorter remainders are kept as one clip).

    When ``align_to_grid=True``, boundaries are snapped outward to multiples of
    ``basetime`` via floor/ceil.

    Parameters
    ----------
    tstartsecs : float
        Start time in seconds
    tendsecs : float
        End time in seconds
    basetime : int or float, optional
        Target segment duration in seconds (must be > 0)
    align_to_grid : bool, optional
        If True, snap start/end outward to multiples of ``basetime``.
        Default is False (exact bout boundaries).
    as_strings : bool, optional
        If True, format each (start, end) tuple as ('hh:mm:ss.sss', 'hh:mm:ss.sss').
        Default is False (numeric seconds).

    Returns
    -------
    list of tuple
        List of (start, end) tuples
    """
    if basetime <= 0:
        raise ValueError("basetime must be positive")
    tstartsecs = float(tstartsecs)
    tendsecs = float(tendsecs)
    if tendsecs <= tstartsecs:
        return []

    if align_to_grid:
        start_idx = int(math.floor(tstartsecs / basetime))
        end_idx = int(math.ceil(tendsecs / basetime))
        segments = [(k * basetime, (k + 1) * basetime) for k in range(start_idx, end_idx)]
    else:
        eps = 1e-9
        segments = []
        cur = tstartsecs
        while (tendsecs - cur) >= (2.0 * basetime - eps):
            nxt = cur + basetime
            segments.append((round(cur, 3), round(nxt, 3)))
            cur = nxt

        remainder = tendsecs - cur
        if remainder > eps:
            if remainder >= (1.5 * basetime - eps):
                mid = cur + remainder / 2.0
                segments.append((round(cur, 3), round(mid, 3)))
                segments.append((round(mid, 3), round(tendsecs, 3)))
            else:
                segments.append((round(cur, 3), round(tendsecs, 3)))

    if as_strings:
        return [(format_seconds_to_hhmmss(s), format_seconds_to_hhmmss(e)) for s, e in segments]
    return segments

def convert_from_ms(milliseconds):
    """Convert milliseconds to days, hours, minutes, seconds."""
    seconds, milliseconds = divmod(milliseconds, 1000)
    minutes, seconds = divmod(seconds, 60)
    hours, minutes = divmod(minutes, 60)
    days, hours = divmod(hours, 24)
    seconds = seconds + milliseconds/1000
    return int(days), int(hours), int(minutes), seconds

def convert_hhmmss_to_seconds(time_str):
    """Convert time string in format 'hh:mm:ss.sss' to seconds."""
    hours, minutes, seconds = time_str.split(':')
    total_seconds = (int(hours)*3600) + (int(minutes)*60) + float(seconds)
    return round(total_seconds, 3)

def convert_datetime_format_to_seconds(datetimeobject):
    """Convert datetime object to seconds."""
    seconds = datetime.timedelta(
        hours=datetimeobject.hour,
        minutes=datetimeobject.minute,
        seconds=datetimeobject.second,
        milliseconds=datetimeobject.microsecond/1000
    ).total_seconds()
    return seconds

def pad_img_to_square(img):
    """Pad an image to make it square."""
    h, w = img.shape[:2]
    maxside = max(h, w)
    if img.ndim == 2:
        imgsq = np.zeros((maxside, maxside), dtype=img.dtype)
        imgsq[:h, :w] = img
    else:
        imgsq = np.zeros((maxside, maxside, img.shape[2]), dtype=img.dtype)
        imgsq[:h, :w, :] = img
    return imgsq

def rolling_window(array, window_size, freq, axis=0):
    """Create a rolling window view of an array."""
    if window_size < 1 or window_size > array.shape[axis]:
        raise ValueError(
            f"window_size ({window_size}) must be between 1 and array.shape[{axis}] ({array.shape[axis]})"
        )
    if freq < 1:
        raise ValueError(f"freq ({freq}) must be >= 1")
    shape = array.shape[:axis] + (array.shape[axis] - window_size + 1, window_size) + array.shape[axis+1:]
    strides = array.strides[:axis] + (array.strides[axis],) + array.strides[axis:]
    rolled = np.lib.stride_tricks.as_strided(array, shape=shape, strides=strides)
    return np.take(rolled, np.arange(0, shape[axis], freq), axis=axis)

def rolling_median_by_column(array, window_size, output_equal_length=True):
    """Calculate rolling median by column for a 2D array."""
    if len(array.shape) != 2:
        raise AssertionError('array must be a bidimensional array')
    if window_size < 1:
        raise ValueError(f"window_size ({window_size}) must be >= 1")
    if array.shape[0] == 0:
        return array.copy()
    effective_window = min(window_size, array.shape[0])
    arr_windowed = rolling_window(array, effective_window, freq=1, axis=0)
    arr_med = np.median(arr_windowed, axis=1)
    if output_equal_length:
        delta = array.shape[0] - arr_med.shape[0]
        arr_med = np.repeat(arr_med, [1]*(arr_med.shape[0]-1) + [1+delta], axis=0)
    return arr_med

def get_XY_coords_from_roi(rois):
    """Get coordinates from ROI array."""
    if not isinstance(rois, np.ndarray):
        raise TypeError('the roi needs to be a numpy array')
    if rois.ndim != 2 or rois.shape[0] == 0 or rois.shape[1] < 4:
        raise ValueError('rois must be a non-empty 2D numpy array with at least 4 columns')

    x1, x2, y1, y2 = ([] for i in range(4))
    for i in range(rois.shape[0]):
        x1.append(rois[i,0]-(rois[i,2]/2))
        y1.append(rois[i,1]-(rois[i,3]/2))
        x2.append(rois[i,0]+(rois[i,2]/2))
        y2.append(rois[i,1]+(rois[i,3]/2))    
    x1 = np.min(x1)
    y1 = np.min(y1)
    x2 = np.max(x2)
    y2 = np.max(y2)
    center = np.mean(rois, axis=0)[0:2]
    return x1, y1, x2, y2, center 