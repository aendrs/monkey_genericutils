"""
Functions for cropping videos based on detected macaques.
"""

import os
import re
import cv2
import numpy as np
import progressbar
from scipy.ndimage import gaussian_filter1d, uniform_filter1d
from vidgear.gears.stabilizer import Stabilizer
from vidgear.gears import VideoGear

from .utils import pad_img_to_square, convert_from_ms, rolling_median_by_column
from .detection import get_crop_coord_list, fix_detected_filenames_stride


def _natural_sort_key(name):
    """Sort strings with embedded numbers naturally (e.g., exp2 before exp10)."""
    return [int(part) if part.isdigit() else part.lower() for part in re.split(r"(\d+)", name)]


def _find_latest_yolo_labels_dir(basedir):
    """Find the 'labels' directory inside the latest YOLO run folder under basedir."""
    candidates = [
        name for name in os.listdir(basedir)
        if os.path.isdir(os.path.join(basedir, name, 'labels'))
    ]
    if not candidates:
        raise FileNotFoundError(f"No YOLO experiment directory containing a 'labels' folder found in: {basedir}")
    candidates.sort(key=_natural_sort_key)
    return os.path.join(basedir, candidates[-1], 'labels')


def _smooth_coords(coords, filter_type, filter_windoworsigma):
    """Apply temporal smoothing to crop coordinates."""
    if filter_type is None:
        return coords
    if filter_type == 'median':
        return rolling_median_by_column(coords, window_size=filter_windoworsigma, output_equal_length=True)
    if filter_type == 'gaussian':
        return gaussian_filter1d(coords, sigma=filter_windoworsigma, axis=0)
    if filter_type in ('uniform', 'mean'):
        return uniform_filter1d(coords, size=filter_windoworsigma, axis=0)
    raise ValueError(
        f"Unsupported filter_type: {filter_type!r}. Expected 'gaussian', 'median', 'uniform', 'mean', or None."
    )


def crop_frame(frame, coordsvec):
    """
    Crop a frame to a W x W square based on detected coordinates.

    Designed for tall frames (H >= W) such as vertical recordings; if H < W,
    the frame is padded to square and resized to (W, W).

    Parameters
    ----------
    frame : numpy.ndarray
        Input frame
    coordsvec : numpy.ndarray
        x1, y1, x2, y2, center[0](X), center[1](Y) of the single metabox containing
        detected boxes, in relative coords [0, 1]

    Returns
    -------
    numpy.ndarray
        Cropped (W, W, C) frame
    """
    pad = False
    H = frame.shape[0]
    W = frame.shape[1]

    # Coordinates in pixels, clamped to valid frame bounds
    fy1 = max(0, min(H, int(np.round(coordsvec[1] * H))))
    fy2 = max(0, min(H, int(np.round(coordsvec[3] * H))))
    fy = max(0, min(H, int(np.round(coordsvec[5] * H))))  # CENTER y

    if H < W:
        pad = True
        x1, x2 = 0, W
        y1, y2 = 0, H
    elif (fy2 - fy1) > W:
        pad = True
        x1, x2 = 0, W
        y1, y2 = fy1, fy2
    else:
        x1, x2 = 0, W
        y1 = max(0, min(H - W, fy - (W // 2)))
        y2 = y1 + W

    frame = frame[y1:y2, x1:x2, :]
    if pad:
        frame = pad_img_to_square(frame)
        frame = cv2.resize(frame, (W, W))
    assert frame.shape[0] == W and frame.shape[1] == W
    return frame


def crop_transformed_video(basedir, source_video, stride, unsharp=False, timestamp=True,
                           stabilize=False, suffix='_CROP', filter_type='gaussian',
                           filter_windoworsigma=20, overwrite=False):
    """
    Crop a video based on detected macaques.

    Parameters
    ----------
    basedir : str
        Base directory for output
    source_video : str
        Path to source video
    stride : int
        Stride for detection
    unsharp : bool, optional
        Whether to apply unsharp masking
    timestamp : bool, optional
        Whether to add timestamp to frames
    stabilize : bool, optional
        Whether to stabilize the video
    suffix : str, optional
        Suffix for output filename
    filter_type : str, optional
        Type of filter to apply ('gaussian', 'median', 'uniform', 'mean', or None)
    filter_windoworsigma : int, optional
        Window size or sigma for filter
    overwrite : bool, optional
        Whether to overwrite existing files

    Returns
    -------
    str
        Path to output video
    """
    # Create output video name
    stem = os.path.splitext(os.path.basename(source_video))[0]
    if unsharp:
        outvideofile = os.path.join(basedir, f"{stem}{suffix}_unsharp.mp4")
    else:
        outvideofile = os.path.join(basedir, f"{stem}{suffix}.mp4")

    if os.path.exists(outvideofile) and not overwrite:
        return outvideofile

    # Get the directory where the yolo labels were saved
    txtdirpath = _find_latest_yolo_labels_dir(basedir)

    if stride == 1:
        txtdirpathfixed = txtdirpath
    else:
        txtdirpathfixed = txtdirpath + '_fixed'
        if not os.path.exists(txtdirpathfixed):
            txtdirpathfixed = fix_detected_filenames_stride(txtdirpath, stride, source_video)

    # Load the video
    cap = cv2.VideoCapture(source_video)
    if not cap.isOpened():
        raise IOError(f"Could not open source video: {source_video}")

    numberofframes = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 0:
        fps = 60.0

    # Get coordinates for cropping
    coords = get_crop_coord_list(txtdirpathfixed, source_video, numberofframes)
    coords = _smooth_coords(coords, filter_type, filter_windoworsigma)

    # Initialize video writer
    out = cv2.VideoWriter(outvideofile, cv2.VideoWriter_fourcc(*'mp4v'), fps, (width, width))
    kernel = np.array([[-1, -1, -1], [-1, 9, -1], [-1, -1, -1]])

    # Initialize stabilizer if needed
    stab = Stabilizer(smoothing_radius=40, border_type='reflect_101') if stabilize else None

    # Parameters for timestamp
    font = cv2.FONT_HERSHEY_COMPLEX
    org = (10, width - 10)
    color = (0, 0, 255)
    fontScale = 1
    thickness = 2

    frame_idx = 0
    print('\n = = = cropping the video = = =')
    bar = progressbar.ProgressBar(max_value=max(numberofframes, 1), redirect_stdout=True)

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print('No frames grabbed!')
                break

            coord_vec = coords[min(frame_idx, len(coords) - 1), :] if len(coords) > 0 else np.zeros(6)
            if stabilize:
                stabilized_frame = stab.stabilize(frame)
                if stabilized_frame is None:
                    continue
                framecrop = crop_frame(stabilized_frame, coord_vec)
            else:
                framecrop = crop_frame(frame, coord_vec)

            if unsharp:
                framecrop = cv2.filter2D(framecrop, -1, kernel)

            if timestamp:
                _, hh, mm, ss = convert_from_ms(cap.get(cv2.CAP_PROP_POS_MSEC))
                hhmmss = f'{hh:02d}:{mm:02d}:{ss:05.3f}'
                cv2.putText(framecrop, hhmmss, org, font, fontScale, color, thickness,
                            cv2.LINE_AA, bottomLeftOrigin=False)

            out.write(framecrop)
            bar.update(min(frame_idx, numberofframes))
            frame_idx += 1
    finally:
        bar.finish()
        cap.release()
        out.release()
    return outvideofile


def crop_transformed_video_stabilize(basedir, source_video, stride, suffix='_CROP',
                                     filter_type='gaussian', filter_windoworsigma=20,
                                     overwrite=False):
    """
    Crop and stabilize a video based on detected macaques.

    Parameters
    ----------
    basedir : str
        Base directory for output
    source_video : str
        Path to source video
    stride : int
        Stride for detection
    suffix : str, optional
        Suffix for output filename
    filter_type : str, optional
        Type of filter to apply ('gaussian', 'median', 'uniform', 'mean', or None)
    filter_windoworsigma : int, optional
        Window size or sigma for filter
    overwrite : bool, optional
        Whether to overwrite existing files

    Returns
    -------
    str
        Path to output video
    """
    stem = os.path.splitext(os.path.basename(source_video))[0]
    outvideofile = os.path.join(basedir, f"{stem}{suffix}.mp4")
    if os.path.exists(outvideofile) and not overwrite:
        return outvideofile

    # Get the directory where the yolo labels were saved
    txtdirpath = _find_latest_yolo_labels_dir(basedir)

    if stride == 1:
        txtdirpathfixed = txtdirpath
    else:
        txtdirpathfixed = txtdirpath + '_fixed'
        if not os.path.exists(txtdirpathfixed):
            txtdirpathfixed = fix_detected_filenames_stride(txtdirpath, stride, source_video)

    # Read video metadata once and release the probe capture immediately
    cap = cv2.VideoCapture(source_video)
    if not cap.isOpened():
        raise IOError(f"Could not open source video: {source_video}")
    numberofframes = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    if not fps or fps <= 0:
        fps = 60.0

    # Get coordinates for cropping
    coords = get_crop_coord_list(txtdirpathfixed, source_video, numberofframes)
    coords = _smooth_coords(coords, filter_type, filter_windoworsigma)

    # Load the video with VideoGear for stabilization
    options = {'SMOOTHING_RADIUS': 40, 'BORDER_TYPE': 'black'}
    stream_stab = VideoGear(source=source_video, stabilize=True, **options).start()
    out = cv2.VideoWriter(outvideofile, cv2.VideoWriter_fourcc(*'mp4v'), fps, (width, width))

    frame_idx = 0
    print('\n = = = cropping the video = = =')
    bar = progressbar.ProgressBar(max_value=max(numberofframes, 1), redirect_stdout=True)

    try:
        while True:
            frame = stream_stab.read()
            if frame is None:
                break

            coord_vec = coords[min(frame_idx, len(coords) - 1), :] if len(coords) > 0 else np.zeros(6)
            framecrop = crop_frame(frame, coord_vec)
            out.write(framecrop)
            bar.update(min(frame_idx, numberofframes))
            frame_idx += 1
    finally:
        bar.finish()
        out.release()
        stream_stab.stop()
    return outvideofile 