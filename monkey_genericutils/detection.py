"""
Functions for macaque detection in videos.
"""

import os
import re
import shutil
import subprocess
import sys
import progressbar
import numpy as np


_FRAME_TXT_RE = re.compile(r"^.+_(\d+)\.txt$")

_BUNDLED_WEIGHTS = {
    "macaque": os.path.join("yolov5_model_files", "train", "yolov5s_v6_img640", "weights", "best.pt"),
    "face": os.path.join("yolov5_model_files", "train", "face_datav6_img640", "weights", "best.pt"),
}


def get_model_weights(model="macaque"):
    """
    Return the absolute path to a bundled YOLOv5 weights file.

    Parameters
    ----------
    model : str, optional
        Model name: ``'macaque'`` (full-body macaque detector, default) or
        ``'face'`` (macaque face detector).

    Returns
    -------
    str
        Absolute path to the ``best.pt`` weights file.
    """
    if model not in _BUNDLED_WEIGHTS:
        available = ", ".join(sorted(_BUNDLED_WEIGHTS))
        raise ValueError(f"Unknown model {model!r}. Available bundled models: {available}")
    package_dir = os.path.dirname(os.path.abspath(__file__))
    weights_path = os.path.join(package_dir, _BUNDLED_WEIGHTS[model])
    if not os.path.isfile(weights_path):
        raise FileNotFoundError(f"Bundled weights file not found: {weights_path}")
    return weights_path


def _iter_detection_files(txtdirpath):
    """Yield (filename, frame_idx) pairs for valid YOLO detection .txt files."""
    for entry in os.listdir(txtdirpath):
        match = _FRAME_TXT_RE.match(entry)
        if match and os.path.isfile(os.path.join(txtdirpath, entry)):
            yield entry, int(match.group(1))


def get_detected_list(txtdirpath):
    """Get sorted list of detected frame indices from YOLO output .txt files."""
    detectedlist = [frame_idx for _, frame_idx in _iter_detection_files(txtdirpath)]
    detectedlist.sort()
    return detectedlist


def fix_detected_filenames_stride(txtdirpath, stride, videofile):
    """
    Fix YOLO output file indices according to stride.

    YOLO saves txt files with indices corresponding to the processed frame number,
    so when a stride > 1 is used the indexing must be mapped back to source frames:
    real_frame_idx = stride * (frame_idx - 1) + 1 (1-based indexing).
    """
    if stride < 1:
        raise ValueError(f"stride must be >= 1, got {stride}")
    if stride == 1:
        return txtdirpath

    txtdirpathfixed = txtdirpath + '_fixed'
    os.makedirs(txtdirpathfixed, exist_ok=True)
    detected_files = sorted(_iter_detection_files(txtdirpath), key=lambda item: item[1])
    videoname = os.path.splitext(os.path.basename(videofile))[0]
    print('\n Fixing the frame indices with correct stride ===== \n')
    for filename, n in progressbar.progressbar(detected_files):
        real_n = stride * (n - 1) + 1
        shutil.copy2(
            os.path.join(txtdirpath, filename),
            os.path.join(txtdirpathfixed, f"{videoname}_{real_n}.txt")
        )
    return txtdirpathfixed


def get_crop_coord_list(txtdirpath, videofile, numberofframes):
    """
    Get list of crop coordinates for each frame.

    Returns an np array of shape (numberofframes, 6) with columns:
    x1, y1, x2, y2, center_x, center_y.
    x1, y1, x2, y2 refer to the megabox corners containing the detected macaques,
    expressed in relative coordinates [0, 1].
    """
    from .utils import get_XY_coords_from_roi

    detected_set = set(get_detected_list(txtdirpath))
    videoname = os.path.splitext(os.path.basename(videofile))[0]
    coords = np.zeros((numberofframes, 6))
    x1 = y1 = x2 = y2 = 0.0
    center = [0.0, 0.0]
    print('\n \n Getting the coordinate list of the cropped frames')

    for f in progressbar.progressbar(range(1, numberofframes + 1)):
        if f in detected_set:
            txt_path = os.path.join(txtdirpath, f"{videoname}_{f}.txt")
            if os.path.getsize(txt_path) > 0:
                rois = np.loadtxt(txt_path)
                if rois.size > 0:
                    if rois.ndim == 2:
                        rois = np.delete(rois, 0, axis=1)
                    else:
                        rois = np.delete(rois, 0).reshape(1, -1)
                    x1, y1, x2, y2, center = get_XY_coords_from_roi(rois)
        coords[f - 1, :] = x1, y1, x2, y2, center[0], center[1]
    return coords


def macaquedetector3000(detect_script, weights, stride, basedir, source_video,
                        device='0', iou_thres=0.5, max_det=2):
    """
    Run YOLOv5 detection on a video.

    ``weights`` may be a path to a ``.pt`` file, a bundled model name
    (``'macaque'`` or ``'face'``), or ``None`` (defaults to bundled ``'macaque'``).
    """
    if weights is None:
        weights = get_model_weights("macaque")
    elif weights in _BUNDLED_WEIGHTS:
        weights = get_model_weights(weights)

    cmd = [
        sys.executable,
        str(detect_script),
        '--weights', str(weights),
        '--source', str(source_video),
        f'--device={device}',
        '--line-thickness=3',
        f'--iou-thres={iou_thres}',
        f'--max-det={max_det}',
        '--save-txt',
        '--project', str(basedir),
        f'--vid-stride={stride}',
    ]
    subprocess.run(cmd, check=True) 