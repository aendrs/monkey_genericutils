"""
Functions for video processing and transformation.
"""

import os
import subprocess
import cv2


def ffmpeg_video_transformation(video_original, rootdir='/data/socialeyes/EthoProcessedVideos', overwrite=False):
    """
    Transform a video using ffmpeg.

    Parameters
    ----------
    video_original : str
        Path to original video
    rootdir : str, optional
        Root directory for output
    overwrite : bool, optional
        Whether to overwrite existing files

    Returns
    -------
    tuple
        (basedir, videosmall) - Paths to output directory and transformed video
    """
    if not os.path.exists(video_original):
        raise FileNotFoundError(f"Input video file not found: {video_original}")

    if 'Camera0' in video_original:
        camera = 'Camera0'
    elif 'Camera1' in video_original:
        camera = 'Camera1'
    else:
        camera = 'other'

    basedir = os.path.join(rootdir, os.path.basename(os.path.dirname(video_original)), camera)
    os.makedirs(basedir, exist_ok=True)

    stem = os.path.splitext(os.path.basename(video_original))[0]
    videosmall = os.path.join(basedir, f"{stem}_small.mp4")
    if os.path.exists(videosmall) and not overwrite:
        return basedir, videosmall

    cmd = ['ffmpeg']
    if overwrite:
        cmd.append('-y')
    cmd.extend([
        '-i', str(video_original),
        '-vf', 'fps=60, scale=iw/2:ih/2, eq=saturation=1.1,unsharp',
        '-c:v', 'mpeg4',
        '-qscale:v', '2',
        '-vsync', '1',
        str(videosmall),
    ])
    subprocess.run(cmd, check=True)
    return basedir, videosmall


def cut_video_clip(video_in, video_out, time_start, time_end, overwrite=False):
    """
    Cut a video clip between specified times.

    Parameters
    ----------
    video_in : str
        Path to input video
    video_out : str
        Path to output video
    time_start : str
        Start time in format 'hh:mm:ss.sss'
    time_end : str
        End time in format 'hh:mm:ss.sss'
    overwrite : bool, optional
        Whether to overwrite existing files
    """
    if not os.path.exists(video_in):
        raise FileNotFoundError(f"Input video file not found: {video_in}")
    if os.path.exists(video_out) and not overwrite:
        return

    cmd = ['ffmpeg']
    if overwrite:
        cmd.append('-y')
    cmd.extend([
        '-i', str(video_in),
        '-ss', str(time_start),
        '-to', str(time_end),
        '-c:v', 'copy',
        '-c:a', 'copy',
        str(video_out),
    ])
    subprocess.run(cmd, check=True)


def cut_video_clip_crop(video_in, video_out, time_start, time_end, crop_ffmpeg_string, overwrite=False):
    """
    Cut and crop a video clip.

    Parameters
    ----------
    video_in : str
        Path to input video
    video_out : str
        Path to output video
    time_start : str
        Start time in format 'hh:mm:ss.sss'
    time_end : str
        End time in format 'hh:mm:ss.sss'
    crop_ffmpeg_string : str
        FFmpeg crop string in format 'width:height:x:y'
    overwrite : bool, optional
        Whether to overwrite existing files
    """
    if not os.path.exists(video_in):
        raise FileNotFoundError(f"Input video file not found: {video_in}")
    if os.path.exists(video_out) and not overwrite:
        return

    cmd = ['ffmpeg']
    if overwrite:
        cmd.append('-y')
    cmd.extend([
        '-i', str(video_in),
        '-ss', str(time_start),
        '-to', str(time_end),
        '-filter:v', f'crop={crop_ffmpeg_string}',
        str(video_out),
    ])
    subprocess.run(cmd, check=True)


def pad_video(basedir, source_video, suffix='_CROP', overwrite=False):
    """
    Pad a video to make it square.

    Parameters
    ----------
    basedir : str
        Base directory for output
    source_video : str
        Path to source video
    suffix : str, optional
        Suffix for output filename
    overwrite : bool, optional
        Whether to overwrite existing files

    Returns
    -------
    str
        Path to output video
    """
    from .utils import pad_img_to_square

    os.makedirs(basedir, exist_ok=True)
    stem = os.path.splitext(os.path.basename(source_video))[0]
    outvideofile = os.path.join(basedir, f"{stem}{suffix}.mp4")
    if os.path.exists(outvideofile) and not overwrite:
        return outvideofile

    cap = cv2.VideoCapture(source_video)
    if not cap.isOpened():
        raise IOError(f"Could not open source video: {source_video}")

    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 0:
        fps = 60.0

    maxside = max(width, height)
    out = cv2.VideoWriter(outvideofile, cv2.VideoWriter_fourcc(*'mp4v'), fps, (maxside, maxside))

    print('\n = = = padding video = = =')
    try:
        while True:
            ret, frameCV2 = cap.read()
            if not ret:
                break
            framepad = pad_img_to_square(frameCV2)
            out.write(framepad)
    finally:
        cap.release()
        out.release()
    return outvideofile


def generate_video_dataset_file(rootdir, output_file, classdir=None):
    """
    Generate video annotation TXT file for MMACTION2 library.

    Parameters
    ----------
    rootdir : str
        Root directory containing class subdirectories with video files
    output_file : str
        Path to output annotation file
    classdir : dict, optional
        Dictionary mapping class directory names to integer indices
    """
    if classdir is None:
        classdir = {'chilling': 0, 'foraging': 1, 'grooming': 2, 'moving': 3}

    output_abs = os.path.abspath(output_file)
    filelist = []
    for root, dirs, files in os.walk(rootdir, topdown=False):
        class_name = os.path.basename(root)
        if class_name not in classdir:
            continue
        label = classdir[class_name]
        for file in sorted(files):
            if file.startswith('.'):
                continue
            full_path = os.path.join(root, file)
            if os.path.abspath(full_path) == output_abs:
                continue
            filelist.append(f"{full_path} {label}")

    filelist.sort()
    with open(output_file, 'w') as fp:
        fp.write('\n'.join(filelist)) 