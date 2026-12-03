"""
Example script demonstrating advanced video processing operations including negative class generation.
"""

import os
import cv2
import pandas as pd
from monkey_genericutils import video_processing, utils


def extract_negative_clips(video_path, behavior_dict, output_dir, basetime=10, negative_class_dir='Other'):
    """
    Extract video clips for negative class (non-behavior periods).

    Parameters
    ----------
    video_path : str
        Path to input video
    behavior_dict : dict
        Dictionary mapping behaviors to time intervals
    output_dir : str
        Directory to save output clips
    basetime : int, optional
        Minimum gap duration in seconds
    negative_class_dir : str, optional
        Name of directory for negative class clips
    """
    # Get video duration
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise IOError(f"Could not open video: {video_path}")
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    finally:
        cap.release()

    if not fps or fps <= 0:
        raise ValueError(f"Invalid FPS ({fps}) reported for video: {video_path}")
    duration = total_frames / fps

    # Create sorted list of all behavior intervals
    all_intervals = []
    for intervals in behavior_dict.values():
        all_intervals.extend(intervals)
    all_intervals.sort()

    # Find gaps between (possibly overlapping) behavior intervals
    negative_intervals = []
    current_time = 0.0

    for start, end in all_intervals:
        if start - current_time >= basetime:
            negative_intervals.append((current_time, start))
        current_time = max(current_time, end)

    # Add final interval if there's enough time left
    if duration - current_time >= basetime:
        negative_intervals.append((current_time, duration))

    # Extract negative clips
    negative_dir = os.path.join(output_dir, negative_class_dir)
    os.makedirs(negative_dir, exist_ok=True)

    for i, (start_time, end_time) in enumerate(negative_intervals):
        start_str = utils.format_seconds_to_hhmmss(start_time)
        end_str = utils.format_seconds_to_hhmmss(end_time)

        output_file = os.path.join(
            negative_dir,
            f"{os.path.splitext(os.path.basename(video_path))[0]}_negative_{i}.mp4"
        )

        video_processing.cut_video_clip(
            video_path,
            output_file,
            start_str,
            end_str,
            overwrite=True
        )


def _load_annotations_table(annotation_file):
    """Load an annotation table from CSV or Excel."""
    ext = os.path.splitext(annotation_file)[1].lower()
    if ext in ('.xlsx', '.xls'):
        return pd.read_excel(annotation_file)
    return pd.read_csv(annotation_file)


def process_annotation_file(annotation_file, behaviors, basetime=10,
                            behavior_col='Behavior', start_col='Start time', stop_col='Stop time'):
    """
    Process a generic annotation file to build behavior clip intervals.

    Parameters
    ----------
    annotation_file : str
        Path to annotation file (CSV or Excel)
    behaviors : list
        List of behaviors to extract
    basetime : int, optional
        Base time interval in seconds
    behavior_col : str, optional
        Column name containing behavior labels
    start_col : str, optional
        Column name containing clip start times ('hh:mm:ss.sss')
    stop_col : str, optional
        Column name containing clip stop times ('hh:mm:ss.sss')
    """
    df = _load_annotations_table(annotation_file)
    behavior_dict = {}

    for behavior in behaviors:
        behavior_dict[behavior] = []
        subset = df[df[behavior_col] == behavior]
        for _, row in subset.iterrows():
            tstartsecs = utils.convert_hhmmss_to_seconds(row[start_col])
            tendsecs = utils.convert_hhmmss_to_seconds(row[stop_col])
            clip_table = utils.create_clip_cut_table(tstartsecs, tendsecs, basetime)
            behavior_dict[behavior].extend(clip_table)

    return behavior_dict


def process_ballesta_annotations(annotation_file, behaviors, basetime=10):
    """
    Process a Ballesta-format annotation file (Excel or CSV) using
    ``macrocategory``, ``time_in``, and ``time_out`` columns.

    Parameters
    ----------
    annotation_file : str
        Path to Ballesta annotation file
    behaviors : list
        List of behaviors to extract
    basetime : int, optional
        Base time interval in seconds
    """
    return process_annotation_file(
        annotation_file,
        behaviors,
        basetime=basetime,
        behavior_col='macrocategory',
        start_col='time_in',
        stop_col='time_out',
    )


if __name__ == "__main__":
    # Example usage
    video_path = "path/to/your/video.mp4"
    annotation_file = "path/to/your/annotations.csv"
    output_dir = "path/to/output/directory"

    # Define behaviors
    behaviors = ['Feeding', 'Resting', 'Grooming', 'Moving']

    # Process annotations
    behavior_dict = process_annotation_file(
        annotation_file,
        behaviors,
        basetime=10,
    )

    # Extract behavior clips
    for behavior, intervals in behavior_dict.items():
        behavior_dir = os.path.join(output_dir, behavior)
        os.makedirs(behavior_dir, exist_ok=True)

        for i, (start_time, end_time) in enumerate(intervals):
            start_str = utils.format_seconds_to_hhmmss(start_time)
            end_str = utils.format_seconds_to_hhmmss(end_time)

            output_file = os.path.join(
                behavior_dir,
                f"{os.path.splitext(os.path.basename(video_path))[0]}_{i}.mp4"
            )

            video_processing.cut_video_clip(
                video_path,
                output_file,
                start_str,
                end_str,
                overwrite=True
            )

    # Extract negative clips
    extract_negative_clips(video_path, behavior_dict, output_dir)

    print("Advanced processing complete!") 