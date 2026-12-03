"""
Example script demonstrating video clipping and dataset generation operations.
"""

import os
from monkey_genericutils import annotations, video_processing, utils


def open_boris_csv(file, behaviors=None, basetime=10, min_duration=0.0):
    """
    Open and process a BORIS CSV file into clip intervals per behavior.

    Parameters
    ----------
    file : str
        Path to BORIS CSV file
    behaviors : list, optional
        List of behaviors to extract
    basetime : int, optional
        Base time interval in seconds
    min_duration : float, optional
        Minimum bout duration in seconds

    Returns
    -------
    dict
        Dictionary mapping behaviors to their (start, end) time intervals in seconds
    """
    if behaviors is None:
        behaviors = ['Feeding', 'Resting', 'Grooming']

    df = annotations.read_boris_csv(file, behaviors=behaviors, min_duration=min_duration)
    behavior_dict = {behavior: [] for behavior in behaviors}

    for _, row in df.iterrows():
        clip_table = utils.create_clip_cut_table(row['start'], row['stop'], basetime=basetime)
        behavior_dict[row['behavior']].extend(clip_table)

    return behavior_dict


def extract_behavior_clips(video_path, behavior_dict, output_dir, basefilesuffix='_small.mp4'):
    """
    Extract video clips for different behaviors.

    Parameters
    ----------
    video_path : str
        Path to input video
    behavior_dict : dict
        Dictionary mapping behaviors to time intervals
    output_dir : str
        Directory to save output clips
    basefilesuffix : str, optional
        Suffix for output filenames
    """
    for behavior, intervals in behavior_dict.items():
        behavior_dir = os.path.join(output_dir, behavior)
        os.makedirs(behavior_dir, exist_ok=True)

        for i, (start_time, end_time) in enumerate(intervals):
            start_str = utils.format_seconds_to_hhmmss(start_time)
            end_str = utils.format_seconds_to_hhmmss(end_time)

            output_file = os.path.join(
                behavior_dir,
                f"{os.path.splitext(os.path.basename(video_path))[0]}_{i}{basefilesuffix}"
            )

            video_processing.cut_video_clip(
                video_path,
                output_file,
                start_str,
                end_str,
                overwrite=True
            )


def generate_dataset(video_dir, output_file, class_mapping=None):
    """
    Generate a dataset file for video classification.

    Parameters
    ----------
    video_dir : str
        Directory containing video clips
    output_file : str
        Path to output annotation file
    class_mapping : dict, optional
        Dictionary mapping class names to indices
    """
    if class_mapping is None:
        class_mapping = {
            'Feeding': 0,
            'Resting': 1,
            'Grooming': 2,
        }

    video_processing.generate_video_dataset_file(
        video_dir,
        output_file,
        class_mapping
    )


if __name__ == "__main__":
    # Example usage
    video_path = "path/to/your/video.mp4"
    boris_file = "path/to/your/boris_annotations.csv"
    output_dir = "path/to/output/directory"

    # Process BORIS annotations
    behaviors = ['Feeding', 'Resting', 'Grooming']
    behavior_dict = open_boris_csv(boris_file, behaviors, basetime=10)

    # Extract clips for each behavior
    extract_behavior_clips(video_path, behavior_dict, output_dir)

    # Generate dataset file matching the extracted behavior folders
    output_file = os.path.join(output_dir, "dataset.txt")
    class_mapping = {behavior: idx for idx, behavior in enumerate(behaviors)}
    generate_dataset(output_dir, output_file, class_mapping=class_mapping)

    print("Dataset generation complete!") 