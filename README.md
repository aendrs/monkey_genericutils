# Monkey Generic Utils

A Python package for processing and analyzing macaque behavioral videos, with a focus on video transformation, YOLOv5 detection, cropping/stabilization, and behavioral clip extraction.

## Features

- **Video processing (`video_processing`):** FFmpeg video downscaling/enhancement, time-based clipping and cropping, square padding, and MMAction2 dataset list generation.
- **Macaque detection (`detection`):** Wrapper around YOLOv5 detection with stride-aware label index correction, bounding-box aggregation, and bundled YOLOv5 weights (`macaque` body and `face` models).
- **Video cropping & stabilization (`cropping`):** Coordinate smoothing (`gaussian`, `median`, `uniform`/`mean`), square frame cropping, and optional VidGear stabilization.
- **Behavioral annotations (`annotations`):** Minimal BORIS CSV reader (`read_boris_csv`) supporting single- and multi-player `Source` fields.
- **Utilities (`utils`):** Timestamp conversions, exact-bout or grid-aligned clip interval splitting (`create_clip_cut_table`), ROI coordinate helpers, and rolling filters.

## Installation

Install directly from GitHub:

```bash
pip install git+https://github.com/aendrs/monkey_genericutils.git
```

Or install in editable mode from a local clone:

```bash
git clone https://github.com/aendrs/monkey_genericutils.git
cd monkey_genericutils
pip install -e .
```

### External Requirements

In addition to the Python dependencies in `requirements.txt`:

- **FFmpeg** must be installed and available on your `PATH` for `ffmpeg_video_transformation`, `cut_video_clip`, and `cut_video_clip_crop`.
- **YOLOv5 + PyTorch** (a local clone containing `detect.py`) is required to run `detection.macaquedetector3000`.

## Usage

### Video detection & cropping pipeline

```python
from monkey_genericutils import video_processing, detection, cropping

# 1. Downscale and enhance source video
basedir, videosmall = video_processing.ffmpeg_video_transformation(
    "path/to/video.avi",
    rootdir="path/to/output",
)

# 2. Detect macaques using the bundled YOLOv5 weights ("macaque" or "face")
weights = detection.get_model_weights("macaque")
detection.macaquedetector3000(
    detect_script="path/to/yolov5/detect.py",
    weights=weights,
    stride=3,
    basedir=basedir,
    source_video=videosmall,
)

# 3. Crop and stabilize around detected macaques
cropped = cropping.crop_transformed_video_stabilize(
    basedir=basedir,
    source_video=videosmall,
    stride=3,
    filter_type="gaussian",
    filter_windoworsigma=20,
)
```

### Reading BORIS exports & splitting bouts into clips

```python
from monkey_genericutils import annotations, utils

df = annotations.read_boris_csv(
    "path/to/boris_export.csv",
    behaviors=["Feeding", "Resting", "Grooming"],
    min_duration=1.0,
)

for _, row in df.iterrows():
    segments = utils.create_clip_cut_table(
        row["start"], row["stop"], basetime=10, as_strings=True
    )
    print(row["behavior"], segments)
```

See [processing_examples/](processing_examples/) for additional end-to-end scripts.

## Running Tests

```bash
python -m unittest discover -s tests -v
```

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
