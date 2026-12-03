from setuptools import setup, find_packages

with open("README.md", encoding="utf-8") as fh:
    long_description = fh.read()

setup(
    name="monkey_genericutils",
    version="0.1.0",
    packages=find_packages(exclude=("tests", "tests.*", "old_files", "processing_examples")),
    package_data={
        "monkey_genericutils": [
            "yolov5_model_files/train/*/weights/*.pt",
            "yolov5_model_files/train/*/*.yaml",
        ],
    },
    install_requires=[
        "opencv-python>=4.5.0",
        "numpy>=1.19.0",
        "scipy>=1.6.0",
        "pandas>=1.2.0",
        "vidgear>=0.1.9",
        "progressbar2>=3.53.0",
    ],
    author="Andres Mendez",
    description="A package for processing and analyzing monkey behavioral videos",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/aendrs/monkey_genericutils",
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
    ],
    python_requires=">=3.7",
)
