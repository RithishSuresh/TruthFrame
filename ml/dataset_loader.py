
from pathlib import Path
import pandas as pd


def load_video_dataset(dataset_dir="dataset/raw"):

    dataset_dir = Path(dataset_dir)

    real_folder = dataset_dir / "real"
    fake_folder = dataset_dir / "fake"

    if not real_folder.exists():
        raise FileNotFoundError("Real video folder not found")

    if not fake_folder.exists():
        raise FileNotFoundError("Fake video folder not found")

    records = []

    # Label 0 = Real
    for video in real_folder.iterdir():
        if video.is_file() and video.suffix.lower() in [".mp4", ".avi", ".mov", ".mkv"]:
            records.append({
                "filename": video.name,
                "video_path": str(video),
                "label": 0,
                "class_name": "REAL"
            })

    # Label 1 = Fake
    for video in fake_folder.iterdir():
        if video.is_file() and video.suffix.lower() in [".mp4", ".avi", ".mov", ".mkv"]:
            records.append({
                "filename": video.name,
                "video_path": str(video),
                "label": 1,
                "class_name": "FAKE"
            })

    data = pd.DataFrame(records)

    if data.empty:
        raise ValueError("No video files found in the dataset")

    return data


def display_dataset_summary(data):

    print("\nTRUTHFRAME AI - DATASET SUMMARY")

    print("\nTotal videos:", len(data))

    print("\nClass distribution:")
    print(data["class_name"].value_counts())

