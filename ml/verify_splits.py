
from pathlib import Path
import pandas as pd

def verify_splits():
    folder = Path("dataset/metadata")

    split_names = ["train", "validation", "test"]

    total_videos = 0

    for split_name in split_names:
        file_path = folder / f"{split_name}.csv"

        if not file_path.exists():
            raise FileNotFoundError(f"{file_path} not found")

        data = pd.read_csv(file_path)

        real_count = (data["label"] == 0).sum()
        fake_count = (data["label"] == 1).sum()

        print(f"\n{split_name.upper()} SET")
        print(f"Total videos: {len(data)}")
        print(f"Real videos: {real_count}")
        print(f"Fake videos: {fake_count}")

        total_videos += len(data)

    print("\n------------------------")
    print(f"Total videos checked: {total_videos}")

    if total_videos == 106:
        print("Dataset split verification successful!")
    else:
        print("Warning: Expected 106 videos.")

if __name__ == "__main__":
    verify_splits()
