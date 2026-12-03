
from pathlib import Path
import pandas as pd
import cv2
import numpy as np
from tqdm import tqdm

NUM_FRAMES = 10
IMAGE_SIZE = (224, 224)

def extract_and_preprocess(video_path):
    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video_path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if total_frames <= 0:
        cap.release()
        raise ValueError(f"No frames found: {video_path}")

    frame_indices = np.linspace(
        0, total_frames - 1, NUM_FRAMES, dtype=int
    )

    frames = []

    for frame_index in frame_indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_index))
        success, frame = cap.read()

        if not success:
            cap.release()
            raise ValueError(
                f"Could not read frame {frame_index} from {video_path}"
            )

        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame = cv2.resize(frame, IMAGE_SIZE)
        frame = frame.astype(np.float32) / 255.0

        frames.append(frame)

    cap.release()

    return np.array(frames, dtype=np.float32)


def prepare_split(split_name):
    csv_path = Path("dataset/metadata") / f"{split_name}.csv"
    data = pd.read_csv(csv_path)

    output_folder = Path("dataset/processed")
    output_folder.mkdir(parents=True, exist_ok=True)

    all_frames = []
    all_labels = []
    all_filenames = []

    for _, row in tqdm(
        data.iterrows(),
        total=len(data),
        desc=f"Preparing {split_name}"
    ):
        video_path = Path(row["video_path"])

        frames = extract_and_preprocess(video_path)

        all_frames.append(frames)
        all_labels.append(int(row["label"]))
        all_filenames.append(row["filename"])

    X = np.array(all_frames, dtype=np.float32)
    y = np.array(all_labels, dtype=np.int32)

    np.save(output_folder / f"X_{split_name}.npy", X)
    np.save(output_folder / f"y_{split_name}.npy", y)

    print(f"\n{split_name.upper()} prepared")
    print("Frames shape:", X.shape)
    print("Labels shape:", y.shape)


def main():
    for split_name in ["train", "validation", "test"]:
        prepare_split(split_name)

    print("\nDataset frame preparation completed!")


if __name__ == "__main__":
    main()
