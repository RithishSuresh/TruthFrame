
from pathlib import Path
import numpy as np

def verify_processed():
    folder = Path("dataset/processed")

    splits = ["train", "validation", "test"]

    for split in splits:
        x_path = folder / f"X_{split}.npy"
        y_path = folder / f"y_{split}.npy"

        if not x_path.exists() or not y_path.exists():
            raise FileNotFoundError(
                f"Missing processed files for {split}"
            )

        X = np.load(x_path, mmap_mode="r")
        y = np.load(y_path, mmap_mode="r")

        print(f"\n{split.upper()}")
        print("Video frames shape:", X.shape)
        print("Labels shape:", y.shape)
        print("Real videos:", int(np.sum(y == 0)))
        print("Fake videos:", int(np.sum(y == 1)))

        assert X.shape[0] == y.shape[0]
        assert X.shape[1:] == (10, 224, 224, 3)
        assert set(np.unique(y)).issubset({0, 1})

    print("\nProcessed dataset verification successful!")

if __name__ == "__main__":
    verify_processed()
