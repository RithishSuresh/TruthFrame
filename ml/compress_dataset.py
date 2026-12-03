
from pathlib import Path
import numpy as np

def compress_split(split):
    folder = Path("dataset/processed")

    input_path = folder / f"X_{split}.npy"
    output_path = folder / f"X_{split}_uint8.npy"

    X = np.load(input_path, mmap_mode="r")

    compressed = np.lib.format.open_memmap(
        output_path,
        mode="w+",
        dtype=np.uint8,
        shape=X.shape
    )

    for i in range(X.shape[0]):
        compressed[i] = np.clip(
            X[i] * 255, 0, 255
        ).round().astype(np.uint8)

    del compressed

    print(f"{split}: compression completed")
    print("Shape:", X.shape)


def main():
    for split in ["train", "validation", "test"]:
        compress_split(split)

    print("\nAll arrays compressed successfully!")


if __name__ == "__main__":
    main()
