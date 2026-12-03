
from pathlib import Path
import pandas as pd
import random


def get_pair_id(filename):
    """
    Match real and fake videos:
    v1.mp4  -> 1
    vs1.mp4 -> 1
    """
    name = Path(filename).stem.lower()

    if name.startswith("vs"):
        return name[2:]

    if name.startswith("v"):
        return name[1:]

    raise ValueError(f"Unexpected filename: {filename}")


def create_splits():
    # Load dataset information
    csv_path = Path("dataset/metadata/dataset.csv")

    if not csv_path.exists():
        raise FileNotFoundError(
            "dataset.csv not found. Run the dataset loader first."
        )

    data = pd.read_csv(csv_path)

    # Generate pair IDs
    data["pair_id"] = data["filename"].apply(get_pair_id)

    # Validate every pair
    for pair_id, group in data.groupby("pair_id"):
        labels = sorted(group["label"].tolist())

        if len(group) != 2 or labels != [0, 1]:
            raise ValueError(f"Invalid video pair: {pair_id}")

    # Check total number of pairs
    pair_ids = sorted(data["pair_id"].unique())

    if len(pair_ids) != 53:
        raise ValueError(
            f"Expected 53 pairs, but found {len(pair_ids)}"
        )

    # Shuffle pairs reproducibly
    random.Random(42).shuffle(pair_ids)

    # Split 53 pairs into 37, 8 and 8
    train_ids = pair_ids[:37]
    val_ids = pair_ids[37:45]
    test_ids = pair_ids[45:]

    splits = {
        "train": train_ids,
        "validation": val_ids,
        "test": test_ids
    }

    # Save split CSV files
    output_folder = Path("dataset/metadata")
    output_folder.mkdir(parents=True, exist_ok=True)

    for split_name, ids in splits.items():
        split_data = data[data["pair_id"].isin(ids)].copy()

        output_path = output_folder / f"{split_name}.csv"
        split_data.to_csv(output_path, index=False)

        print(f"{split_name}: {len(split_data)} videos")

    print("\nAll video pairs kept together.")
    print("Dataset splitting completed!")


if __name__ == "__main__":
    create_splits()
