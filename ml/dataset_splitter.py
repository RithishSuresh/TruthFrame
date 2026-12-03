
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit


def split_dataset(data, random_state=42):

    if len(data) < 3:
        raise ValueError("Not enough videos to split")

    if not {"label", "group_id"}.issubset(data.columns):
        raise ValueError("Missing label or group_id column")

    if data["group_id"].isna().any():
        raise ValueError("Some videos have missing group IDs")

    groups = data["group_id"]

    if groups.nunique() < 3:
        raise ValueError("At least 3 independent groups are required")

    # First split: 70% training, 30% temporary
    splitter_one = GroupShuffleSplit(
        n_splits=1,
        test_size=0.30,
        random_state=random_state
    )

    train_idx, temp_idx = next(
        splitter_one.split(data, data["label"], groups)
    )

    train_data = data.iloc[train_idx].copy()
    temp_data = data.iloc[temp_idx].copy()

    # Second split: 15% validation, 15% testing
    splitter_two = GroupShuffleSplit(
        n_splits=1,
        test_size=0.50,
        random_state=random_state
    )

    val_idx, test_idx = next(
        splitter_two.split(
            temp_data,
            temp_data["label"],
            temp_data["group_id"]
        )
    )

    val_data = temp_data.iloc[val_idx].copy()
    test_data = temp_data.iloc[test_idx].copy()

    # Check for group leakage
    train_groups = set(train_data["group_id"])
    val_groups = set(val_data["group_id"])
    test_groups = set(test_data["group_id"])

    assert train_groups.isdisjoint(val_groups)
    assert train_groups.isdisjoint(test_groups)
    assert val_groups.isdisjoint(test_groups)

    return train_data, val_data, test_data


def show_split_summary(train, validation, test):

    for name, data in [
        ("Training", train),
        ("Validation", validation),
        ("Testing", test)
    ]:
        print(f"\n{name} videos: {len(data)}")
        print(data["label"].value_counts().sort_index())
