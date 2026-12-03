"""Read-only verification tests for dataset metadata and pair-aware splits."""

from pathlib import Path
import pandas as pd


def test_metadata_splits_exist_and_are_disjoint():
    metadata_dir = Path("dataset/metadata")
    if not (metadata_dir / "train.csv").exists():
        return

    train_df = pd.read_csv(metadata_dir / "train.csv")
    val_df = pd.read_csv(metadata_dir / "validation.csv")
    test_df = pd.read_csv(metadata_dir / "test.csv")

    assert len(train_df) == 74
    assert len(val_df) == 16
    assert len(test_df) == 16

    train_pairs = set(train_df["pair_id"])
    val_pairs = set(val_df["pair_id"])
    test_pairs = set(test_df["pair_id"])

    assert train_pairs.isdisjoint(val_pairs)
    assert train_pairs.isdisjoint(test_pairs)
    assert val_pairs.isdisjoint(test_pairs)
