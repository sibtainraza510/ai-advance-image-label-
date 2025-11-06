##data pilpeline and splitting functions
##NOTE  : its is used to splitting the dataset into multiple sets
##Training set (train) → used to teach your CNN model
#Validation set (val) → used to tune model parameters
#Testing set (test) → used to evaluate final performance

# src/data_utils.py
import os
import random
from pathlib import Path
from shutil import copy2
from sklearn.model_selection import train_test_split

def split_dataset(source_dir, target_dir, train_pct=0.70, val_pct=0.15, test_pct=0.15, seed=42):
    """
    Copies images from source_dir (class subfolders) into target_dir with train/val/test splits.
    Assumes structure: source_dir/class_x/*.jpg
    """
    assert abs(train_pct + val_pct + test_pct - 1.0) < 1e-6
    random.seed(seed)
    source_dir = Path(source_dir)
    target_dir = Path(target_dir)
    for split in ["train","val","test"]:
        (target_dir / split).mkdir(parents=True, exist_ok=True)

    for cls_dir in [d for d in source_dir.iterdir() if d.is_dir()]:
        images = list(cls_dir.glob("*"))
        if len(images) == 0:
            continue
        train_and_rest, test_files = train_test_split(images, test_size=test_pct, random_state=seed)
        relative_rest_pct = val_pct / (train_pct + val_pct)
        train_files, val_files = train_test_split(train_and_rest, test_size=relative_rest_pct, random_state=seed)

        for p in train_files:
            dest = target_dir / "train" / cls_dir.name
            dest.mkdir(parents=True, exist_ok=True)
            copy2(p, dest / p.name)
        for p in val_files:
            dest = target_dir / "val" / cls_dir.name
            dest.mkdir(parents=True, exist_ok=True)
            copy2(p, dest / p.name)
        for p in test_files:
            dest = target_dir / "test" / cls_dir.name
            dest.mkdir(parents=True, exist_ok=True)
            copy2(p, dest / p.name)

if __name__ == "__main__":
    # Example usage for custom dataset
    split_dataset("data/raw_custom", "data/processed", seed=123)
