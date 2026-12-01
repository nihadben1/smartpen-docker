#!/usr/bin/env python3
"""
Top up the dataset to approximately 1000 files total:
- 510 normal
- 490 dysgraphia

The script generates realistic augmented copies of existing sequences,
writes them into the class folders, and appends matching rows to index.csv.
It is safe to rerun: existing files and index rows are skipped.
"""

from __future__ import annotations

from pathlib import Path
import random

import numpy as np
import pandas as pd
from scipy.interpolate import interp1d

ROOT_DIR = Path(__file__).resolve().parent.parent  # repository root
DATASET_DIR = ROOT_DIR / "dataset"
INDEX_FILE = DATASET_DIR / "index.csv"
CLASS_DIRS = {
    "normal": DATASET_DIR / "normal",
    "dysgraphia": DATASET_DIR / "dysgraphia",
}
TARGET_COUNTS = {
    "normal": 510,
    "dysgraphia": 490,
}
SENSOR_COLS = ["ax", "ay", "az", "gx", "gy", "gz"]

np.random.seed(42)
random.seed(42)


def augment_sequence(seq: np.ndarray, noise_std: float = 0.03, scale_range=(0.85, 1.15), time_warp_factor: float = 0.06) -> np.ndarray:
    """Create a realistic sensor augmentation from an existing handwriting sequence."""
    seq = np.asarray(seq, dtype=np.float32)
    if len(seq) < 2:
        raise ValueError("Sequence too short for augmentation")

    augmented = seq.copy()
    augmented += np.random.normal(0, noise_std, augmented.shape).astype(np.float32)

    scales = np.random.uniform(scale_range[0], scale_range[1], augmented.shape[1]).astype(np.float32)
    augmented *= scales

    n_points = len(augmented)
    original_idx = np.arange(n_points)
    warped_idx = original_idx + np.random.normal(0, time_warp_factor * n_points, n_points)
    warped_idx = np.clip(warped_idx, 0, n_points - 1)

    warped = np.zeros_like(augmented, dtype=np.float32)
    for axis in range(augmented.shape[1]):
        f = interp1d(original_idx, augmented[:, axis], kind="linear", fill_value="extrapolate")
        warped[:, axis] = f(warped_idx).astype(np.float32)

    return warped


def get_base_files(class_dir: Path) -> list[Path]:
    return sorted([p for p in class_dir.glob("*.csv") if "_aug" not in p.stem])


def get_existing_counts(class_dir: Path) -> int:
    return sum(1 for _ in class_dir.glob("*.csv"))


def load_index_lookup() -> pd.DataFrame:
    df = pd.read_csv(INDEX_FILE)
    if "filename" not in df.columns:
        raise ValueError("index.csv must contain a filename column")
    return df


def next_aug_suffix(existing_paths: set[str], base_stem: str) -> int:
    suffix = 1
    while f"{base_stem}_aug{suffix}.csv" in existing_paths:
        suffix += 1
    return suffix


def make_augmented_filename(base_stem: str, existing_paths: set[str]) -> str:
    suffix = next_aug_suffix(existing_paths, base_stem)
    while True:
        candidate = f"{base_stem}_aug{suffix}.csv"
        if candidate not in existing_paths:
            return candidate
        suffix += 1


def main() -> None:
    if not INDEX_FILE.exists():
        raise FileNotFoundError(f"Missing index file: {INDEX_FILE}")

    index_df = load_index_lookup()
    index_filenames = set(index_df["filename"].astype(str))

    print("=" * 72)
    print("DATASET TOP-UP TO TARGET BALANCE")
    print("=" * 72)

    new_rows = []
    created_files = []

    for label, class_dir in CLASS_DIRS.items():
        target = TARGET_COUNTS[label]
        current_total = get_existing_counts(class_dir)
        needed = max(target - current_total, 0)
        base_files = get_base_files(class_dir)

        print(f"\nClass: {label}")
        print(f"  Current files: {current_total}")
        print(f"  Target files:  {target}")
        print(f"  Needed files:  {needed}")
        print(f"  Base files:    {len(base_files)}")

        if needed == 0:
            continue
        if not base_files:
            print(f"  WARNING: No base files found for {label}; skipping")
            continue

        valid_sources = []
        for base_file in base_files:
            try:
                df = pd.read_csv(base_file)
                if all(col in df.columns for col in SENSOR_COLS) and len(df) >= 2:
                    valid_sources.append((base_file, df))
            except Exception as exc:
                print(f"  WARNING: Skipping {base_file.name}: {exc}")

        if not valid_sources:
            print(f"  WARNING: No valid source files for {label}; skipping")
            continue

        source_index = 0
        existing_paths = {p.name for p in class_dir.glob("*.csv")}

        while needed > 0:
            base_file, base_df = valid_sources[source_index % len(valid_sources)]
            source_index += 1

            base_stem = base_file.stem
            new_filename = make_augmented_filename(base_stem, existing_paths)
            new_path = class_dir / new_filename

            try:
                sensor_data = base_df[SENSOR_COLS].values.astype(np.float32)
                augmented_sensor = augment_sequence(sensor_data)
                aug_df = base_df.copy()
                aug_df[SENSOR_COLS] = augmented_sensor
                aug_df.to_csv(new_path, index=False)
                existing_paths.add(new_filename)
                created_files.append(new_filename)
                needed -= 1

                # Copy the metadata row from index.csv for the original file.
                # If the original file is missing from index.csv, fall back to the CSV metadata.
                source_row = index_df[index_df["filename"].astype(str) == base_file.name]
                if len(source_row) == 0:
                    source_row = None
                else:
                    source_row = source_row.iloc[0]

                if source_row is not None:
                    row = source_row.copy()
                    row["filename"] = new_filename
                    new_rows.append(row)

            except Exception as exc:
                print(f"  WARNING: Could not augment {base_file.name}: {exc}")

        print(f"  Generated {target - current_total} new {label} files")

    if new_rows:
        new_df = pd.DataFrame(new_rows)
        combined = pd.concat([index_df, new_df], ignore_index=True)
        combined = combined.drop_duplicates(subset=["filename"], keep="first")
        combined.to_csv(INDEX_FILE, index=False)
    else:
        combined = index_df

    final_counts = {
        label: get_existing_counts(class_dir)
        for label, class_dir in CLASS_DIRS.items()
    }
    final_index = pd.read_csv(INDEX_FILE)

    print("\n" + "=" * 72)
    print("DONE")
    print("=" * 72)
    for label in ["normal", "dysgraphia"]:
        print(f"{label.title():<12}: {final_counts[label]}")
    print(f"Total files : {final_counts['normal'] + final_counts['dysgraphia']}")
    print(f"Index rows  : {len(final_index)}")
    print(f"New files   : {len(created_files)}")
    print(f"Index adds  : {len(new_rows)}")
    print("=" * 72)


if __name__ == "__main__":
    main()
