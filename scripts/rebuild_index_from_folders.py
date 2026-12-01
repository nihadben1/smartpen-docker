#!/usr/bin/env python3
"""
Rebuild dataset/index.csv from the actual CSV files in dataset/normal and dataset/dysgraphia.
This ensures every augmented file is represented in the index.
"""

from __future__ import annotations

from pathlib import Path
import re
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent  # repository root
DATASET_DIR = ROOT_DIR / "dataset"
INDEX_FILE = DATASET_DIR / "index.csv"
CLASS_DIRS = [DATASET_DIR / "normal", DATASET_DIR / "dysgraphia"]
INDEX_COLUMNS = [
    "filename",
    "name",
    "age",
    "sex",
    "text",
    "type",
    "label",
    "hand",
    "hands_tired",
    "pencil_grip",
    "copy_board_trouble",
    "forget_letters",
    "recorded_at",
    "record_duration_sec",
    "notes",
    "samples",
]
AUG_SUFFIX_RE = re.compile(r"_aug\d+$", re.IGNORECASE)

SOURCE_COLUMN_MAP = {
    "filename": ["filename", "Filename"],
    "name": ["name", "Name"],
    "age": ["age", "Age"],
    "sex": ["sex", "Sex"],
    "text": ["text", "Text"],
    "type": ["type", "Type"],
    "label": ["label", "Label"],
    "hand": ["hand", "Hand"],
    "hands_tired": ["hands_tired", "HandsTired"],
    "pencil_grip": ["pencil_grip", "PencilGrip"],
    "copy_board_trouble": ["copy_board_trouble", "CopyBoardTrouble"],
    "forget_letters": ["forget_letters", "ForgetLetters"],
    "recorded_at": ["recorded_at", "RecordedAt"],
    "record_duration_sec": ["record_duration_sec", "RecordDuration_sec", "RecordDuration_Sec"],
    "notes": ["notes", "Notes"],
    "samples": ["samples", "Samples"],
}


def base_filename(filename: str) -> str:
    stem = Path(filename).stem
    stem = AUG_SUFFIX_RE.sub("", stem)
    return f"{stem}.csv"


def main() -> None:
    rows = []
    seen = set()

    print("=" * 72)
    print("REBUILDING index.csv FROM FOLDERS")
    print("=" * 72)

    for class_dir in CLASS_DIRS:
        csv_files = sorted(class_dir.glob("*.csv"))
        print(f"\nScanning {class_dir.name}: {len(csv_files)} files")
        for csv_file in csv_files:
            if csv_file.name in seen:
                continue
            try:
                df = pd.read_csv(csv_file, nrows=1)
                if df.empty:
                    raise ValueError("empty file")
                raw_row = df.iloc[0].to_dict()
                normalized = {str(k).strip().lower(): v for k, v in raw_row.items()}
                row = {"filename": csv_file.name}
                for col in INDEX_COLUMNS[1:]:
                    candidates = SOURCE_COLUMN_MAP.get(col, [col])
                    value = ""
                    for candidate in candidates:
                        key = str(candidate).strip().lower()
                        if key in normalized:
                            value = normalized[key]
                            break
                    row[col] = value

                # Keep the index column order consistent and only the metadata columns.
                rows.append(row)
                seen.add(csv_file.name)
            except Exception as exc:
                print(f"  WARNING: using fallback row for {csv_file.name}: {exc}")
                stem = csv_file.stem
                row = {
                    "filename": csv_file.name,
                    "name": stem.split("_")[0],
                    "age": "",
                    "sex": "",
                    "text": "",
                    "type": "",
                    "label": csv_file.parent.name,
                    "hand": "",
                    "hands_tired": "",
                    "pencil_grip": "",
                    "copy_board_trouble": "",
                    "forget_letters": "",
                    "recorded_at": "",
                    "record_duration_sec": "",
                    "notes": "",
                    "samples": "",
                }
                rows.append(row)
                seen.add(csv_file.name)

    index_df = pd.DataFrame(rows, columns=INDEX_COLUMNS)
    index_df = index_df.sort_values(["label", "name", "filename"], kind="stable").reset_index(drop=True)
    index_df.to_csv(INDEX_FILE, index=False)

    print("\n" + "=" * 72)
    print("DONE")
    print("=" * 72)
    print(f"Rows written: {len(index_df)}")
    print(index_df["label"].value_counts().to_string())
    print(f"Saved to: {INDEX_FILE}")
    print("=" * 72)


if __name__ == "__main__":
    main()
