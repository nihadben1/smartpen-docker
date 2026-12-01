#!/usr/bin/env python
"""Validate leakage fix - check all critical cells for syntax errors."""

import json
import sys

notebook_path = r'ml-classifier\cnn_model.ipynb'

try:
    with open(notebook_path, 'r', encoding='utf-8') as f:
        nb = json.load(f)
except Exception as e:
    print(f"ERROR reading notebook: {e}")
    sys.exit(1)

# Find cells by position and content
critical_cells = {
    "Cell 5 (Windowing)": "GroupShuffleSplit",
    "Cell 6 (Data Split)": "subjects_train_windows",
    "Cell 7 (Leakage)": "Train/val overlap",
    "Cell 13 (CV)": "GroupKFold"
}

found = {k: False for k in critical_cells}

for cell in nb.get('cells', []):
    if cell['cell_type'] != 'code':
        continue
    
    source_text = ''.join(cell.get('source', []))
    
    for label, marker in critical_cells.items():
        if marker in source_text and not found[label]:
            found[label] = True
            # Try to compile
            try:
                compile(source_text, '<cell>', 'exec')
                print(f"✓ {label}: Found & valid syntax")
            except SyntaxError as e:
                print(f"✗ {label}: SYNTAX ERROR - {e}")
                sys.exit(1)

print("\nAll critical cells validated:")
for label, validated in found.items():
    status = "✓ Found" if validated else "⚠ Not found"
    print(f"  {status}: {label}")

if not all(found.values()):
    print("\nWARNING: Some cells not found. Check notebook structure.")
    sys.exit(1)

print("\n✓ All syntax checks passed!")
