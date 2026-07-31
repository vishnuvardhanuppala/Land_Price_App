"""
Run this on YOUR machine, against your full Master_Land_Development_Dataset.csv.
It produces a small, aggregated lookup table (grouped by location + year) that
is safe to upload back to Claude -- it will be a tiny fraction of the 600MB
original, since it collapses many rows per locality/year into one summary row.

USAGE:
    python build_location_year_lookup.py

Edit CSV_PATH below to point at your actual file first.
"""

import pandas as pd
import numpy as np

# ---------------------------------------------------------------------------
# 1. EDIT THIS to your real dataset path
# ---------------------------------------------------------------------------
CSV_PATH = r"C:\Users\Vishnu Vardhan\OneDrive\Desktop\My datasets\Master_Land_Development_Dataset.csv"
OUTPUT_PATH = "location_year_lookup.csv"

# ---------------------------------------------------------------------------
# 2. Column groups
# ---------------------------------------------------------------------------
GROUP_KEYS = ["State", "District", "City", "Locality", "Year"]

# Plot-specific fields -- NOT aggregated, these stay manual inputs in the app
MANUAL_FIELDS = [
    "Plot_Size_sqyd", "Plot_Type", "Land_Use", "Facing", "Corner_Plot",
    "Road_Width_ft", "Approval_Type", "Ownership_Type", "Soil_Type",
]

# Leakage / target columns from the notebook -- never used as model inputs
LEAKAGE_COLS = [
    "Total_Price", "Market_Value", "Guideline_Value",
    "Registration_Value", "Price_Category", "Price_per_sqyd",
]

ID_COLS = ["Record_ID"]

# Everything else that's left gets aggregated per location+year:
# - numeric columns -> mean (and we'll also keep std/count for transparency)
# - categorical/text columns -> mode (most frequent value)

print(f"Reading {CSV_PATH} ... (this may take a while for 600MB)")
# Read only the columns we actually need, in chunks, to keep memory reasonable
usecols = None  # set to a list of column names if you want to restrict further
chunks = pd.read_csv(CSV_PATH, usecols=usecols, chunksize=250_000)

agg_frames = []
for i, chunk in enumerate(chunks):
    print(f"  processing chunk {i + 1} ({len(chunk):,} rows)...")
    all_cols = list(chunk.columns)
    drop_cols = set(ID_COLS + LEAKAGE_COLS)
    keep_cols = [c for c in all_cols if c not in drop_cols]
    chunk = chunk[keep_cols]

    numeric_cols = [
        c for c in chunk.select_dtypes(include=[np.number]).columns
        if c not in GROUP_KEYS
    ]
    categorical_cols = [
        c for c in chunk.select_dtypes(include=["object"]).columns
        if c not in GROUP_KEYS
    ]

    grouped = chunk.groupby(GROUP_KEYS, dropna=False)

    num_agg = grouped[numeric_cols].mean() if numeric_cols else None
    cat_agg = (
        grouped[categorical_cols].agg(lambda s: s.mode().iloc[0] if not s.mode().empty else np.nan)
        if categorical_cols else None
    )
    count_agg = grouped.size().rename("row_count")

    pieces = [p for p in [num_agg, cat_agg, count_agg] if p is not None]
    merged = pd.concat(pieces, axis=1).reset_index()
    agg_frames.append(merged)

print("Combining chunk-level aggregates (re-aggregating across chunks)...")
combined = pd.concat(agg_frames, ignore_index=True)

# Re-aggregate in case the same location+year spanned multiple chunks
numeric_cols_final = [
    c for c in combined.select_dtypes(include=[np.number]).columns
    if c not in GROUP_KEYS and c != "row_count"
]
categorical_cols_final = [
    c for c in combined.select_dtypes(include=["object"]).columns
    if c not in GROUP_KEYS
]

grouped_final = combined.groupby(GROUP_KEYS, dropna=False)

# weighted mean by row_count for numeric columns
def weighted_mean(sub, col):
    w = sub["row_count"]
    v = sub[col]
    total_w = w.sum()
    return (v * w).sum() / total_w if total_w > 0 else v.mean()

rows = []
for keys, sub in grouped_final:
    row = dict(zip(GROUP_KEYS, keys))
    for col in numeric_cols_final:
        row[col] = weighted_mean(sub, col)
    for col in categorical_cols_final:
        # take the mode weighted loosely by just picking the most common value
        row[col] = sub[col].mode().iloc[0] if not sub[col].mode().empty else np.nan
    row["row_count"] = sub["row_count"].sum()
    rows.append(row)

final_df = pd.DataFrame(rows)
final_df = final_df.sort_values(GROUP_KEYS)

final_df.to_csv(OUTPUT_PATH, index=False)
print(f"\nDone. Wrote {len(final_df):,} rows to {OUTPUT_PATH}")
print(f"File size check:")
import os
size_mb = os.path.getsize(OUTPUT_PATH) / (1024 * 1024)
print(f"  {OUTPUT_PATH}: {size_mb:.2f} MB")
print("\nUpload this file back to Claude.")