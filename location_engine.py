"""
Location-driven auto-fill engine
---------------------------------
Loads the aggregated location_year_lookup.csv (one row per unique
State/District/City/Locality/Year combination, built from the full
600MB training dataset) and uses it to:

  1. Build a State -> District -> City -> [Localities] tree for the
     cascading dropdowns on the form.
  2. Auto-fill the ~70 "condition" fields (distances, infra flags,
     economic indicators, scores, growth-project flags, etc.) for a
     given location + year, so the user only has to type in what
     they'd actually know: location, plot details, and a year.

For a year inside the data's range (2000-2025), the exact historical
row for that locality/year is used. For a year outside that range
(e.g. a future year like 2029), each numeric field is extrapolated
with a simple linear trend fit over that locality's own 2000-2025
history, and each categorical field is carried forward from the most
recent available year. Every auto-filled value is still editable by
the user before they submit a prediction -- this is a starting
estimate, not a hidden input.
"""

import os
from functools import lru_cache

import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
LOOKUP_PATH = os.path.join(BASE_DIR, "data", "location_year_lookup.csv")

LOCATION_COLS = ["State", "District", "City", "Locality"]

# Fields that stay manual on the form -- they describe the specific
# plot being valued, not the surrounding location, so a location/year
# lookup can't meaningfully auto-fill them for a new plot.
MANUAL_FIELDS = {
    "Plot_Size_sqyd",
    "Plot_Type",
    "Land_Use",
    "Facing",
    "Corner_Plot",
    "Road_Width_ft",
    "Approval_Type",
    "Ownership_Type",
    "Soil_Type",
}

_df = None


def _load():
    global _df
    if _df is None:
        df = pd.read_csv(LOOKUP_PATH)
        df = df.drop(columns=[c for c in ("row_count",) if c in df.columns])
        for col in LOCATION_COLS:
            df[col] = df[col].astype(str)
        _df = df
    return _df


def autofill_field_names():
    """All lookup columns that are eligible to be auto-filled (i.e.
    everything except the location keys, Year, and the manual fields)."""
    df = _load()
    return [
        c for c in df.columns
        if c not in LOCATION_COLS and c != "Year" and c not in MANUAL_FIELDS
    ]


@lru_cache(maxsize=1)
def build_location_tree():
    """Nested dict: {state: {district: {city: [locality, ...]}}}"""
    df = _load()
    tree = {}
    combos = df[LOCATION_COLS].drop_duplicates().sort_values(LOCATION_COLS)
    for state, district, city, locality in combos.itertuples(index=False):
        tree.setdefault(state, {}).setdefault(district, {}).setdefault(city, [])
        tree[state][district][city].append(locality)
    return tree


def _locality_subset(state, district, city, locality):
    df = _load()
    mask = (
        (df["State"] == state)
        & (df["District"] == district)
        & (df["City"] == city)
        & (df["Locality"] == locality)
    )
    return df.loc[mask].sort_values("Year")


def get_autofill(state, district, city, locality, year):
    """Returns (values_dict, note) for every auto-fillable field.

    values_dict maps field name -> value (float for numeric fields,
    str for categorical fields). note explains whether this is an
    exact historical match or an extrapolation, so the UI can be
    transparent with the user about which it is.
    """
    subset = _locality_subset(state, district, city, locality)
    if subset.empty:
        return {}, "No historical data found for that location."

    fields = autofill_field_names()
    try:
        year = int(round(float(year)))
    except (TypeError, ValueError):
        year = int(subset["Year"].max())

    exact = subset.loc[subset["Year"] == year]
    if not exact.empty:
        row = exact.iloc[0]
        values = {f: _clean_value(row[f]) for f in fields}
        return values, f"Exact historical data for {locality}, {year}."

    min_year, max_year = int(subset["Year"].min()), int(subset["Year"].max())
    latest_row = subset.iloc[-1]  # most recent year on record
    values = {}
    for f in fields:
        if pd.api.types.is_numeric_dtype(subset[f]):
            values[f] = _extrapolate_numeric(subset, f, year)
        else:
            # Categorical: carry forward the most recent known value.
            values[f] = _clean_value(latest_row[f])

    if year > max_year:
        note = (
            f"Estimated for {year} by projecting {locality}'s "
            f"{min_year}-{max_year} trend forward. Review before predicting."
        )
    else:
        note = (
            f"Estimated for {year} using {locality}'s {min_year}-{max_year} "
            f"trend (no data before {min_year}). Review before predicting."
        )
    return values, note


def _extrapolate_numeric(subset, field, year):
    x = subset["Year"].to_numpy(dtype=float)
    y = subset[field].to_numpy(dtype=float)
    if len(np.unique(x)) < 2 or np.all(np.isnan(y)):
        return _clean_value(subset[field].iloc[-1])
    slope, intercept = np.polyfit(x, y, 1)
    predicted = slope * year + intercept
    # Most of these fields (distances, populations, scores, prices) are
    # naturally non-negative -- clip so a steep downward trend doesn't
    # extrapolate into a nonsensical negative value.
    if predicted < 0:
        predicted = 0.0
    return round(float(predicted), 3)


def _clean_value(v):
    if isinstance(v, (np.floating, np.integer)):
        v = v.item()
    if isinstance(v, float) and np.isnan(v):
        return ""
    return v


def locality_meta(state, district, city, locality):
    """Convenience lat/long/pincode for the chosen locality (from its
    most recent record), used to auto-fill those fields immediately
    when a locality is picked, before a year is even chosen."""
    subset = _locality_subset(state, district, city, locality)
    if subset.empty:
        return {}
    row = subset.iloc[-1]
    meta = {}
    for f in ("Latitude", "Longitude", "Pincode"):
        if f in subset.columns:
            meta[f] = _clean_value(row[f])
    return meta


def data_year_range():
    df = _load()
    return int(df["Year"].min()), int(df["Year"].max())


def field_options(field):
    """Sorted unique observed values for a categorical field, used as
    <datalist> suggestions. Returns [] for numeric fields or unknown
    field names."""
    df = _load()
    if field not in df.columns or pd.api.types.is_numeric_dtype(df[field]):
        return []
    return sorted(v for v in df[field].dropna().unique().tolist() if v and v != "nan")
