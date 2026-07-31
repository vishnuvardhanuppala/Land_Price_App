"""
Smart Land Price Prediction System
-----------------------------------
Flask web app that loads a trained CatBoost regression model and serves
an auto-generated prediction form. The model itself (model.feature_names_
and model.get_cat_feature_indices()) is the single source of truth for
which fields appear on the form, their order, and whether they are
treated as categorical (text) or numeric inputs. Nothing about the
feature set is hardcoded here.
"""

import os
import re
import traceback
from collections import OrderedDict

import pandas as pd
from flask import Flask, jsonify, render_template, request
from catboost import CatBoostRegressor

import location_engine

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model", "land_price_prediction_model.cbm")

RECORD_ID_FIELD = "Record_ID"          # identifier -> excluded from the form
PLOT_SIZE_FIELD = "Plot_Size_sqyd"     # used to compute total land cost
YEAR_FIELD = "Year"                    # drives the location auto-fill lookup
LOCATION_FIELDS = {"State", "District", "City", "Locality"}  # cascading selects
MANUAL_FIELDS = location_engine.MANUAL_FIELDS  # plot-specific, never auto-filled

app = Flask(__name__)

# ---------------------------------------------------------------------------
# Load model at startup
# ---------------------------------------------------------------------------
model = CatBoostRegressor()
model.load_model(MODEL_PATH)

FEATURE_NAMES = list(model.feature_names_)
CAT_FEATURE_INDICES = set(model.get_cat_feature_indices())

# Model performance stats shown in the UI footer (as supplied for this trained model)
MODEL_METRICS = {
    "MAE": 233138.40,
    "MSE": 296498210534.85,
    "RMSE": 544516.49,
    "R2": 0.8357,
}


def is_categorical(index: int) -> bool:
    return index in CAT_FEATURE_INDICES


# ---------------------------------------------------------------------------
# Dynamic form-field grouping (purely cosmetic — based on generic keyword
# heuristics applied to whatever feature names the model reports, so it
# never depends on a hardcoded feature list). Anything that doesn't match
# a heuristic falls into "Other Details".
# ---------------------------------------------------------------------------
GROUP_ORDER = [
    "Location & Identification",
    "Plot & Land Details",
    "Proximity & Distances",
    "Infrastructure & Utilities",
    "Development & Growth Projects",
    "Economic Indicators",
    "Scores & Indices",
    "Value & Time",
    "Other Details",
]

GROUP_KEYWORDS = OrderedDict([
    ("Proximity & Distances", ["distance_to"]),
    ("Location & Identification", [
        "city", "district", "state", "locality", "pincode", "latitude", "longitude",
    ]),
    ("Plot & Land Details", [
        "plot_size", "plot_type", "land_use", "facing", "corner_plot", "soil_type",
        "ownership_type", "approval_type", "road_width",
    ]),
    ("Infrastructure & Utilities", [
        "water_supply", "electricity", "drainage", "internet", "5g", "road_quality",
        "road_expansion", "flyover", "metro", "railway_expansion", "airport_expansion",
        "highway_project",
    ]),
    ("Development & Growth Projects", [
        "residential_development", "commercial_development", "government_housing",
        "smart_city", "sez", "it_park", "industrial_park", "logistics_park",
        "upcoming_projects", "nearby_projects", "building_permits",
    ]),
    ("Economic Indicators", [
        "repo_rate", "inflation", "gdp", "average_income", "employment_rate",
        "migration", "population", "cement_price", "steel_price",
        "construction_cost", "investment_cr",
    ]),
    ("Scores & Indices", [
        "score", "index", "sentiment", "demand", "builder_activity", "vacancy_rate",
    ]),
    ("Value & Time", ["base_land_value", "annual_appreciation", "year"]),
])


def group_for(feature_name: str) -> str:
    # Compare whole words only (via regex word boundaries) so that e.g.
    # "city" doesn't accidentally match inside "Electricity", and "state"
    # doesn't match inside "RealEstate_Demand".
    name_words = feature_name.lower().replace("_", " ")
    for group, keywords in GROUP_KEYWORDS.items():
        for kw in keywords:
            kw_phrase = kw.replace("_", " ")
            if re.search(r"\b" + re.escape(kw_phrase) + r"\b", name_words):
                return group
    return "Other Details"


def build_form_schema():
    """Returns an OrderedDict: group_name -> list of field dicts, built
    entirely from model.feature_names_ / model.get_cat_feature_indices().
    Record_ID is excluded since it's an identifier, not a predictor input.
    """
    groups = OrderedDict((g, []) for g in GROUP_ORDER)
    for idx, fname in enumerate(FEATURE_NAMES):
        if fname == RECORD_ID_FIELD:
            continue
        if fname in LOCATION_FIELDS:
            role = "location"
        elif fname == YEAR_FIELD:
            role = "year"
        elif fname in MANUAL_FIELDS:
            role = "manual"
        else:
            role = "autofill"
        field = {
            "name": fname,
            "label": fname.replace("_", " "),
            "is_categorical": is_categorical(idx),
            "input_type": "text" if is_categorical(idx) else "number",
            "role": role,
        }
        groups[group_for(fname)].append(field)

    # Drop empty groups, preserve overall order
    return OrderedDict((g, fields) for g, fields in groups.items() if fields)


FORM_SCHEMA = build_form_schema()

# Suggested values (datalist options) for every categorical field, drawn
# from the location_year_lookup.csv's observed values. Purely a UX aid --
# the inputs stay free text, matching the model's flexible text features.
FIELD_OPTIONS = {
    field["name"]: location_engine.field_options(field["name"])
    for fields in FORM_SCHEMA.values()
    for field in fields
    if field["is_categorical"]
}


# ---------------------------------------------------------------------------
# Currency formatting (Indian numbering system, e.g. ₹12,34,567.89)
# ---------------------------------------------------------------------------
def format_inr(amount: float) -> str:
    amount = float(amount)
    negative = amount < 0
    amount = abs(amount)
    whole, _, frac = f"{amount:.2f}".partition(".")

    if len(whole) > 3:
        last3 = whole[-3:]
        rest = whole[:-3]
        chunks = []
        while len(rest) > 2:
            chunks.insert(0, rest[-2:])
            rest = rest[:-2]
        if rest:
            chunks.insert(0, rest)
        whole = ",".join(chunks) + "," + last3

    formatted = f"₹{whole}.{frac}"
    return f"-{formatted}" if negative else formatted


app.jinja_env.filters["inr"] = format_inr


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
@app.route("/", methods=["GET"])
def index():
    return render_template(
        "index.html",
        form_schema=FORM_SCHEMA,
        metrics=MODEL_METRICS,
        field_options=FIELD_OPTIONS,
        result=None,
        errors=None,
        submitted_values={},
    )


@app.route("/predict", methods=["POST"])
def predict():
    submitted_values = request.form.to_dict()
    errors = []
    row = OrderedDict()

    for idx, fname in enumerate(FEATURE_NAMES):
        if fname == RECORD_ID_FIELD:
            # Not on the form — fill with a neutral placeholder so the
            # DataFrame still matches model.feature_names_ exactly.
            row[fname] = "0" if is_categorical(idx) else 0
            continue

        raw_value = request.form.get(fname, "").strip()

        if is_categorical(idx):
            # Model's categorical vocabulary is lowercase (training data
            # was normalized with .str.strip().str.lower()) -- match it
            # here regardless of whether the value was typed, chosen
            # from a dropdown, or auto-filled from the lookup table.
            row[fname] = raw_value.lower() if raw_value != "" else "unknown"
        else:
            if raw_value == "":
                errors.append(f'"{fname.replace("_", " ")}" is required.')
                row[fname] = 0.0
                continue
            try:
                row[fname] = float(raw_value)
            except ValueError:
                errors.append(f'"{fname.replace("_", " ")}" must be a number.')
                row[fname] = 0.0

    if errors:
        return render_template(
            "index.html",
            form_schema=FORM_SCHEMA,
            metrics=MODEL_METRICS,
        field_options=FIELD_OPTIONS,
            result=None,
            errors=errors,
            submitted_values=submitted_values,
        )

    try:
        input_df = pd.DataFrame([row], columns=FEATURE_NAMES)
        predicted_price_per_sqyd = float(model.predict(input_df)[0])
        plot_size = float(row.get(PLOT_SIZE_FIELD, 0.0))
        total_cost = predicted_price_per_sqyd * plot_size

        result = {
            "price_per_sqyd": predicted_price_per_sqyd,
            "plot_size": plot_size,
            "total_cost": total_cost,
            "year": row.get(YEAR_FIELD),
        }
    except Exception as exc:  # keep the app resilient, surface a clean message
        traceback.print_exc()
        errors = [f"Prediction failed: {exc}"]
        result = None

    return render_template(
        "index.html",
        form_schema=FORM_SCHEMA,
        metrics=MODEL_METRICS,
        field_options=FIELD_OPTIONS,
        result=result,
        errors=errors,
        submitted_values=submitted_values,
    )


@app.route("/api/locations", methods=["GET"])
def api_locations():
    """Nested State -> District -> City -> [Locality] tree for the
    cascading location dropdowns."""
    return jsonify(location_engine.build_location_tree())


@app.route("/api/locality-meta", methods=["GET"])
def api_locality_meta():
    """Latitude/Longitude/Pincode for a chosen locality, so those fields
    can be filled in as soon as a locality is picked (before a year is
    even chosen)."""
    args = request.args
    meta = location_engine.locality_meta(
        args.get("state", ""), args.get("district", ""),
        args.get("city", ""), args.get("locality", ""),
    )
    return jsonify(meta)


@app.route("/api/autofill", methods=["GET"])
def api_autofill():
    """Auto-filled values for every non-manual field, for a given
    location + year. Uses exact historical data when the year is in
    range, or a linear-trend extrapolation from that locality's own
    history when it isn't (e.g. a future year)."""
    args = request.args
    state, district, city, locality = (
        args.get("state", ""), args.get("district", ""),
        args.get("city", ""), args.get("locality", ""),
    )
    year = args.get("year", "")
    if not all([state, district, city, locality, year]):
        return jsonify({"values": {}, "note": "Choose a full location and a year first."})
    values, note = location_engine.get_autofill(state, district, city, locality, year)
    return jsonify({"values": values, "note": note})


@app.route("/health", methods=["GET"])
def health():
    return {
        "status": "ok",
        "model_loaded": model is not None,
        "model_path": MODEL_PATH,
        "num_features": len(FEATURE_NAMES),
        "num_categorical_features": len(CAT_FEATURE_INDICES),
    }


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
