"""Streamlit app: estimate a smartphone's price with the saved model.

Run with:  streamlit run app.py
"""
import math
import warnings
from pathlib import Path

import streamlit as st

from model import inner_pipeline, load_model, predict_price

MODEL_PATH = Path(__file__).parent / "outputs" / "price_model.joblib"
BRAND_NAMES = {"oneplus": "OnePlus", "iqoo": "iQOO", "ikall": "iKall", "other": "Another brand"}
REFRESH = {"Standard or not listed": None, "90 Hz": 90, "120 Hz": 120, "144 Hz": 144}
# Cross-validation mean absolute error by actual price range (rupees)
TYPICAL_ERROR = [(10_000, 1_150), (20_000, 2_260), (40_000, 5_500), (math.inf, 21_350)]
OPTIONAL = {
    "Clock speed": "processor_clock_ghz", "RAM": "ram_gb", "Storage": "storage_gb",
    "Battery": "battery_mah", "Screen size": "display_size_in", "Resolution": "resolution",
    "Rear camera": "rear_camera_mp", "Front camera": "front_camera_mp",
}


@st.cache_resource
def get_model(modified_time):
    """Load once; reload if the model file changes."""
    return load_model(MODEL_PATH)


def number(label, low, high, default, step, help=None):
    return st.number_input(label, min_value=low, max_value=high, value=default,
                           step=step, help=help)


st.set_page_config(page_title="Smartphone price estimator", page_icon="📱")
st.title("Smartphone price estimator")
st.write("Enter a phone's specifications to estimate its price in rupees.")

if not MODEL_PATH.exists():
    st.error(f"No saved model at {MODEL_PATH}. Run `python model.py fit` first.")
    st.stop()
bundle = get_model(MODEL_PATH.stat().st_mtime)
if "display_design" in bundle["input_features"] or "charging_w" in bundle["input_features"]:
    st.error("This app supports the 13 baseline features plus refresh rate. Refit with that setup.")
    st.stop()

# The brands the model learned individually; all others are treated alike
brands = inner_pipeline(bundle["estimator"]).named_steps["rare_brands"].common_brands_

with st.form("phone"):
    left, right = st.columns(2)
    with left:
        brand = st.selectbox("Brand", brands + ["other"],
                             format_func=lambda b: BRAND_NAMES.get(b, b.title()))
        chipset = st.selectbox("Processor family", bundle["processor_brands"])
        clock = number("Clock speed (GHz)", 0.5, 4.5, 2.4, 0.1)
        ram = number("RAM (GB)", 0.5, 24.0, 8.0, 1.0)
        storage = number("Storage (GB)", 4, 1024, 128, 32, "1 TB is 1024 GB")
        battery = number("Battery (mAh)", 1000, 10000, 5000, 100)
    with right:
        size = number("Screen size (inches)", 3.5, 8.0, 6.5, 0.1)
        width = number("Resolution width (px)", 240, 2500, 1080, 1)
        height = number("Resolution height (px)", 320, 4000, 2400, 1)
        refresh = st.selectbox("Refresh rate", list(REFRESH))
        rear = number("Main rear camera (MP)", 0.3, 250.0, 50.0, 1.0)
        front = number("Front camera (MP)", 0.3, 100.0, 16.0, 1.0)

    has_5g = st.checkbox("5G", value=True)
    has_nfc = st.checkbox("NFC")
    fast = st.checkbox("Fast charging", value=True)
    unknown = st.multiselect("Values you don't know", list(OPTIONAL),
                             help="These are filled with typical values instead of your entries.")
    submitted = st.form_submit_button("Estimate price", type="primary")

if submitted:
    features = {
        "brand": brand, "processor_brand": chipset, "processor_clock_ghz": clock,
        "ram_gb": ram, "storage_gb": storage, "battery_mah": battery,
        "display_size_in": size, "display_ppi_approx": math.hypot(width, height) / size,
        "rear_camera_mp": rear, "front_camera_mp": front,
        "has_5g": int(has_5g), "has_nfc": int(has_nfc), "fast_charging_mentioned": int(fast),
    }
    for label in unknown:
        key = OPTIONAL[label]
        if key != "resolution":
            features[key] = None
        if key in ("resolution", "display_size_in"):
            features["display_ppi_approx"] = None
    if "refresh_rate_hz" in bundle["input_features"]:
        features["refresh_rate_hz"] = REFRESH[refresh]

    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", UserWarning)
            price = predict_price(features, bundle)
    except ValueError as error:
        st.error(str(error))
        st.stop()

    if price < 0:
        st.error("The model could not give a sensible price for these specifications.")
        st.stop()

    st.metric("Estimated price", f"₹{price:,.0f}")
    error = next(e for limit, e in TYPICAL_ERROR if price < limit)
    st.info(f"For phones in this price range, estimates were off by about ₹{error:,.0f} "
            "on average in cross-validation. Individual errors can be much larger.")
    for warning in caught:
        if issubclass(warning.category, UserWarning) and "is blank" not in str(warning.message):
            st.warning(str(warning.message))

st.caption("Built from 719 training phones. Test error: ₹7,078 on average across 167 phones. "
           "Prices reflect the dataset, not today's market.")