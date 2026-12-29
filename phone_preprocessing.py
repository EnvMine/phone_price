import pandas as pd
import numpy as np
import re

df = pd.read_csv("data.csv")
df = df.drop(columns=["Unnamed: 0"], errors="ignore").copy()

def extract_number(series, pattern):
    return pd.to_numeric(
        series.astype("string").str.extract(pattern, expand=False),
        errors="coerce"
    )

# 1. Price: remove currency signs, commas and other non-digit characters.
df["price"] = pd.to_numeric(
    df["price"].astype("string").str.replace(r"[^\d]", "", regex=True),
    errors="coerce"
).astype("Int64")

# 2. SIM and connectivity.
sim = df["sim"].fillna("").astype(str)
df["sim_count"] = np.select(
    [sim.str.contains(r"\bTriple Sim\b", case=False).to_numpy(),
     sim.str.contains(r"\bDual Sim\b", case=False).to_numpy(),
     sim.str.contains(r"\bSingle Sim\b", case=False).to_numpy()],
    [3, 2, 1], default=np.nan
)
for col, pattern in {
    "has_3g": r"\b3G\b", "has_4g": r"\b4G\b", "has_5g": r"\b5G\b",
    "has_volte": r"\bVoLTE\b", "has_wifi": r"\bWi-?Fi\b",
    "has_nfc": r"\bNFC\b", "has_ir_blaster": r"\bIR Blaster\b",
    "has_hdmi": r"\bHDMI\b"
}.items():
    df[col] = sim.str.contains(pattern, case=False, regex=True).astype("int8")

# 3. Processor.
proc = df["processor"].fillna("").astype(str)
df["processor_brand"] = np.select(
    [proc.str.contains("Snapdragon", case=False),
     proc.str.contains("Dimensity", case=False),
     proc.str.contains(r"\bHelio\b", case=False),
     proc.str.contains(r"\bExynos\b", case=False),
     proc.str.contains(r"Bionic|\bA\d{2}\b", case=False),
     proc.str.contains(r"\bKirin\b", case=False),
     proc.str.contains(r"\bUnisoc\b|\bSpreadtrum\b", case=False)],
    ["Snapdragon", "MediaTek Dimensity", "MediaTek Helio", "Samsung Exynos",
     "Apple", "HiSilicon Kirin", "Unisoc"], default="Other/Unknown"
)
df["processor_cores"] = np.select(
    [proc.str.contains(r"\bOcta Core\b", case=False),
     proc.str.contains(r"\bHexa Core\b", case=False),
     proc.str.contains(r"\bQuad Core\b", case=False),
     proc.str.contains(r"\bDual Core\b", case=False)],
    [8, 6, 4, 2], default=np.nan
)
df["processor_clock_ghz"] = extract_number(
    proc, r"(\d+(?:\.\d+)?)\s*\?*\s*GHz"
)

# 4. RAM and internal storage. Convert MB to GB when needed.
memory = df["memory"].fillna("").astype(str)
def capacity_gb(text, pattern):
    match = re.search(pattern, text, flags=re.I)
    if not match:
        return np.nan
    value, unit = float(match.group(1)), match.group(2).upper()
    return value if unit == "GB" else value / 1024

df["ram_gb"] = memory.apply(
    lambda x: capacity_gb(x, r"(\d+(?:\.\d+)?)\s*\?*\s*(GB|MB)\s*RAM")
)
df["storage_gb"] = memory.apply(
    lambda x: capacity_gb(x, r"(\d+(?:\.\d+)?)\s*\?*\s*(GB|MB)\s*inbuilt")
)

# 5. Battery and charging.
battery = df["baterry"].fillna("").astype(str)
df["battery_mah"] = extract_number(
    battery, r"(\d+(?:\.\d+)?)\s*\?*\s*mAh"
)
df["charging_w"] = extract_number(battery, r"(\d+(?:\.\d+)?)\s*W")
df["fast_charging_mentioned"] = battery.str.contains(
    "Fast Charging", case=False
).astype("int8")

# 6. Display.
display = df["display"].fillna("").astype(str)
df["display_size_in"] = extract_number(display, r"(\d+(?:\.\d+)?)\s*inches?")
df["resolution_width"] = extract_number(
    display, r"(\d+)\s*\?*\s*x\s*\?*\s*\d+\s*\?*px"
)
df["resolution_height"] = extract_number(
    display, r"\d+\s*\?*\s*x\s*\?*\s*(\d+)\s*\?*px"
)
df["refresh_rate_hz"] = extract_number(display, r"(\d+)\s*Hz")
df["display_ppi_approx"] = (
    np.sqrt(df["resolution_width"].astype(float)**2 +
            df["resolution_height"].astype(float)**2)
    / df["display_size_in"]
)
df["display_design"] = np.select(
    [display.str.contains("Punch Hole", case=False),
     display.str.contains("Water Drop Notch", case=False),
     display.str.contains("Small Notch", case=False),
     display.str.contains("Large Notch", case=False)],
    ["Punch Hole", "Water Drop Notch", "Small Notch", "Large Notch"],
    default="Not specified"
)

# 7. Camera: rear and front camera values are parsed separately.
camera = df["camara"].fillna("").astype(str)
df["rear_camera_mp"] = extract_number(
    camera, r"(\d+(?:\.\d+)?)\s*\?*\s*MP(?:(?!Front).)*Rear"
)
df["front_camera_mp"] = extract_number(
    camera, r"(\d+(?:\.\d+)?)\s*\?*\s*MP\s*Front"
)
df["rear_camera_count"] = np.select(
    [camera.str.contains(r"\bQuad Rear\b", case=False),
     camera.str.contains(r"\bTriple Rear\b", case=False),
     camera.str.contains(r"\bDual Rear\b", case=False),
     camera.str.contains(r"\bSingle Rear\b|\bRear Camera\b", case=False),
     camera.str.contains("No Rear Camera", case=False)],
    [4, 3, 2, 1, 0], default=np.nan
)
rear_mp = df["rear_camera_mp"].astype(float).to_numpy()
df["camera_mp_category"] = np.select(
    [np.isnan(rear_mp), rear_mp >= 100, rear_mp >= 48, rear_mp >= 12],
    ["Unknown", "High MP", "Mid MP", "Basic MP"], default="Low MP"
)

# 8. OS information. Non-OS text stays Unknown/Other.
version = df["version"].fillna("").astype(str)
df["os_family"] = np.select(
    [version.str.contains(r"\bAndroid\b", case=False),
     version.str.contains(r"\biOS\b", case=False)],
    ["Android", "iOS"], default="Unknown/Other"
)
df["os_version"] = pd.to_numeric(
    version.str.extract(r"(?:Android|iOS)\s*v?\s*(\d+(?:\.\d+)?)", expand=False),
    errors="coerce"
)

# 9. Project-defined categories; these are not official quality ratings.
df["price_category"] = pd.cut(
    df["price"].astype(float), [-np.inf, 10000, 20000, 40000, np.inf],
    labels=["Budget", "Mid-range", "Upper-mid", "Premium"]
).astype("string")
df["ram_category"] = pd.cut(
    df["ram_gb"], [-np.inf, 4, 6, 12, np.inf],
    labels=["Basic", "Standard", "High", "Very high"]
).astype("string")
df["storage_category"] = pd.cut(
    df["storage_gb"], [-np.inf, 64, 128, 256, np.inf],
    labels=["Basic", "Standard", "High", "Very high"]
).astype("string")
df["battery_category"] = pd.cut(
    df["battery_mah"], [-np.inf, 3000, 4500, np.inf],
    labels=["Low capacity", "Standard capacity", "Large capacity"]
).astype("string")
df["display_size_category"] = pd.cut(
    df["display_size_in"], [-np.inf, 5.5, 6.4, np.inf],
    labels=["Compact", "Medium", "Large"]
).astype("string")
refresh = df["refresh_rate_hz"].astype(float).to_numpy()
df["refresh_rate_category"] = np.select(
    [np.isnan(refresh), refresh <= 60, refresh <= 90, refresh > 90],
    ["Unknown", "Standard", "Smooth", "High refresh"], default="Unknown"
)

df.to_csv("phone_data_engineered.csv", index=False)
print("Saved phone_data_engineered.csv")
print("Shape:", df.shape)
print(df.head())
print("\\nMissing values in engineered columns:")
print(df.isna().sum().sort_values(ascending=False).head(15))
