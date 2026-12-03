"""Part A – OOP, File I/O, Exceptions & Pandas (Unit I)
Assignment 55 – Multi-Modal Real Estate Valuation: Tabular Hedonics + Property Imagery

What this script does
1. Generates synthetic Nagpur property data (listings, tax assessments, image manifest, schools, transit, 32×32 photos) and writes the *raw files* (CSV + JSON).
2. Defines OOP classes PropertyListing, AmenityData, ListingHarmonizer (in the package proptech_audit).
3. Raises the custom exception GeocodeOutOfBoundsError for bad coordinates.
4. Joins listings ↔ tax ↔ image manifest ↔ nearest amenity using pd.merge_asof in a Pandas method chain.
5. Saves the clean master table as CSV and a JSON summary.

Run this file:  python scripts/part_a_oop_pandas.py   (or run everything: python run_all.py)
"""

import os
import sys
os.chdir(os.path.dirname(os.path.abspath(__file__)))   # paths below are relative to scripts/
try:
    sys.stdout.reconfigure(encoding="utf-8")            # safe printing on Windows consoles
except Exception:
    pass
import matplotlib
matplotlib.use("Agg")                                   # save figures to files (no pop-up windows)
import pandas as pd
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 30)

import sys, os, json
sys.path.insert(0, "..")          # use the package from the project folder
import numpy as np, pandas as pd
import proptech_audit as pa

RAW, OUT = "../data/raw", "../data"
os.makedirs(RAW, exist_ok=True)
print("proptech_audit version:", pa.__version__)


# ----------------------------------------------------------------------
print("\n" + "=" * 70 + "\n" + '1. Generate and write the raw source files' + "\n" + "=" * 70)
data = pa.generate_dataset(n=2000, n_schools=60, n_transit=40, seed=42)
pa.write_raw_sources(data, RAW)
np.save(os.path.join(OUT, "images.npy"), data["images"])      # (2000, 32, 32, 3) uint8 'photos'
print(sorted(os.listdir(RAW)))
print("images tensor:", data["images"].shape, data["images"].dtype)
_r = data["listings"].head()
if _r is not None:
    print(_r)


# ----------------------------------------------------------------------
print("\n" + "=" * 70 + "\n" + '2. PropertyListing + custom exception GeocodeOutOfBoundsError' + "\n" + "=" * 70)
from proptech_audit import PropertyListing, GeocodeOutOfBoundsError

good = PropertyListing(1, 1200, 2005, "Central", 21.15, 79.09, 4_500_000)
print("valid listing created:", good.to_dict())

for label, (lat, lon) in {"invalid latitude": (95.0, 79.0),
                          "invalid longitude": (21.1, 200.0),
                          "valid but in Delhi (outside Nagpur)": (28.61, 77.20)}.items():
    try:
        PropertyListing(999, 1000, 2000, "North", lat, lon, 1_000_000)
    except GeocodeOutOfBoundsError as err:
        print(f"[{label}] ->", err)


# ----------------------------------------------------------------------
print("\n" + "=" * 70 + "\n" + '3. ListingHarmonizer: strict mode vs tolerant mode' + "\n" + "=" * 70)
h = pa.ListingHarmonizer(RAW, strict=True).load()
bad = h.listings.head(3).copy()
bad["property_id"] = [9001, 9002, 9003]
bad["lat"] = [95.0, 21.1, 28.61]
bad["lon"] = [79.0, 200.0, 77.2]
h.listings = pd.concat([h.listings, bad], ignore_index=True)

try:
    h.harmonize()                       # strict -> stops at the first bad coordinate
except GeocodeOutOfBoundsError as err:
    print("STRICT mode raised:", err)

h.strict = False                       # tolerant -> drop and report the bad rows
clean = h.harmonize()
print("TOLERANT mode: kept", len(clean), "rows; rejected", len(h.rejected), "rows")
_r = h.rejected[["property_id", "lat", "lon"]]
if _r is not None:
    print(_r)


# ----------------------------------------------------------------------
print("\n" + "=" * 70 + "\n" + '4. Clean harmonised master table (Pandas method chain + merge_asof)' + "\n" + "=" * 70)
h = pa.ListingHarmonizer(RAW, strict=True).load()
master = h.harmonize()
print(master.shape)
_r = master.head()
if _r is not None:
    print(_r)

# Method-chaining demo: query -> assign -> groupby -> agg
summary_by_hood = (master
    .query("sqft > 0")
    .assign(price_lakh=lambda d: d["price"] / 1e5)
    .groupby("neighborhood", as_index=False)
    .agg(n=("property_id", "count"),
         mean_price_lakh=("price_lakh", "mean"),
         mean_sqft=("sqft", "mean"),
         mean_price_per_sqft=("price_per_sqft", "mean"))
    .round(1)
    .sort_values("mean_price_lakh", ascending=False))
_r = summary_by_hood
if _r is not None:
    print(_r)


# ----------------------------------------------------------------------
print("\n" + "=" * 70 + "\n" + '4b. Abstract base class + factory (class hierarchy)' + "\n" + "=" * 70)
from proptech_audit import DataSource, CsvSource, JsonSource, source_factory

try:
    DataSource("x.csv")                 # abstract class cannot be created directly
except TypeError as err:
    print("ABC protection works ->", err)

for fname in ["listings.csv", "image_manifest.json"]:
    src = source_factory(os.path.join(RAW, fname))     # factory picks the subclass from the extension
    print(fname, "->", type(src).__name__, "|", src.describe()["rows"], "rows")

try:
    source_factory("data.xyz")
except ValueError as err:
    print("Factory rejects unknown type ->", err)
print("class hierarchy:", [c.__name__ for c in DataSource.__subclasses__()], "inherit from DataSource (ABC)")


# ----------------------------------------------------------------------
print("\n" + "=" * 70 + "\n" + '4c. Reshape: pivot, melt, stack / unstack' + "\n" + "=" * 70)
wide = master.pivot_table(index="neighborhood", columns="tax_year", values="price", aggfunc="mean").round(0)
print("WIDE (pivot_table): neighbourhood x tax year")
print(wide)

long = wide.reset_index().melt(id_vars="neighborhood", var_name="tax_year", value_name="mean_price")
print("LONG (melt):", long.shape)
print(long.head())

stacked = wide.stack()                      # columns -> inner index level
print("stack -> unstack round trip equal:", stacked.unstack().equals(wide))


# ----------------------------------------------------------------------
print("\n" + "=" * 70 + "\n" + '5. Save outputs (CSV + JSON) and read them back' + "\n" + "=" * 70)
summary = h.save(master, OUT)
print(json.dumps(summary, indent=2)[:600])

back = pd.read_csv(os.path.join(OUT, "master_table.csv"))
with open(os.path.join(OUT, "summary.json"), encoding="utf-8") as fh:
    meta = json.load(fh)
assert back.shape == master.shape and meta["rows"] == len(master)
print("Round-trip check passed:", back.shape)


# ----------------------------------------------------------------------
print("\n" + "=" * 70 + "\n" + 'Part A – what was shown' + "\n" + "=" * 70)
# * OOP classes: dataclass, abstract base class + factory, validation, composition  * custom exception raised and caught
# * file I/O with with open(...), CSV and JSON  * Pandas method chaining (pipe, assign, query, groupby)  * pd.merge_asof spatial join  * relational joins and reshape (pivot_table, melt, stack/unstack)
