"""OOP property-listing harmonizer (Unit I).

Combines  tax assessments + spatial amenities + image manifest  into one table.
"""
import json
import os
from dataclasses import dataclass, asdict

import numpy as np
import pandas as pd

from .data import LAT_MIN, LAT_MAX, LON_MIN, LON_MAX, haversine_km
from .exceptions import GeocodeOutOfBoundsError, SchemaError
from .sources import source_factory

REQUIRED_COLS = ["property_id", "sqft", "year_built", "neighborhood", "lat", "lon", "price"]
DEFAULT_BOUNDS = (LAT_MIN, LAT_MAX, LON_MIN, LON_MAX)


@dataclass
class PropertyListing:
    """One property. Validates its coordinates when created."""
    property_id: int
    sqft: int
    year_built: int
    neighborhood: str
    lat: float
    lon: float
    price: float

    def __post_init__(self):
        self.validate()

    def validate(self, bounds=DEFAULT_BOUNDS):
        if not (-90 <= self.lat <= 90 and -180 <= self.lon <= 180):
            raise GeocodeOutOfBoundsError(self.property_id, self.lat, self.lon,
                                          "not a valid latitude/longitude")
        la0, la1, lo0, lo1 = bounds
        if not (la0 <= self.lat <= la1 and lo0 <= self.lon <= lo1):
            raise GeocodeOutOfBoundsError(self.property_id, self.lat, self.lon,
                                          "outside the Nagpur service area")
        return True

    def to_dict(self):
        return asdict(self)


class AmenityData:
    """Schools and transit stations; attaches the nearest one with pd.merge_asof."""

    def __init__(self, schools: pd.DataFrame, transit: pd.DataFrame):
        self.schools, self.transit = schools, transit

    @staticmethod
    def _asof_nearest(listings, amen, id_col, prefix):
        right = (amen.sort_values("lat")[[id_col, "lat", "lon"]]
                 .rename(columns={id_col: f"{prefix}_id", "lon": f"{prefix}_lon"})
                 .assign(**{f"{prefix}_lat": lambda d: d["lat"]}))
        out = pd.merge_asof(listings.sort_values("lat"), right, on="lat",
                            direction="nearest")
        out[f"{prefix}_dist_asof_km"] = haversine_km(
            out["lat"].values, out["lon"].values,
            out[f"{prefix}_lat"].values, out[f"{prefix}_lon"].values)
        return out

    def attach_nearest(self, listings: pd.DataFrame) -> pd.DataFrame:
        """Spatial join (coarse: nearest by latitude). Exact distances come in Part C."""
        step = self._asof_nearest(listings, self.schools, "school_id", "school")
        return self._asof_nearest(step, self.transit, "station_id", "transit")


class ListingHarmonizer:
    """Loads the raw files, validates coordinates and builds the clean master table."""

    def __init__(self, raw_dir, bounds=DEFAULT_BOUNDS, strict=True):
        self.raw_dir, self.bounds, self.strict = raw_dir, bounds, strict
        self.rejected = pd.DataFrame()

    # ---------- file I/O ----------
    def load(self):
        p = lambda f: os.path.join(self.raw_dir, f)
        self.listings = source_factory(p("listings.csv")).load()
        self.tax = source_factory(p("tax_assessments.csv")).load()
        self.manifest = source_factory(p("image_manifest.json")).load()
        self.amenities = AmenityData(source_factory(p("schools.csv")).load(),
                                     source_factory(p("transit.csv")).load())
        return self

    # ---------- validation ----------
    def _check_schema(self, df):
        missing = [c for c in REQUIRED_COLS if c not in df.columns]
        if missing:
            raise SchemaError(f"missing columns: {missing}")
        return df

    def _validate_coords(self, df):
        la0, la1, lo0, lo1 = self.bounds
        bad = ~(df["lat"].between(la0, la1) & df["lon"].between(lo0, lo1))
        if bad.any():
            first = df[bad].iloc[0]
            if self.strict:
                raise GeocodeOutOfBoundsError(first["property_id"], first["lat"], first["lon"])
            self.rejected = df[bad]
        return df[~bad]

    # ---------- main pipeline ----------
    def harmonize(self, ref_year=2024):
        return (self.listings
                .pipe(self._check_schema)
                .pipe(self._validate_coords)
                .merge(self.tax, on="property_id", how="left")
                .merge(self.manifest[["property_id", "image_idx", "image_file"]],
                       on="property_id", how="left")
                .assign(price_per_sqft=lambda d: d["price"] / d["sqft"],
                        age=lambda d: ref_year - d["year_built"],
                        assessed_ratio=lambda d: d["assessed_value"] / d["price"])
                .pipe(self.amenities.attach_nearest)
                .sort_values("property_id")
                .reset_index(drop=True))

    def save(self, df, out_dir):
        os.makedirs(out_dir, exist_ok=True)
        df.to_csv(os.path.join(out_dir, "master_table.csv"), index=False)
        summary = {"rows": int(len(df)), "columns": list(df.columns),
                   "rejected_rows": int(len(self.rejected)),
                   "mean_price": float(df["price"].mean())}
        with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as fh:
            json.dump(summary, fh, indent=2)
        return summary


def write_raw_sources(data: dict, raw_dir: str):
    """Write the generated raw sources to disk (CSV + JSON)."""
    os.makedirs(raw_dir, exist_ok=True)
    data["listings"].to_csv(os.path.join(raw_dir, "listings.csv"), index=False)
    data["tax"].to_csv(os.path.join(raw_dir, "tax_assessments.csv"), index=False)
    data["schools"].to_csv(os.path.join(raw_dir, "schools.csv"), index=False)
    data["transit"].to_csv(os.path.join(raw_dir, "transit.csv"), index=False)
    with open(os.path.join(raw_dir, "image_manifest.json"), "w", encoding="utf-8") as fh:
        json.dump(data["manifest"].to_dict(orient="records"), fh)
