"""Synthetic Nagpur real-estate data generator + Haversine helper.

Everything uses a fixed seed so results are reproducible.
Raw sources produced (as in the assignment text):
    listings  (property attributes + price)
    tax       (tax assessments)
    manifest  (image manifest)  + images tensor (n, 32, 32, 3) uint8
    schools, transit (spatial amenities)
"""
import numpy as np
import pandas as pd

EARTH_R_KM = 6371.0088
# service area = Nagpur city bounding box
LAT_MIN, LAT_MAX = 21.05, 21.25
LON_MIN, LON_MAX = 78.98, 79.20


def haversine_km(lat1, lon1, lat2, lon2):
    """Vectorised Haversine distance in km. Works with NumPy broadcasting."""
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = (np.sin((lat2 - lat1) / 2) ** 2
         + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2)
    return 2 * EARTH_R_KM * np.arcsin(np.sqrt(a))


def _neighbourhood(lat, lon):
    clat, clon = (LAT_MIN + LAT_MAX) / 2, (LON_MIN + LON_MAX) / 2
    d = haversine_km(lat, lon, clat, clon)
    dlat, dlon = lat - clat, lon - clon
    name = np.where(np.abs(dlat) * 1.1 > np.abs(dlon),
                    np.where(dlat > 0, "North", "South"),
                    np.where(dlon > 0, "East", "West"))
    return np.where(d < 3.5, "Central", name)


def generate_dataset(n=2000, n_schools=60, n_transit=40, seed=42):
    """Return a dict with listings, tax, manifest, schools, transit, images."""
    rng = np.random.default_rng(seed)
    schools = pd.DataFrame({
        "school_id": np.arange(n_schools),
        "lat": rng.uniform(LAT_MIN, LAT_MAX, n_schools),
        "lon": rng.uniform(LON_MIN, LON_MAX, n_schools)})
    transit = pd.DataFrame({
        "station_id": np.arange(n_transit),
        "lat": rng.uniform(LAT_MIN, LAT_MAX, n_transit),
        "lon": rng.uniform(LON_MIN, LON_MAX, n_transit)})

    lat = rng.uniform(LAT_MIN, LAT_MAX, n)
    lon = rng.uniform(LON_MIN, LON_MAX, n)
    sqft = rng.integers(500, 4000, n)
    year = rng.integers(1950, 2023, n)
    hood = _neighbourhood(lat, lon)

    d_school = haversine_km(lat[:, None], lon[:, None],
                            schools.lat.values[None], schools.lon.values[None]).min(1)
    d_transit = haversine_km(lat[:, None], lon[:, None],
                             transit.lat.values[None], transit.lon.values[None]).min(1)
    curb = rng.normal(0, 1, n)          # hidden "curb appeal": visible only in the image

    hood_rate = {"Central": 0.30, "North": 0.10, "South": 0.0, "East": 0.05, "West": 0.08}
    hood_slope = {"Central": 1.2, "North": 1.0, "South": 0.85, "East": 0.9, "West": 1.0}
    base = np.log(sqft / 1000.0) * np.array([hood_slope[h] for h in hood]) * 0.8
    age_eff = (0.35 * np.exp(-((year - 2018) / 25.0) ** 2)
               + 0.10 * np.exp(-((year - 1960) / 8.0) ** 2))
    log_price = (14.2 + base + np.array([hood_rate[h] for h in hood]) + age_eff
                 - 0.04 * d_school - 0.05 * d_transit + 0.12 * curb
                 + rng.normal(0, 0.06 + 0.00004 * sqft, n))   # noise grows with size
    price = np.exp(log_price).round(-3)

    pid = np.arange(1, n + 1)
    listings = pd.DataFrame({"property_id": pid, "sqft": sqft, "year_built": year,
                             "neighborhood": hood, "lat": lat, "lon": lon, "price": price})
    tax = pd.DataFrame({"property_id": pid,
                        "assessed_value": (price * rng.uniform(0.75, 0.95, n)).round(-3),
                        "tax_year": rng.choice([2022, 2023, 2024], n)})
    # tiny 32x32 RGB "photos": brightness encodes the hidden curb appeal
    base_img = rng.uniform(0.25, 0.55, (n, 32, 32, 3))
    shift = (0.10 * curb)[:, None, None, None]
    images = (np.clip(base_img + shift, 0, 1) * 255).astype(np.uint8)
    manifest = pd.DataFrame({"property_id": pid, "image_idx": np.arange(n),
                             "image_file": [f"img_{i:05d}.png" for i in pid],
                             "height": 32, "width": 32, "channels": 3})
    return {"listings": listings, "tax": tax, "manifest": manifest,
            "schools": schools, "transit": transit, "images": images}
