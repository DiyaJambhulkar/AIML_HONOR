"""Unit tests: run with  `python -m pytest -q`  from the project folder."""
import os, sys
import numpy as np, pandas as pd, pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import proptech_audit as pa
from proptech_audit.kernels import (haversine_matrix, haversine_ufunc, rolling_windows,
                                    spatial_lag, gwr_fit)


def test_haversine_known_distance():
    # Nagpur -> Mumbai is roughly 680-690 km
    d = float(pa.haversine_km(21.1458, 79.0882, 19.0760, 72.8777))
    assert 640 < d < 720


def test_matrix_and_ufunc_agree():
    lat, lon = np.array([21.1, 21.2]), np.array([79.0, 79.1])
    m = haversine_matrix(lat, lon, lat, lon)
    u = haversine_ufunc(lat[:, None], lon[:, None], lat[None], lon[None])
    assert np.allclose(m, u) and np.allclose(np.diag(m), 0)


def test_geocode_exception():
    with pytest.raises(pa.GeocodeOutOfBoundsError):
        pa.PropertyListing(1, 1000, 2000, "North", 95.0, 79.0, 1e6)
    with pytest.raises(pa.GeocodeOutOfBoundsError):
        pa.PropertyListing(2, 1000, 2000, "North", 28.6, 77.2, 1e6)


def test_abstract_class_and_factory():
    with pytest.raises(TypeError):
        pa.DataSource("x.csv")
    assert isinstance(pa.source_factory("a.csv"), pa.CsvSource)
    assert isinstance(pa.source_factory("a.json"), pa.JsonSource)
    with pytest.raises(ValueError):
        pa.source_factory("a.xyz")


def test_rolling_windows_zero_copy():
    x = np.arange(10.0)
    w = rolling_windows(x, 3)
    assert w.shape == (8, 3) and np.shares_memory(w, x)


def test_spatial_lag_matches_reference():
    rng = np.random.default_rng(0)
    pts = rng.random((30, 2)) * 0.05 + 21.1
    D = haversine_matrix(pts[:, 0], pts[:, 1], pts[:, 0], pts[:, 1])
    price = rng.random(30) * 1e6
    lag = spatial_lag(D, price, 2.0)
    d = D[0]; m = (d > 0) & (d <= 2.0)
    assert np.isclose(lag[0], np.average(price[m], weights=1 / d[m]))


def test_gwr_huge_bandwidth_equals_ols():
    rng = np.random.default_rng(1)
    X = np.column_stack([np.ones(60), rng.normal(size=60)])
    y = 2 + 3 * X[:, 1] + rng.normal(scale=0.1, size=60)
    D = rng.random((60, 60)) * 5
    b = gwr_fit(X, y, D, 1e6)
    ols, *_ = np.linalg.lstsq(X, y, rcond=None)
    assert np.allclose(b, ols, atol=1e-5)


def test_harmonizer_tolerant_mode(tmp_path):
    data = pa.generate_dataset(n=60, n_schools=5, n_transit=5, seed=1)
    pa.write_raw_sources(data, str(tmp_path))
    h = pa.ListingHarmonizer(str(tmp_path), strict=False).load()
    bad = h.listings.head(1).copy(); bad["property_id"] = 999; bad["lat"] = 95.0
    h.listings = pd.concat([h.listings, bad], ignore_index=True)
    out = h.harmonize()
    assert len(out) == 60 and len(h.rejected) == 1
