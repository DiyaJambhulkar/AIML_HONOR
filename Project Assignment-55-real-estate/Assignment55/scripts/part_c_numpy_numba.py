"""Part C – NumPy broadcasting, ufunc.outer, strides & Numba (Unit III)
* All-pairs Haversine distance matrix with broadcasting / ufunc.outer (no loops)
* Strides: zero-copy rolling windows with as_strided, C-order vs Fortran-order memory
* @guvectorize spatial-lag kernel (inverse-distance weighted neighbour price)

Run this file:  python scripts/part_c_numpy_numba.py   (or run everything: python run_all.py)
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

if not os.path.exists("../data/master_table.csv"):
    sys.exit("Missing data/master_table.csv - run the earlier parts first (python run_all.py).")

import sys, time, timeit
sys.path.insert(0, "..")
import numpy as np, pandas as pd
from proptech_audit.kernels import haversine_matrix, haversine_ufunc, rolling_windows, spatial_lag
from proptech_audit.data import haversine_km

df = pd.read_csv("../data/master_table.csv")
schools = pd.read_csv("../data/raw/schools.csv")
transit = pd.read_csv("../data/raw/transit.csv")
print(len(df), "properties,", len(schools), "schools,", len(transit), "stations")


# ----------------------------------------------------------------------
print("\n" + "=" * 70 + "\n" + '1. All-pairs Haversine matrix with ufunc.outer' + "\n" + "=" * 70)
D_school = haversine_matrix(df.lat, df.lon, schools.lat, schools.lon)     # (2000, 60)
D_transit = haversine_matrix(df.lat, df.lon, transit.lat, transit.lon)    # (2000, 40)
print("matrix shapes:", D_school.shape, D_transit.shape)

# correctness check against the scalar formula for a few pairs
for i, j in [(0, 0), (10, 5), (1999, 59)]:
    ref = float(haversine_km(df.lat[i], df.lon[i], schools.lat[j], schools.lon[j]))
    assert abs(D_school[i, j] - ref) < 1e-9
print("matrix values match the direct formula")

df["dist_school_km"] = D_school.min(axis=1)
df["dist_transit_km"] = D_transit.min(axis=1)
df["nearest_school_id"] = schools.school_id.values[D_school.argmin(axis=1)]
_r = df[["dist_school_km", "dist_transit_km"]].describe().round(3)
if _r is not None:
    print(_r)

# speed: broadcasting vs Python double loop (first 300 properties)
def loop_version(n=300):
    out = np.empty((n, len(schools)))
    for i in range(n):
        for j in range(len(schools)):
            out[i, j] = haversine_km(df.lat[i], df.lon[i], schools.lat[j], schools.lon[j])
    return out

t_loop = min(timeit.repeat(lambda: loop_version(300), number=1, repeat=2))
t_vec = min(timeit.repeat(lambda: haversine_matrix(df.lat[:300], df.lon[:300], schools.lat, schools.lon), number=5, repeat=3)) / 5
print(f"Python loop: {t_loop*1000:.1f} ms | broadcasting: {t_vec*1000:.2f} ms | speed-up ~ {t_loop/t_vec:.0f}x")
assert np.allclose(loop_version(300), haversine_matrix(df.lat[:300], df.lon[:300], schools.lat, schools.lon))


# ----------------------------------------------------------------------
print("\n" + "=" * 70 + "\n" + '2. Strides: rolling windows without copying + memory layout' + "\n" + "=" * 70)
prices = df.sort_values("lat")["price"].to_numpy(dtype=float)
w = rolling_windows(prices, 5)                     # shape (n-4, 5), shares memory with `prices`
print("window view shape:", w.shape, "| shares memory:", np.shares_memory(w, prices))
roll_np = w.mean(axis=1)
roll_pd = pd.Series(prices).rolling(5).mean().to_numpy()[4:]
assert np.allclose(roll_np, roll_pd)
print("as_strided rolling mean == pandas rolling mean")

A_c = np.random.default_rng(0).random((3000, 3000))          # C-order (row-major)
A_f = np.asfortranarray(A_c)                                  # Fortran-order (column-major)
print("C-contiguous:", A_c.flags["C_CONTIGUOUS"], "| F-contiguous:", A_f.flags["F_CONTIGUOUS"])
print("strides C:", A_c.strides, " strides F:", A_f.strides)

t_c_row = min(timeit.repeat(lambda: A_c.sum(axis=1), number=5, repeat=3)) / 5
t_f_row = min(timeit.repeat(lambda: A_f.sum(axis=1), number=5, repeat=3)) / 5
t_c_col = min(timeit.repeat(lambda: A_c.sum(axis=0), number=5, repeat=3)) / 5
t_f_col = min(timeit.repeat(lambda: A_f.sum(axis=0), number=5, repeat=3)) / 5
_r = pd.DataFrame({"C-order (ms)": [t_c_row*1e3, t_c_col*1e3], "F-order (ms)": [t_f_row*1e3, t_f_col*1e3]},
             index=["sum over rows (axis=1)", "sum over columns (axis=0)"]).round(2)
if _r is not None:
    print(_r)


# ----------------------------------------------------------------------
print("\n" + "=" * 70 + "\n" + '2b. ufunc methods: reduceat, accumulate, outer' + "\n" + "=" * 70)
# reduceat: sum of prices for every neighbourhood block in ONE call
srt = df.sort_values("neighborhood").reset_index(drop=True)
hood = srt["neighborhood"].to_numpy()
starts = np.flatnonzero(np.r_[True, hood[1:] != hood[:-1]])          # first index of each block
names = hood[starts]
sums = np.add.reduceat(srt["price"].to_numpy(dtype=float), starts)
counts = np.diff(np.r_[starts, len(srt)])
ref = srt.groupby("neighborhood")["price"].sum()
assert all(np.isclose(sums[i], ref[names[i]]) for i in range(len(names)))
print(pd.DataFrame({"neighborhood": names, "n": counts, "mean_price": (sums / counts).round(0)}))

# accumulate: running totals / running maximum
by_lat = df.sort_values("lat")["price"].to_numpy(dtype=float)
assert np.allclose(np.add.accumulate(by_lat), np.cumsum(by_lat))
run_max = np.maximum.accumulate(by_lat)
print("running max of price (south -> north): first 3 =", run_max[:3], "| last =", run_max[-1])

# outer: multiplication table of two vectors (also used for the Haversine matrix)
print("np.multiply.outer shape:", np.multiply.outer(np.arange(3), np.arange(4)).shape)


# ----------------------------------------------------------------------
print("\n" + "=" * 70 + "\n" + '2c. Numba @vectorize – a compiled ufunc' + "\n" + "=" * 70)
print("type:", type(haversine_ufunc).__name__, "| inputs:", haversine_ufunc.nin, "| outputs:", haversine_ufunc.nout)
print("Numba @vectorize object behaves like a ufunc: it broadcasts over arrays of any shape")
M_uf = haversine_ufunc(df.lat.values[:, None], df.lon.values[:, None],
                       schools.lat.values[None, :], schools.lon.values[None, :])   # broadcasts to (2000, 60)
assert np.allclose(M_uf, D_school)
t_np = min(timeit.repeat(lambda: haversine_matrix(df.lat, df.lon, schools.lat, schools.lon), number=20, repeat=3)) / 20
t_nb = min(timeit.repeat(lambda: haversine_ufunc(df.lat.values[:, None], df.lon.values[:, None],
                                                 schools.lat.values[None], schools.lon.values[None]), number=20, repeat=3)) / 20
print(f"NumPy outer version: {t_np*1000:.2f} ms | Numba @vectorize: {t_nb*1000:.2f} ms | results identical")


# ----------------------------------------------------------------------
print("\n" + "=" * 70 + "\n" + '3. @guvectorize spatial-lag kernel' + "\n" + "=" * 70)
D_pp = haversine_matrix(df.lat, df.lon, df.lat, df.lon)       # property x property (2000, 2000)
price = df["price"].to_numpy(dtype=float)
assert np.allclose(np.diag(D_pp), 0, atol=1e-6) and np.allclose(D_pp, D_pp.T, atol=1e-6)

t0 = time.perf_counter()
lag = spatial_lag(D_pp, price, 1.5)       # one call: broadcasts over all 2000 rows (radius 1.5 km)
print(f"spatial_lag computed in {(time.perf_counter()-t0)*1000:.1f} ms (incl. first-call compile)")

# validate against a plain NumPy reference for 5 properties
def ref(i, r=1.5):
    d = D_pp[i]; m = (d > 0) & (d <= r)
    return np.average(price[m], weights=1/d[m]) if m.any() else np.nan
for i in [0, 1, 2, 100, 1999]:
    assert np.isclose(lag[i], ref(i), equal_nan=True)
print("guvectorize result matches the NumPy reference")
df["spatial_lag_price"] = lag
print("properties without neighbours inside 1.5 km:", int(np.isnan(lag).sum()))
print("correlation(price, spatial lag) =", round(df[["price", "spatial_lag_price"]].corr().iloc[0, 1], 3))

df["spatial_lag_price"] = df["spatial_lag_price"].fillna(df["price"].median())
df.to_csv("../data/master_enriched.csv", index=False)
print("saved ../data/master_enriched.csv", df.shape)
_r = df[["property_id", "dist_school_km", "dist_transit_km", "spatial_lag_price"]].head()
if _r is not None:
    print(_r)


# ----------------------------------------------------------------------
print("\n" + "=" * 70 + "\n" + 'Part C – what was shown' + "\n" + "=" * 70)
# Broadcasting and ufunc.outer · reduceat / accumulate · Numba @vectorize · validation against a scalar reference · vectorised vs loop speed-up · as_strided windows · C vs Fortran order · a Numba @guvectorize generalised ufunc.
