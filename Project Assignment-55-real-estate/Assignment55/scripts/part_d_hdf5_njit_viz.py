"""Part D – HDF5, np.memmap, @njit GWR & Visualization (Unit IV)
* Store the tabular data (NumPy structured array) and the image tensor in one HDF5 file with h5py
* Out-of-core access to the images with np.memmap
* A @njit Geographically Weighted Regression (GWR) kernel
* Maps and plots with Matplotlib / Seaborn: residual map, local-coefficient map, jointplot

Run this file:  python scripts/part_d_hdf5_njit_viz.py   (or run everything: python run_all.py)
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

if not os.path.exists("../data/master_enriched.csv"):
    sys.exit("Missing data/master_enriched.csv - run the earlier parts first (python run_all.py).")

import sys, os, time
sys.path.insert(0, "..")
import numpy as np, pandas as pd, h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from proptech_audit.kernels import haversine_matrix, gwr_fit

df = pd.read_csv("../data/master_enriched.csv")
images = np.load("../data/images.npy")
os.makedirs("../figures", exist_ok=True)
print(df.shape, images.shape)


# ----------------------------------------------------------------------
print("\n" + "=" * 70 + "\n" + '1. HDF5 with a structured dtype' + "\n" + "=" * 70)
rec_dtype = np.dtype([("property_id", "i4"), ("sqft", "i4"), ("year_built", "i2"),
                      ("neighborhood", "S8"), ("lat", "f8"), ("lon", "f8"), ("price", "f8"),
                      ("dist_school_km", "f4"), ("dist_transit_km", "f4")])
rec = np.empty(len(df), dtype=rec_dtype)
for name in rec_dtype.names:
    rec[name] = df[name].astype("S8").to_numpy() if name == "neighborhood" else df[name].to_numpy()

h5_path = "../data/proptech.h5"
with h5py.File(h5_path, "w") as f:
    g_tab = f.create_group("tabular")
    g_tab.create_dataset("properties", data=rec, compression="gzip")
    g_img = f.create_group("images")
    g_img.create_dataset("photos", data=images, chunks=(100, 32, 32, 3), compression="gzip")
    g_img.create_dataset("mean_rgb", data=images.mean(axis=(1, 2)).astype("f4"))
    f.attrs["project"] = "Assignment 55 - Real Estate Valuation"
    f.attrs["n_properties"] = len(df)
    g_tab["properties"].attrs["currency"] = "INR"

print("file size: %.1f MB" % (os.path.getsize(h5_path) / 1e6))
with h5py.File(h5_path, "r") as f:
    f.visit(print)
    back = f["tabular/properties"][:]
    photo_42 = f["images/photos"][42]            # reads only ONE chunk from disk
    print("attrs:", dict(f.attrs))
assert np.array_equal(back["price"], rec["price"]) and np.array_equal(photo_42, images[42])
print("HDF5 round-trip verified. First row:", back[0])


# ----------------------------------------------------------------------
print("\n" + "=" * 70 + "\n" + '2. np.memmap – read images without loading everything into RAM' + "\n" + "=" * 70)
mm_path = "../data/images.mmap"
mm = np.memmap(mm_path, dtype="uint8", mode="w+", shape=images.shape)
mm[:] = images
mm.flush(); del mm

mm = np.memmap(mm_path, dtype="uint8", mode="r", shape=images.shape)
print("mean brightness of images 0-99 (read lazily):", round(float(mm[:100].mean()), 2))
assert np.array_equal(mm[7], images[7])
print("memmap verified; file size = %.1f MB" % (os.path.getsize(mm_path) / 1e6))
del mm


# ----------------------------------------------------------------------
print("\n" + "=" * 70 + "\n" + '3. Geographically Weighted Regression with @njit' + "\n" + "=" * 70)
D = haversine_matrix(df.lat, df.lon, df.lat, df.lon)
y = np.log(df["price"].to_numpy())
sq = (df["sqft"] - df["sqft"].mean()) / df["sqft"].std()
ag = (df["age"] - df["age"].mean()) / df["age"].std()
X = np.column_stack([np.ones(len(df)), sq, ag]).astype(float)

# global OLS baseline
beta_ols, *_ = np.linalg.lstsq(X, y, rcond=None)
res_ols = y - X @ beta_ols

import numba
from numba import njit
t0 = time.perf_counter(); betas = gwr_fit(X, y, D, 3.0); t_first = time.perf_counter() - t0
t0 = time.perf_counter(); betas = gwr_fit(X, y, D, 3.0); t_second = time.perf_counter() - t0
print(f"GWR is @njit(parallel=True) on {numba.get_num_threads()} thread(s)")
print(f"first call (incl. JIT compile): {t_first:.2f}s | second call: {t_second:.3f}s")

gwr_serial = njit(gwr_fit.py_func)                  # same code, compiled WITHOUT parallel=True
gwr_serial(X, y, D, 3.0)                            # warm-up (compile)
t0 = time.perf_counter(); b_serial = gwr_serial(X, y, D, 3.0); t_ser = time.perf_counter() - t0
t0 = time.perf_counter(); b_par = gwr_fit(X, y, D, 3.0); t_par = time.perf_counter() - t0
assert np.allclose(b_serial, b_par)
print(f"serial: {t_ser:.3f}s | parallel: {t_par:.3f}s | same result (speed-up depends on CPU cores)")

res_gwr = y - (X * betas).sum(axis=1)
r2 = lambda r: 1 - (r ** 2).sum() / ((y - y.mean()) ** 2).sum()
print(f"Global OLS : R2 = {r2(res_ols):.4f}, RMSE = {np.sqrt((res_ols**2).mean()):.4f}")
print(f"GWR (3 km) : R2 = {r2(res_gwr):.4f}, RMSE = {np.sqrt((res_gwr**2).mean()):.4f}")
print("local sqft coefficient: min %.3f, mean %.3f, max %.3f" % (betas[:, 1].min(), betas[:, 1].mean(), betas[:, 1].max()))
assert np.isfinite(betas).all()

# sanity check: with a huge bandwidth GWR must equal global OLS
b_big = gwr_fit(X, y, D, 1e6)
print("max |GWR(huge bandwidth) - OLS| =", float(np.abs(b_big - beta_ols).max()))
assert np.allclose(b_big, beta_ols, atol=1e-5)


# ----------------------------------------------------------------------
print("\n" + "=" * 70 + "\n" + '4. Visualisations' + "\n" + "=" * 70)
fig, ax = plt.subplots(1, 3, figsize=(17, 4.6))
lim = float(np.percentile(np.abs(res_ols), 98))
for a, r, t in [(ax[0], res_ols, "Global OLS residuals"), (ax[1], res_gwr, "GWR residuals")]:
    s = a.scatter(df.lon, df.lat, c=r, cmap="coolwarm", vmin=-lim, vmax=lim, s=9)
    a.set(title=t, xlabel="longitude", ylabel="latitude"); plt.colorbar(s, ax=a)
s = ax[2].scatter(df.lon, df.lat, c=betas[:, 1], cmap="viridis", s=9)
ax[2].set(title="GWR local coefficient of sqft", xlabel="longitude", ylabel="latitude"); plt.colorbar(s, ax=ax[2])
plt.tight_layout(); plt.savefig("../figures/partD_residual_and_coef_maps.png", dpi=120); plt.close("all")

from scipy import stats
fig, ax = plt.subplots(2, 2, figsize=(11, 8))
fitted_gwr = (X * betas).sum(axis=1)
ax[0, 0].hist([res_ols, res_gwr], bins=40, label=["OLS", "GWR"], color=["tab:blue", "tab:orange"])
ax[0, 0].set(title="Residual distribution", xlabel="residual"); ax[0, 0].legend()
stats.probplot(res_gwr, dist="norm", plot=ax[0, 1]); ax[0, 1].set_title("Q-Q plot of GWR residuals")
ax[1, 0].scatter(y, fitted_gwr, s=6, alpha=.4); ax[1, 0].plot([y.min(), y.max()], [y.min(), y.max()], "r")
ax[1, 0].set(title="Actual vs GWR predicted (log price)", xlabel="actual", ylabel="predicted")
ax[1, 1].scatter(fitted_gwr, res_gwr, s=6, alpha=.4); ax[1, 1].axhline(0, color="r")
ax[1, 1].set(title="GWR residuals vs fitted", xlabel="fitted", ylabel="residual")
plt.tight_layout(); plt.savefig("../figures/partD_multipanel_diagnostics.png", dpi=120); plt.close("all")

g = sns.jointplot(data=df, x="sqft", y="price", hue="neighborhood", height=6, alpha=.5, s=14)
g.figure.suptitle("Price vs size by neighbourhood", y=1.02)
g.savefig("../figures/partD_jointplot_sqft_price.png", dpi=120)
plt.close("all")

plt.figure(figsize=(6, 4))
sns.boxplot(data=df, x="neighborhood", y=df["price"] / 1e5,
            order=df.groupby("neighborhood")["price"].median().sort_values().index)
plt.ylabel("price (lakh INR)"); plt.title("Price distribution by neighbourhood")
plt.tight_layout(); plt.savefig("../figures/partD_price_by_neighborhood.png", dpi=120); plt.close("all")


# ----------------------------------------------------------------------
print("\n" + "=" * 70 + "\n" + 'Part D – what was shown' + "\n" + "=" * 70)
# HDF5 groups, datasets, structured dtype, chunking, compression and attributes · np.memmap · @njit(parallel=True) GWR validated against OLS and serial run · 2×2 multi-panel diagnostic plot · residual map, coefficient map, jointplot and boxplot.
