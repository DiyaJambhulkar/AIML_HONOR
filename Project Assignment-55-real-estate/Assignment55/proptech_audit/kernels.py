"""NumPy + Numba kernels (Unit III & IV)."""
import numpy as np
from numba import guvectorize, njit, vectorize, prange, float64
from numpy.lib.stride_tricks import as_strided

from .data import EARTH_R_KM


# ---------- Unit III: broadcasting / ufunc.outer ----------
def haversine_matrix(lat1, lon1, lat2, lon2):
    """All-pairs Haversine matrix (len(lat1) x len(lat2)) in km.

    Uses ufunc.outer (np.subtract.outer) - no Python loops.
    """
    lat1, lon1, lat2, lon2 = (np.radians(np.asarray(x, dtype=float))
                              for x in (lat1, lon1, lat2, lon2))
    dlat = np.subtract.outer(lat2, lat1).T          # shape (n1, n2)
    dlon = np.subtract.outer(lon2, lon1).T
    a = (np.sin(dlat / 2) ** 2
         + np.multiply.outer(np.cos(lat1), np.cos(lat2)) * np.sin(dlon / 2) ** 2)
    return 2 * EARTH_R_KM * np.arcsin(np.sqrt(a))


def rolling_windows(x, window):
    """Zero-copy rolling windows using as_strided (shape: n-window+1, window)."""
    x = np.ascontiguousarray(x)
    shape = (x.shape[0] - window + 1, window)
    return as_strided(x, shape=shape, strides=(x.strides[0], x.strides[0]), writeable=False)


@guvectorize([(float64[:], float64[:], float64, float64[:])],
             "(n),(n),()->()", nopython=True)
def spatial_lag(dist_row, price, radius, out):
    """Inverse-distance weighted mean price of neighbours within `radius` km.

    Generalised ufunc: for every row of a distance matrix it returns one number.
    The property itself (distance 0) is skipped.
    """
    num = 0.0
    den = 0.0
    for j in range(dist_row.shape[0]):
        d = dist_row[j]
        if d > 0.0 and d <= radius:
            w = 1.0 / d
            num += w * price[j]
            den += w
    out[0] = num / den if den > 0.0 else np.nan


@vectorize([float64(float64, float64, float64, float64)], nopython=True)
def haversine_ufunc(lat1, lon1, lat2, lon2):
    """Numba @vectorize: a real NumPy ufunc (scalar Haversine, km) that broadcasts."""
    p = np.pi / 180.0
    a = (np.sin((lat2 - lat1) * p / 2.0) ** 2
         + np.cos(lat1 * p) * np.cos(lat2 * p) * np.sin((lon2 - lon1) * p / 2.0) ** 2)
    return 2.0 * EARTH_R_KM * np.arcsin(np.sqrt(a))


# ---------- Unit IV: @njit Geographically Weighted Regression ----------
@njit(parallel=True, cache=False)
def gwr_fit(X, y, dist, bandwidth):
    """Geographically Weighted Regression.

    For every location i a weighted least-squares is solved with gaussian
    weights w_j = exp(-(d_ij / bandwidth)^2).
    X: (n, k) design matrix (include a column of ones), y: (n,), dist: (n, n) km.
    Returns coefficient matrix (n, k).
    """
    n, k = X.shape
    betas = np.zeros((n, k))
    for i in prange(n):                # parallel over locations
        A = np.zeros((k, k))
        b = np.zeros(k)
        for j in range(n):
            w = np.exp(-(dist[i, j] / bandwidth) ** 2)
            if w < 1e-6:
                continue
            for p in range(k):
                b[p] += w * X[j, p] * y[j]
                for q in range(k):
                    A[p, q] += w * X[j, p] * X[j, q]
        for p in range(k):
            A[p, p] += 1e-8            # tiny ridge for numerical safety
        betas[i] = np.linalg.solve(A, b)
    return betas
