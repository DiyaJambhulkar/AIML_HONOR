# Assignment 55 – Multi-Modal Real Estate Valuation: Tabular Hedonics + Property Imagery

**Name:** Diya Jambhulkar | **Roll No:** 57 | **Course:** Advanced Python & ML

A house-price system that combines tabular features (size, age, neighbourhood, location, distance to schools/transit)
with property photos. All data is **synthetic** (Nagpur coordinates) and generated with a fixed seed (42), so every run gives the same results.

## Folder structure
```
Assignment55/
├── proptech_audit/            # my reusable library (packaged as a .whl)
│   ├── data.py                # synthetic data generator + Haversine
│   ├── exceptions.py          # GeocodeOutOfBoundsError, SchemaError
│   ├── sources.py             # abstract base class DataSource + factory (CSV/JSON/Parquet)
│   ├── harmonizer.py          # PropertyListing, AmenityData, ListingHarmonizer
│   ├── kernels.py             # ufunc.outer Haversine, as_strided, @guvectorize, @njit GWR
│   ├── audit.py               # PySpark data-quality audit
│   └── models.py              # PyTorch two-branch fusion network
├── notebooks/                 # run in this order, all already executed (outputs visible)
│   ├── 01_partA_oop_pandas.ipynb
│   ├── 02_partB_patsy_statsmodels_sklearn.ipynb
│   ├── 03_partC_numpy_numba.ipynb
│   ├── 04_partD_hdf5_njit_viz.ipynb
│   └── 05_partE_spark_wheel_deeplearning.ipynb
├── tests/test_proptech.py     # 8 unit tests (run: python -m pytest -q)
├── dist/proptech_audit-0.1.0-py3-none-any.whl
├── data/   figures/   report/
├── setup.py   requirements.txt   README.md
```

## How to run
```bash
python -m venv venv
venv\Scripts\activate            # Windows   (Linux/Mac: source venv/bin/activate)
pip install -r requirements.txt
python -m pytest -q              # optional: run the unit tests (8 should pass)
jupyter notebook                 # open notebooks/ and run 01 -> 05 with "Restart & Run All"
```
Notebook 5 needs **Java 11/17/21** for PySpark. FastAI is optional (the notebook skips that cell if it is not installed).
Google Colab also works: upload the whole folder, then `!pip install -r requirements.txt` (Java is pre-installed on Colab).

## Marks mapping to the evaluation rubric (6 marks per part)
| Part | Rubric deliverable | Where it is done |
|---|---|---|
| A | Class hierarchy / factories, ABCs | `sources.py`: abstract `DataSource` -> `CsvSource`, `JsonSource`, `ParquetSource`; `source_factory()` (notebook 01) |
| A | Exception handling | `GeocodeOutOfBoundsError`, `SchemaError`; strict vs tolerant harmonizer (notebook 01) |
| A | Relational joins, reshape, GroupBy chaining | `merge`, `merge_asof`; `pivot_table`, `melt`, `stack/unstack`; `query/assign/groupby` chain (notebook 01) |
| B | Patsy design matrices (interactions / contrasts) | `standardize(sqft) * C(neighborhood) + bs(year_built, df=4)`; Treatment and Sum contrasts (notebook 02) |
| B | OLS diagnostics | White's test, HC3 robust errors, Durbin-Watson, Jarque-Bera, VIF, residual plots (notebook 02) |
| B | Leak-free sklearn Pipeline | `ColumnTransformer` + `Pipeline` inside 5-fold CV, with a leak check (notebook 02) |
| C | Zero-copy strided views, broadcasting | `as_strided` rolling windows, `ufunc.outer` Haversine matrix, C vs F order (notebook 03) |
| C | ufunc methods | `np.add.reduceat`, `np.add.accumulate`, `np.maximum.accumulate`, `outer` (notebook 03) |
| C | Numba @vectorize / @guvectorize | `haversine_ufunc` (@vectorize), `spatial_lag` (@guvectorize) in `kernels.py` |
| D | Structured dtypes, out-of-core | HDF5 with structured dtype, chunking and compression; `np.memmap` (notebook 04) |
| D | `@njit(parallel=True)` kernel | `gwr_fit` with `prange`, checked against a serial run and global OLS (notebook 04) |
| D | Multi-panel diagnostic plots | 2x2 diagnostics, residual maps, jointplot, boxplot (notebook 04) |
| E | Packaged PySpark ETL/audit module (.whl) | `audit.py` (`spark_etl`, `spark_audit`) built into the wheel, installed and tested (notebook 05) |
| E | Catalyst plan inspection, RDD/DataFrame | `explain(True)`, `reduceByKey` RDD vs DataFrame result (notebook 05) |
| E | PyTorch / FastAI | two-branch fusion network vs tabular-only, plus FastAI `Learner` (notebook 05) |
| All | Unit / benchmark verification, documentation | `tests/` (8 tests), timing and correctness checks in every notebook, this README, report |

## Main results
* Patsy OLS: R² = 0.770; Durbin-Watson 2.02; White's test p = 2.4e-7 → heteroskedasticity → robust (HC3) errors used.
* Best sklearn model (5-fold CV): GradientBoosting, RMSE(log price) = 0.212, R² = 0.814.
* GWR (3 km) improves R² from 0.702 (global OLS) to 0.760.
* Fusion network (tabular + photo) validation RMSE 0.166 vs 0.226 for tabular-only.
