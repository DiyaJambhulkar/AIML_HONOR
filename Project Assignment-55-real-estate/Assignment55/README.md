# Assignment 55 – Multi-Modal Real Estate Valuation: Tabular Hedonics + Property Imagery

**Student:** <YOUR NAME> | **Roll No:** <ROLL NO> | **Course:** Advanced Python & ML

A house-price system that combines tabular features (size, age, neighbourhood, location, distance to schools/transit)
with property photos. All data is **synthetic** (Nagpur coordinates) and generated with a fixed seed (42), so every run gives the same results.
The project is plain Python (`.py` files, no notebooks).

## Folder structure
```
Assignment55/
├── run_all.py                 # runs all five parts in order:  python run_all.py
├── scripts/                   # one runnable script per part
│   ├── part_a_oop_pandas.py
│   ├── part_b_patsy_statsmodels_sklearn.py
│   ├── part_c_numpy_numba.py
│   ├── part_d_hdf5_njit_viz.py
│   └── part_e_spark_wheel_deeplearning.py
├── proptech_audit/            # my reusable library (packaged as a .whl)
│   ├── data.py                # synthetic data generator + Haversine
│   ├── exceptions.py          # GeocodeOutOfBoundsError, SchemaError
│   ├── sources.py             # abstract base class DataSource + factory (CSV/JSON/Parquet)
│   ├── harmonizer.py          # PropertyListing, AmenityData, ListingHarmonizer
│   ├── kernels.py             # ufunc.outer Haversine, as_strided, @vectorize, @guvectorize, @njit(parallel) GWR
│   ├── audit.py               # PySpark audit + ETL
│   └── models.py              # PyTorch two-branch fusion network
├── tests/test_proptech.py     # 8 unit tests
├── outputs/                   # text output of every part (created by run_all.py)
├── figures/                   # all plots (created by run_all.py)
├── dist/                      # the .whl file (created by part E)
├── report/Assignment55_Report.docx
├── setup.py   requirements.txt   README.md
```

## How to run
```bash
python -m venv venv
venv\Scripts\activate            # Windows   (Linux/Mac: source venv/bin/activate)
pip install -r requirements.txt
python run_all.py                 # runs parts A-E, takes about 2-3 minutes
python -m pytest -q               # optional: unit tests (8 should pass)
```
* To run one part only: `python scripts/part_c_numpy_numba.py` (parts B-E need the files made by the earlier parts, so run `run_all.py` once first).
* Results are printed on screen and also saved in `outputs/part_*.txt`; the plots are saved in `figures/`.
* Part E needs **Java 11/17/21** for PySpark. I tested the full run on Linux (Python 3.12). On Windows, Spark writing Parquet can fail without Hadoop's `winutils`; if that happens, run part E on Google Colab or WSL.
* The FastAI step is optional and is skipped automatically if FastAI is not installed.

## Marks mapping to the evaluation rubric (6 marks per part)
| Part | Rubric deliverable | Where it is done |
|---|---|---|
| A | Class hierarchy / factories, ABCs | `proptech_audit/sources.py`: abstract `DataSource` -> `CsvSource`, `JsonSource`, `ParquetSource`; `source_factory()` |
| A | Exception handling | `GeocodeOutOfBoundsError`, `SchemaError`; strict vs tolerant harmonizer (`part_a`) |
| A | Relational joins, reshape, GroupBy chaining | `merge`, `merge_asof`; `pivot_table`, `melt`, `stack/unstack`; `query/assign/groupby` chain (`part_a`) |
| B | Patsy design matrices (interactions / contrasts) | `standardize(sqft) * C(neighborhood) + bs(year_built, df=4)`; Treatment and Sum contrasts (`part_b`) |
| B | OLS diagnostics | White's test, HC3 robust errors, Durbin-Watson, Jarque-Bera, VIF, residual plots (`part_b`) |
| B | Leak-free sklearn Pipeline | `ColumnTransformer` + `Pipeline` inside 5-fold CV, with a leak check (`part_b`) |
| C | Zero-copy strided views, broadcasting | `as_strided` rolling windows, `ufunc.outer` Haversine matrix, C vs F order (`part_c`) |
| C | ufunc methods | `np.add.reduceat`, `np.add.accumulate`, `np.maximum.accumulate`, `outer` (`part_c`) |
| C | Numba @vectorize / @guvectorize | `haversine_ufunc` (@vectorize), `spatial_lag` (@guvectorize) in `kernels.py` |
| D | Structured dtypes, out-of-core | HDF5 with structured dtype, chunking and compression; `np.memmap` (`part_d`) |
| D | `@njit(parallel=True)` kernel | `gwr_fit` with `prange`, checked against a serial run and global OLS (`part_d`) |
| D | Multi-panel diagnostic plots | 2x2 diagnostics, residual maps, jointplot, boxplot (`part_d`) |
| E | Packaged PySpark ETL/audit module (.whl) | `audit.py` (`spark_etl`, `spark_audit`) built into the wheel, installed and tested (`part_e`) |
| E | Catalyst plan inspection, RDD/DataFrame | `explain(True)`, `reduceByKey` RDD vs DataFrame result (`part_e`) |
| E | PyTorch / FastAI | two-branch fusion network vs tabular-only, plus FastAI `Learner` (`part_e`) |
| All | Unit / benchmark verification, documentation | `tests/` (8 tests), timing and correctness checks in every part, this README, report |

## Main results (seed 42)
* Patsy OLS: R² = 0.770; Durbin-Watson 2.02; White's test p = 2.4e-7 → heteroskedasticity → robust (HC3) errors used.
* Best sklearn model (5-fold CV): GradientBoosting, RMSE(log price) = 0.212, R² = 0.814.
* GWR (3 km) improves R² from 0.702 (global OLS) to 0.760.
* Fusion network (tabular + photo) validation RMSE 0.166 vs 0.226 for tabular-only; FastAI version 0.163.
