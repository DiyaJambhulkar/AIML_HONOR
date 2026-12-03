"""Part E – PySpark, .whl packaging & PyTorch / FastAI multi-modal fusion (Unit V)
1. PySpark (local mode): Parquet → Spark DataFrame → group-by, Catalyst plan inspection (explain), RDD API, ETL + audit module
2. Package the helper code into a .whl and install/test it
3. Multi-modal fusion network (tabular branch + CNN image branch) in PyTorch, compared with a tabular-only baseline
4. The same model trained with FastAI (Learner) – optional, skipped automatically if FastAI is not installed

Run this file:  python scripts/part_e_spark_wheel_deeplearning.py   (or run everything: python run_all.py)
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

import sys, os, subprocess, glob, json, time, warnings
sys.path.insert(0, "..")
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

df = pd.read_csv("../data/master_enriched.csv")
images = np.load("../data/images.npy")
os.makedirs("../figures", exist_ok=True)
print(df.shape, images.shape)


# ----------------------------------------------------------------------
print("\n" + "=" * 70 + "\n" + '1. PySpark (local mode)' + "\n" + "=" * 70)
import shutil


def run_spark_part():
    os.makedirs("../data/spark", exist_ok=True)
    pq = "../data/spark/properties.parquet"
    df.drop(columns=["image_file"]).to_parquet(pq, index=False)          # needs pyarrow
    print("parquet written:", os.path.getsize(pq) // 1024, "KB")

    os.environ["PYSPARK_PYTHON"] = sys.executable          # workers use the same Python
    from pyspark.sql import SparkSession, functions as F
    spark = (SparkSession.builder.master("local[2]").appName("proptech-audit")
             .config("spark.ui.enabled", "false")
             .config("spark.sql.shuffle.partitions", "4")
             .getOrCreate())
    spark.sparkContext.setLogLevel("ERROR")

    sdf = spark.read.parquet(pq)
    print("rows:", sdf.count(), "| columns:", len(sdf.columns))
    (sdf.groupBy("neighborhood")
        .agg(F.count("*").alias("n"), F.round(F.avg("price"), 0).alias("avg_price"),
             F.round(F.avg("price_per_sqft"), 0).alias("avg_price_per_sqft"))
        .orderBy(F.desc("avg_price")).show())


    # ----------------------------------------------------------------------
    print("\n" + "=" * 70 + "\n" + 'Catalyst optimizer: inspect the query plans' + "\n" + "=" * 70)
    query = (sdf.filter(F.col("sqft") > 1000)
                .groupBy("neighborhood")
                .agg(F.avg("price").alias("avg_price"), F.count("*").alias("n")))
    query.explain(True)      # parsed -> analyzed -> optimized (Catalyst) -> physical plan

    # Read the plans from top to bottom. The Optimized Logical Plan shows Catalyst adding an isnotnull(sqft) check and a Project that keeps only neighborhood and price (column pruning). The Physical Plan shows the filter pushed into the Parquet scan (PushedFilters: IsNotNull(sqft), GreaterThan(sqft,1000)), a ReadSchema with only 3 columns, and a two-step HashAggregate (partial, then final) around an Exchange (shuffle).

    # ----------------------------------------------------------------------
    print("\n" + "=" * 70 + "\n" + 'RDD API (low-level): average price per neighbourhood with reduceByKey' + "\n" + "=" * 70)
    sc = spark.sparkContext
    rdd = sc.parallelize(list(zip(df["neighborhood"], df["price"].astype(float))), 4)
    avg_rdd = (rdd.map(lambda t: (t[0], (t[1], 1)))
                  .reduceByKey(lambda a, b: (a[0] + b[0], a[1] + b[1]))
                  .mapValues(lambda s: s[0] / s[1])
                  .collect())
    rdd_result = dict(avg_rdd)
    print("partitions:", rdd.getNumPartitions())
    print({k: round(v) for k, v in sorted(rdd_result.items())})
    dfa = {r["neighborhood"]: r["avg_price"] for r in sdf.groupBy("neighborhood").agg(F.avg("price").alias("avg_price")).collect()}
    assert all(abs(rdd_result[k] - dfa[k]) < 1 for k in dfa)
    print("RDD result equals the DataFrame result")


    # ----------------------------------------------------------------------
    print("\n" + "=" * 70 + "\n" + 'Spark ETL (packaged in the wheel): clean, derive columns, write partitioned Parquet' + "\n" + "=" * 70)
    from proptech_audit.audit import spark_etl
    etl_out = "../data/spark/properties_clean"
    print(spark_etl(spark, pq, etl_out))
    print("partition folders:", sorted(d for d in os.listdir(etl_out) if d.startswith("neighborhood=")))
    spark.read.parquet(etl_out).select("neighborhood", "price_lakh", "size_band").show(5)

    from proptech_audit.audit import spark_audit
    report = spark_audit(spark, pq)
    print(json.dumps({k: v for k, v in report.items() if k != "null_counts"}, indent=2))
    print("total null cells:", sum(report["null_counts"].values()))
    assert report["rows"] == len(df) and report["out_of_bounds"] == 0
    spark.stop()


if shutil.which("java") is None:
    print("SPARK PART SKIPPED: Java was not found. Install Java 11, 17 or 21 and run again.")
else:
    try:
        run_spark_part()
    except Exception as err:          # keep the other parts running, but say clearly what failed
        print("SPARK PART FAILED:", type(err).__name__, str(err)[:300])



# ----------------------------------------------------------------------
print("\n" + "=" * 70 + "\n" + '2. Build, install and test the .whl' + "\n" + "=" * 70)
root = os.path.abspath("..")
for old in glob.glob(os.path.join(root, "dist", "*.whl")):
    os.remove(old)
r = subprocess.run([sys.executable, "setup.py", "-q", "bdist_wheel"], cwd=root, capture_output=True, text=True)
print("build return code:", r.returncode)
if r.returncode != 0:
    print(r.stderr[-1500:])
wheels = glob.glob(os.path.join(root, "dist", "*.whl"))
print("wheel file:", [os.path.basename(w) for w in wheels])
assert len(wheels) == 1

import tempfile
site = tempfile.mkdtemp(prefix="wheel_test_")          # install the wheel into a throw-away folder
cmd = [sys.executable, "-m", "pip", "install", "--no-deps", "-q", "--target", site, wheels[0]]
r = subprocess.run(cmd, capture_output=True, text=True)
print("pip install (wheel -> temp folder) return code:", r.returncode)
if r.returncode != 0:
    print(r.stderr[-800:])
assert r.returncode == 0

# test the INSTALLED copy (it must come from the temp folder, not from the source folder)
test = ("import proptech_audit as p; "
        "from proptech_audit.kernels import haversine_matrix; "
        "d = haversine_matrix([21.1], [79.0], [21.2], [79.1]); "
        "print('version', p.__version__); print('installed from:', p.__file__); "
        "print('distance km', round(float(d[0, 0]), 2))")
out = subprocess.run([sys.executable, "-c", test], cwd=site, capture_output=True, text=True,
                     env=dict(os.environ, PYTHONPATH=site))
print(out.stdout or out.stderr)
assert out.returncode == 0 and site in out.stdout


# ----------------------------------------------------------------------
print("\n" + "=" * 70 + "\n" + 'Unit tests (verification)' + "\n" + "=" * 70)
try:
    import pytest
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "tests"], cwd=root, capture_output=True, text=True)
    print(r.stdout[-700:] or r.stderr[-700:])
    assert r.returncode == 0, "some unit tests failed"
except ImportError:
    print("pytest is not installed - run: pip install pytest")


# ----------------------------------------------------------------------
print("\n" + "=" * 70 + "\n" + '3. PyTorch multi-modal fusion network' + "\n" + "=" * 70)
import torch
from torch import nn
from sklearn.model_selection import train_test_split
from proptech_audit.models import FusionNet, train_model

torch.manual_seed(0); np.random.seed(0)
num_cols = ["sqft", "age", "lat", "lon", "dist_school_km", "dist_transit_km"]
hoods = sorted(df["neighborhood"].unique())
hood_idx = df["neighborhood"].map({h: i for i, h in enumerate(hoods)}).to_numpy()
y_log = np.log(df["price"].to_numpy())

idx_tr, idx_va = train_test_split(np.arange(len(df)), test_size=0.2, random_state=42)
mu, sd = df.loc[idx_tr, num_cols].mean(), df.loc[idx_tr, num_cols].std()
y_mu, y_sd = y_log[idx_tr].mean(), y_log[idx_tr].std()

def pack(idx):
    xnum = ((df.loc[idx, num_cols] - mu) / sd).to_numpy(dtype=np.float32)
    img = ((images[idx].astype(np.float32) / 255.0 - 0.4) / 0.1).transpose(0, 3, 1, 2)
    return (torch.tensor(hood_idx[idx], dtype=torch.long), torch.tensor(xnum),
            torch.tensor(np.ascontiguousarray(img)),
            torch.tensor(((y_log[idx] - y_mu) / y_sd).astype(np.float32)))

train_t, val_t = pack(idx_tr), pack(idx_va)
print("train:", [tuple(t.shape) for t in train_t])

results = {}
for name, use_img in [("Tabular only", False), ("Tabular + Image (fusion)", True)]:
    torch.manual_seed(0)
    model = FusionNet(n_hoods=len(hoods), n_num=len(num_cols), use_image=use_img)
    n_params = sum(p.numel() for p in model.parameters())
    t0 = time.perf_counter()
    hist = train_model(model, train_t, val_t, epochs=40, lr=3e-3, batch_size=64, seed=0)
    results[name] = {"history": pd.DataFrame(hist), "params": n_params, "secs": time.perf_counter() - t0,
                     "val_rmse_std": hist[-1]["val_rmse"]}
    print(f"{name:26s} params={n_params:6d}  time={results[name]['secs']:.1f}s  "
          f"final val RMSE (log-price) = {hist[-1]['val_rmse'] * y_sd:.4f}")

table = pd.DataFrame({k: {"parameters": v["params"], "train time (s)": round(v["secs"], 1),
                          "val RMSE (log price)": round(v["val_rmse_std"] * y_sd, 4)}
                      for k, v in results.items()}).T
_r = table
if _r is not None:
    print(_r)

fig, ax = plt.subplots(figsize=(7, 4))
for name, v in results.items():
    ax.plot(v["history"]["epoch"], v["history"]["val_rmse"] * y_sd, label=name)
ax.set(xlabel="epoch", ylabel="validation RMSE (log price)", title="Tabular-only vs multi-modal fusion")
ax.legend(); plt.tight_layout(); plt.savefig("../figures/partE_fusion_learning_curves.png", dpi=120); plt.close("all")

gain = 1 - results["Tabular + Image (fusion)"]["val_rmse_std"] / results["Tabular only"]["val_rmse_std"]
print(f"Adding the photo branch changes validation RMSE by {gain*100:.1f}% (positive = better)")
_r = table.to_csv("../data/partE_model_comparison.csv")
if _r is not None:
    print(_r)


# ----------------------------------------------------------------------
print("\n" + "=" * 70 + "\n" + '4. FastAI Learner (optional)' + "\n" + "=" * 70)
try:
    from fastai.learner import Learner
    import fastai.callback.schedule          # adds Learner.fit_one_cycle
    from fastai.data.core import DataLoaders
    from fastai.losses import MSELossFlat
    from torch.utils.data import TensorDataset

    torch.manual_seed(0)
    dls = DataLoaders.from_dsets(TensorDataset(*train_t), TensorDataset(*val_t), bs=64, num_workers=0)
    learn = Learner(dls, FusionNet(len(hoods), len(num_cols), use_image=True), loss_func=MSELossFlat())
    with learn.no_bar():                      # no progress bars in the saved log
        learn.fit_one_cycle(15, 3e-3)
        preds, targs = learn.get_preds()
    rmse = float(torch.sqrt(((preds.squeeze() - targs) ** 2).mean())) * y_sd
    print(f"FastAI fusion model - validation RMSE (log price) = {rmse:.4f}")
except Exception as err:      # FastAI missing or incompatible: the PyTorch result above is already complete
    print("FastAI step skipped:", type(err).__name__, "-", str(err)[:150])


# ----------------------------------------------------------------------
print("\n" + "=" * 70 + "\n" + 'Part E – what was shown' + "\n" + "=" * 70)
# Parquet + PySpark (local) · Catalyst explain · RDD reduceByKey · packaged ETL/audit · unit tests · reusable .whl built, installed and tested · PyTorch two-branch fusion network (embedding + MLP + CNN) compared with tabular-only · FastAI Learner (optional).
