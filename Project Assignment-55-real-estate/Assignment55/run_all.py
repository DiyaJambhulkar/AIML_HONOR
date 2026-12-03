"""Run the whole project: python run_all.py

Runs the five parts in order. Each part prints its results to the screen; the same text is
saved in outputs/<part>.txt and the figures are saved in figures/.
Needs: pip install -r requirements.txt   (and Java 11/17/21 for the PySpark section of part E)
"""
import os
import pathlib
import subprocess
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parent
PARTS = [
    ("Part A - OOP, file I/O, exceptions, Pandas", "part_a_oop_pandas.py"),
    ("Part B - Patsy, statsmodels, scikit-learn", "part_b_patsy_statsmodels_sklearn.py"),
    ("Part C - NumPy, strides, ufuncs, Numba", "part_c_numpy_numba.py"),
    ("Part D - HDF5, memmap, @njit GWR, plots", "part_d_hdf5_njit_viz.py"),
    ("Part E - PySpark, wheel, PyTorch/FastAI", "part_e_spark_wheel_deeplearning.py"),
]


def main():
    (ROOT / "outputs").mkdir(exist_ok=True)
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    print(f"Python {sys.version.split()[0]} | running {len(PARTS)} parts from {ROOT}\n")
    results = []
    for title, script in PARTS:
        print(f"-> {title} ...", flush=True)
        t0 = time.time()
        r = subprocess.run([sys.executable, str(ROOT / "scripts" / script)], cwd=str(ROOT),
                           capture_output=True, text=True, encoding="utf-8", errors="replace", env=env)
        secs = time.time() - t0
        (ROOT / "outputs" / (script[:-3] + ".txt")).write_text(r.stdout, encoding="utf-8")
        ok = r.returncode == 0
        results.append((title, ok, secs))
        print(f"   {'OK' if ok else 'FAILED'} in {secs:.0f}s  (output: outputs/{script[:-3]}.txt)")
        if not ok:
            print("\n--- error details ---")
            print((r.stderr or r.stdout)[-2500:])
            break
    print("\nSummary")
    for title, ok, secs in results:
        print(f"  [{'OK' if ok else 'FAIL'}] {title} ({secs:.0f}s)")
    return 0 if len(results) == len(PARTS) and all(ok for _, ok, _ in results) else 1


if __name__ == "__main__":
    sys.exit(main())
