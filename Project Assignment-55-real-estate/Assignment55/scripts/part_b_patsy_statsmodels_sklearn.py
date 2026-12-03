"""Part B – Patsy, statsmodels & scikit-learn (Unit II)
Hedonic price model: np.log(price) ~ standardize(sqft) * C(neighborhood) + bs(year_built, df=4)

Steps: (1) fit the Patsy/OLS model, (2) test heteroskedasticity with White's test, (3) fix standard errors with robust HC3, (4) hold-out validation, (5) compare ML models with scikit-learn Pipelines.

Run this file:  python scripts/part_b_patsy_statsmodels_sklearn.py   (or run everything: python run_all.py)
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

import sys, os, warnings
sys.path.insert(0, "..")
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import statsmodels.formula.api as smf
from statsmodels.stats.diagnostic import het_white

df = pd.read_csv("../data/master_table.csv")
os.makedirs("../figures", exist_ok=True)
print(df.shape)
_r = df[["sqft", "year_built", "neighborhood", "price"]].describe(include="all").T
if _r is not None:
    print(_r)


# ----------------------------------------------------------------------
print("\n" + "=" * 70 + "\n" + '1. Patsy formula + OLS (statsmodels)' + "\n" + "=" * 70)
formula = "np.log(price) ~ standardize(sqft) * C(neighborhood) + bs(year_built, df=4)"
ols = smf.ols(formula, data=df).fit()
print(f"R-squared = {ols.rsquared:.4f} | adj. R-squared = {ols.rsquared_adj:.4f} | n = {int(ols.nobs)}")
print(f"F-test p-value = {ols.f_pvalue:.3g}")
coef = pd.DataFrame({"coef": ols.params, "std_err": ols.bse, "p_value": ols.pvalues}).round(4)
_r = coef
if _r is not None:
    print(_r)

print(ols.summary().tables[0])           # model-level summary table


# ----------------------------------------------------------------------
print("\n" + "=" * 70 + "\n" + "2. White's test for heteroskedasticity" + "\n" + "=" * 70)
lm_stat, lm_p, f_stat, f_p = het_white(ols.resid, ols.model.exog)
print(f"White LM statistic = {lm_stat:.2f}, p-value = {lm_p:.4g}")
print(f"White F statistic  = {f_stat:.2f}, p-value = {f_p:.4g}")
print("Conclusion:", "heteroskedasticity detected (p < 0.05) -> use robust standard errors"
      if lm_p < 0.05 else "no strong evidence of heteroskedasticity")

robust = smf.ols(formula, data=df).fit(cov_type="HC3")
cmp = pd.DataFrame({"OLS_se": ols.bse, "HC3_robust_se": robust.bse}).round(4)
_r = cmp.head(8)
if _r is not None:
    print(_r)

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].scatter(ols.fittedvalues, ols.resid, s=6, alpha=.4)
ax[0].axhline(0, color="red"); ax[0].set(title="Residuals vs fitted", xlabel="fitted log price", ylabel="residual")
ax[1].scatter(df["sqft"], np.abs(ols.resid), s=6, alpha=.4)
ax[1].set(title="|Residual| vs sqft (spread grows -> heteroskedastic)", xlabel="sqft", ylabel="|residual|")
plt.tight_layout(); plt.savefig("../figures/partB_residual_diagnostics.png", dpi=120); plt.close("all")


# ----------------------------------------------------------------------
print("\n" + "=" * 70 + "\n" + '2b. Patsy design matrices and contrast coding' + "\n" + "=" * 70)
from patsy import dmatrix
treat = dmatrix("C(neighborhood, Treatment(reference='Central'))", df)
sumc = dmatrix("C(neighborhood, Sum)", df)
print("Treatment contrasts (reference = Central):", treat.design_info.column_names)
print("Sum contrasts (deviation from grand mean):", sumc.design_info.column_names)

f_treat = "np.log(price) ~ standardize(sqft) + C(neighborhood, Treatment(reference='Central'))"
f_sum = "np.log(price) ~ standardize(sqft) + C(neighborhood, Sum)"
m_t, m_s = smf.ols(f_treat, df).fit(), smf.ols(f_sum, df).fit()
print(f"R2 treatment = {m_t.rsquared:.4f} | R2 sum = {m_s.rsquared:.4f}  (same fit, different meaning of coefficients)")
short = lambda names: [n.split("[")[-1].rstrip("]") if "[" in n else n for n in names]
print("Treatment coding: each coefficient = difference from Central")
print(pd.DataFrame({"coef": m_t.params.round(3).values}, index=short(m_t.params.index)))
print("Sum coding: each coefficient = difference from the grand mean (last level, West, is implied)")
print(pd.DataFrame({"coef": m_s.params.round(3).values}, index=short(m_s.params.index)))

from statsmodels.stats.stattools import durbin_watson, jarque_bera
dw = durbin_watson(ols.resid)
jb, jb_p, skew, kurt = jarque_bera(ols.resid)
print(f"Durbin-Watson = {dw:.3f} (about 2 means no residual autocorrelation)")
print(f"Jarque-Bera = {jb:.2f}, p = {jb_p:.3g}, skew = {skew:.3f}, kurtosis = {kurt:.3f}")
from statsmodels.stats.outliers_influence import variance_inflation_factor
Xd = smf.ols("np.log(price) ~ sqft + year_built + lat + lon", df).fit().model.exog
print("VIF (sqft, year, lat, lon):", [round(variance_inflation_factor(Xd, i), 2) for i in range(1, Xd.shape[1])])


# ----------------------------------------------------------------------
print("\n" + "=" * 70 + "\n" + '3. Hold-out validation of the Patsy model' + "\n" + "=" * 70)
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error

train, test = train_test_split(df, test_size=0.2, random_state=42)
m_tr = smf.ols(formula, data=train).fit()
pred = m_tr.predict(test)                       # patsy re-applies the same standardize / spline basis
rmse = float(np.sqrt(mean_squared_error(np.log(test["price"]), pred)))
print(f"Hold-out R2 = {r2_score(np.log(test['price']), pred):.4f}, RMSE(log price) = {rmse:.4f}")


# ----------------------------------------------------------------------
print("\n" + "=" * 70 + "\n" + '4. scikit-learn: Pipeline + ColumnTransformer + model comparison' + "\n" + "=" * 70)
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.model_selection import KFold, cross_validate

num_cols = ["sqft", "year_built", "lat", "lon", "school_dist_asof_km", "transit_dist_asof_km"]
cat_cols = ["neighborhood"]
X, y = df[num_cols + cat_cols], np.log(df["price"])

def make_pipe(model):
    pre = ColumnTransformer([("num", StandardScaler(), num_cols),
                             ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols)])
    return Pipeline([("prep", pre), ("model", model)])

models = {"LinearRegression": LinearRegression(),
          "Ridge": Ridge(alpha=1.0),
          "RandomForest": RandomForestRegressor(n_estimators=150, random_state=0, n_jobs=-1),
          "GradientBoosting": GradientBoostingRegressor(random_state=0)}

cv = KFold(n_splits=5, shuffle=True, random_state=0)
rows = []
for name, mdl in models.items():
    r = cross_validate(make_pipe(mdl), X, y, cv=cv,
                       scoring=("r2", "neg_root_mean_squared_error"))
    rows.append({"model": name, "R2_mean": r["test_r2"].mean(),
                 "RMSE_mean": -r["test_neg_root_mean_squared_error"].mean()})
results = pd.DataFrame(rows).sort_values("RMSE_mean").round(4).reset_index(drop=True)
_r = results
if _r is not None:
    print(_r)

# Leak-free check: the scaler lives *inside* the Pipeline, so inside every CV fold it is fitted on the training part only.
tr_idx, te_idx = next(iter(cv.split(X)))
p = make_pipe(Ridge()).fit(X.iloc[tr_idx], y.iloc[tr_idx])
scaler = p.named_steps["prep"].named_transformers_["num"]
print("scaler mean learned on TRAIN fold only:", scaler.mean_[:3].round(2))
print("mean of the FULL data (not used)      :", X[num_cols].mean().values[:3].round(2))
assert not np.allclose(scaler.mean_, X[num_cols].mean().values)
print("No information from the test fold leaked into preprocessing.")

results.to_csv("../data/partB_model_comparison.csv", index=False)
ax = results.set_index("model")["RMSE_mean"].plot.bar(color="steelblue", figsize=(6, 3.5))
ax.set(title="5-fold CV RMSE of log(price) (lower is better)", ylabel="RMSE")
plt.tight_layout(); plt.savefig("../figures/partB_model_comparison.png", dpi=120); plt.close("all")
best = results.iloc[0]
print(f"Best model: {best['model']} (CV R2 = {best['R2_mean']}, RMSE = {best['RMSE_mean']})")


# ----------------------------------------------------------------------
print("\n" + "=" * 70 + "\n" + 'Part B – what was shown' + "\n" + "=" * 70)
# Patsy formula with standardize, interaction *, categorical C(), contrast coding (Treatment / Sum) and B-spline bs() · statsmodels OLS · White's test + robust (HC3) errors + Durbin-Watson / Jarque-Bera / VIF diagnostics · hold-out check · leak-free scikit-learn pipelines, cross-validation and model comparison.
