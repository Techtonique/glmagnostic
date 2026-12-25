"""glmagnostic on French MTPL claims (freMTPL2), following
https://scikit-learn.org/stable/auto_examples/linear_model/plot_tweedie_regression_insurance_claims.html

Three tasks, as in the scikit-learn example:

- frequency    ``ClaimNb / Exposure``  weight ``Exposure``  -> Poisson
- severity     ``ClaimAmount / ClaimNb`` (claims > 0) weight ``ClaimNb`` -> Gamma
- pure premium ``ClaimAmount / Exposure`` weight ``Exposure`` -> Tweedie(1.9)

For each task, ``HistGradientBoostingRegressor(loss="squared_error")`` is
trained with its usual MSE objective and its hyperparameters are selected on a
calibration set either by weighted MSE (conventional, = Gaussian likelihood
with profiled dispersion) or by the task's likelihood (glmagnostic). The GLMs
of the scikit-learn example are reported as references.

Usage::

    python bench_insurance_claims.py                    # full data (OpenML)
    python bench_insurance_claims.py --n-samples 100000
    python bench_insurance_claims.py --synthetic        # offline smoke test
"""

import argparse
import warnings

import numpy as np
import pandas as pd
from scipy.stats import loguniform, randint
from sklearn.compose import ColumnTransformer
from sklearn.datasets import fetch_openml
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import GammaRegressor, PoissonRegressor, TweedieRegressor
from sklearn.metrics import (auc, mean_absolute_error, mean_gamma_deviance,
                             mean_poisson_deviance, mean_squared_error,
                             mean_tweedie_deviance)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import (FunctionTransformer, KBinsDiscretizer,
                                   OneHotEncoder, StandardScaler)
from tqdm.auto import tqdm

from glmagnostic import GLMAgnosticRegressor

warnings.filterwarnings("ignore")
CAT = ["VehBrand", "VehPower", "VehGas", "Region", "Area"]
NUM = ["VehAge", "DrivAge", "BonusMalus", "Density"]
HGB_SPACE = {"learning_rate": loguniform(0.02, 0.3),
             "max_leaf_nodes": randint(8, 64),
             "min_samples_leaf": randint(50, 2000),
             "l2_regularization": loguniform(1e-3, 10.0),
             "max_iter": randint(50, 300)}


# -- data (verbatim from the scikit-learn example) ---------------------------
def load_mtpl2(n_samples=None):
    """Fetch freMTPL2freq (OpenML 41214) and freMTPL2sev (OpenML 41215)."""
    df_freq = fetch_openml(data_id=41214, as_frame=True).data
    df_freq["IDpol"] = df_freq["IDpol"].astype(int)
    df_freq.set_index("IDpol", inplace=True)
    df_sev = fetch_openml(data_id=41215, as_frame=True).data
    df_sev = df_sev.groupby("IDpol").sum()
    df = df_freq.join(df_sev, how="left")
    df["ClaimAmount"] = df["ClaimAmount"].fillna(0)
    for c in df.columns[[t is object for t in df.dtypes.values]]:
        df[c] = df[c].str.strip("'")
    return df.iloc[:n_samples]


def make_synthetic_mtpl(n_samples=100_000, seed=0):
    """freMTPL2-shaped simulated data, for running this script offline only."""
    rng = np.random.default_rng(seed)
    n = n_samples
    df = pd.DataFrame({
        "VehPower": rng.integers(4, 16, n), "VehAge": rng.integers(0, 21, n),
        "DrivAge": rng.integers(18, 90, n),
        "BonusMalus": np.clip(rng.gamma(2, 15, n) + 50, 50, 230).astype(int),
        "VehBrand": rng.choice([f"B{i}" for i in range(1, 15)], n),
        "VehGas": rng.choice(["Regular", "Diesel"], n),
        "Area": rng.choice(list("ABCDEF"), n),
        "Density": np.clip(np.exp(rng.normal(6, 1.8, n)), 1, 27000).astype(int),
        "Region": rng.choice([f"R{i}" for i in range(11, 33)], n),
        "Exposure": rng.uniform(0.02, 1.0, n)})
    eta = (-2.6 + 0.02 * (df.BonusMalus - 50) + 0.05 * np.log(df.Density)
           + 0.5 * np.exp(-(df.DrivAge - 18) / 6) - 0.02 * df.VehAge.clip(0, 10)
           + 0.15 * (df.VehGas == "Diesel"))
    df["ClaimNb"] = rng.poisson(df.Exposure * np.exp(eta))
    sev_mu = 2000 * np.exp(0.01 * (df.VehPower - 6) + 0.003 * (df.BonusMalus - 50))
    df["ClaimAmount"] = [rng.gamma(0.8, m / 0.8, k).sum() if k else 0.0
                         for k, m in zip(df.ClaimNb, sev_mu)]
    return df


def prepare(df):
    """Cleaning and targets as in the scikit-learn example."""
    df = df.copy()
    df.loc[(df["ClaimAmount"] == 0) & (df["ClaimNb"] >= 1), "ClaimNb"] = 0
    df["ClaimNb"] = df["ClaimNb"].clip(upper=4)
    df["Exposure"] = df["Exposure"].clip(upper=1)
    df["ClaimAmount"] = df["ClaimAmount"].clip(upper=200000)
    df["PurePremium"] = df["ClaimAmount"] / df["Exposure"]
    df["Frequency"] = df["ClaimNb"] / df["Exposure"]
    df["AvgClaimAmount"] = df["ClaimAmount"] / np.fmax(df["ClaimNb"], 1)
    for c in ["VehBrand", "VehGas", "Region", "Area"]:
        df[c] = df[c].astype("category")
    return df


def glm_features():
    """One-hot / binned design used by the GLMs of the scikit-learn example."""
    log_scale = make_pipeline(FunctionTransformer(np.log), StandardScaler())
    return ColumnTransformer([
        ("binned_numeric", KBinsDiscretizer(n_bins=10, random_state=0), ["VehAge", "DrivAge"]),
        ("onehot_categorical", OneHotEncoder(handle_unknown="ignore"), CAT),
        ("passthrough_numeric", "passthrough", ["BonusMalus"]),
        ("log_scaled_numeric", log_scale, ["Density"])], remainder="drop")


def lorenz_gini(y_true, y_pred, exposure):
    """Gini index of the exposure-weighted Lorenz curve (as in the example)."""
    order = np.argsort(y_pred)
    cum = np.cumsum((y_true * exposure)[order])
    cum = np.r_[0, cum / cum[-1]]
    x = np.linspace(0, 1, len(cum))
    return 1 - 2 * auc(x, cum)


# -- benchmark ----------------------------------------------------------------
TASKS = {
    "frequency": dict(target="Frequency", weight="Exposure", family="poisson",
                      glm=PoissonRegressor(alpha=1e-6, solver="newton-cholesky"),
                      dev=lambda y, p, w: mean_poisson_deviance(y, p, sample_weight=w)),
    "severity": dict(target="AvgClaimAmount", weight="ClaimNb", family="gamma",
                     glm=GammaRegressor(alpha=10.0, solver="newton-cholesky"),
                     dev=lambda y, p, w: mean_gamma_deviance(y, p, sample_weight=w)),
    "pure_premium": dict(target="PurePremium", weight="Exposure", family="tweedie",
                         glm=TweedieRegressor(power=1.9, alpha=0.1, solver="newton-cholesky"),
                         dev=lambda y, p, w: mean_tweedie_deviance(y, p, sample_weight=w, power=1.9)),
}


def run_task(name, spec, df_tr, df_ca, df_te, n_iter, seed):
    if name == "severity":  # only policies with at least one claim
        df_tr, df_ca, df_te = (d[d.ClaimAmount > 0] for d in (df_tr, df_ca, df_te))
    t, w = spec["target"], spec["weight"]
    X = lambda d: d[CAT + NUM]
    hgb = HistGradientBoostingRegressor(loss="squared_error", random_state=seed)

    models = {}
    for how, family in [("HGB + MSE selection", "gaussian"),
                        ("HGB + glmagnostic", spec["family"])]:
        m = GLMAgnosticRegressor(hgb, family=family, power=1.9,
                                 param_distributions=HGB_SPACE, n_iter=n_iter, seed=seed,
                                 verbose=1)
        models[how] = m.fit(X(df_tr), df_tr[t], sample_weight=df_tr[w],
                            X_calib=X(df_ca), y_calib=df_ca[t],
                            sample_weight_calib=df_ca[w])
    glm = make_pipeline(glm_features(), spec["glm"])
    models["GLM (sklearn example)"] = glm.fit(
        X(df_tr), df_tr[t], **{glm.steps[-1][0] + "__sample_weight": df_tr[w]})

    lik = models["HGB + glmagnostic"].family_
    rows = []
    for how, m in models.items():
        y, wt = df_te[t].to_numpy(), df_te[w].to_numpy()
        p = np.clip(m.predict(X(df_te)), 1e-6, None)  # deviances need mu > 0
        rows.append({"task": name, "model": how,
                     "test_loglik/n": lik.loglik(y, p, wt) / wt.sum(),
                     "test_deviance": spec["dev"](y, p, wt),
                     "test_MAE": mean_absolute_error(y, p, sample_weight=wt),
                     "test_MSE": mean_squared_error(y, p, sample_weight=wt),
                     "pred/obs total": (p * wt).sum() / (y * wt).sum(),
                     "gini": lorenz_gini(y, p, wt)})
    return rows, {k: getattr(v, "best_params_", None) for k, v in models.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-samples", type=int, default=None)
    ap.add_argument("--n-iter", type=int, default=15)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--synthetic", action="store_true")
    a = ap.parse_args()

    df = make_synthetic_mtpl(a.n_samples or 100_000) if a.synthetic else load_mtpl2(a.n_samples)
    df = prepare(df)
    df_tmp, df_te = train_test_split(df, random_state=0)  # as in the example
    df_tr, df_ca = train_test_split(df_tmp, test_size=0.25, random_state=a.seed)
    print(f"{'SYNTHETIC' if a.synthetic else 'freMTPL2'}: "
          f"train={len(df_tr)} calib={len(df_ca)} test={len(df_te)}\n")

    rows = []
    for name, spec in tqdm(TASKS.items(), desc="tasks"):
        r, params = run_task(name, spec, df_tr, df_ca, df_te, a.n_iter, a.seed)
        rows += r
        for k, v in params.items():
            if v:
                v = {p: round(float(x), 4) if isinstance(x, float) else x for p, x in v.items()}
                tqdm.write(f"[{name}] {k}: {v}")
    res = pd.DataFrame(rows)
    res.to_csv("results_insurance_claims.csv", index=False)
    pd.set_option("display.width", 200, "display.precision", 4)
    print("\n" + res.to_string(index=False))


if __name__ == "__main__":
    main()
