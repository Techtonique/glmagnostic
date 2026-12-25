"""Benchmark glmagnostic on built-in scikit-learn datasets.

For each (dataset, estimator) we compare three ways of choosing the
hyperparameters, all using the same training / calibration / test split:

- ``default``   : estimator defaults (no tuning);
- ``conv``      : same candidates, chosen by conventional score on the
                  calibration set (MSE for regression, accuracy for
                  classification) via ``RandomizedSearchCV`` + ``PredefinedSplit``;
- ``glmagnostic``: same candidates, chosen by calibration log-likelihood.

Test metrics: mean log-likelihood per observation (higher is better) and
the conventional metric. Wall-clock timings (seconds) are stored as
``fit_time_s`` (whole selection procedure; ``conv`` includes its final refit)
and ``predict_time_s`` (on the test set).

Outputs: ``results_sklearn_datasets.csv``, ``results_optimizers.csv``,
``test_loglik.png``, ``fit_time.png``.
"""

import warnings
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import loguniform, randint, uniform
from sklearn.base import clone
from sklearn.datasets import load_breast_cancer, load_diabetes, load_digits, load_wine
from sklearn.ensemble import (ExtraTreesClassifier, ExtraTreesRegressor,
                              HistGradientBoostingClassifier,
                              HistGradientBoostingRegressor,
                              RandomForestClassifier, RandomForestRegressor)
from sklearn.kernel_ridge import KernelRidge
from sklearn.metrics import accuracy_score, mean_squared_error
from sklearn.model_selection import (PredefinedSplit, RandomizedSearchCV,
                                     train_test_split)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from glmagnostic import GLMAgnosticClassifier, GLMAgnosticRegressor
from glmagnostic.distributions import FAMILIES, Categorical

warnings.filterwarnings("ignore")
N_ITER, SEED = 25, 123
COLORS = {"default": "#8a8a8a", "conv": "#f47230", "glmagnostic": "#257de0"}
MARKERS = {"default": "s", "conv": "D", "glmagnostic": "o"}
SIZES = {"default": 55, "conv": 130, "glmagnostic": 45}  # ties stay visible

TREE_REG = {"max_depth": [3, 5, 8, None], "min_samples_leaf": randint(1, 40),
            "max_features": uniform(0.2, 0.8)}
TREE_CLF = {"max_depth": [2, 4, 8, None], "min_samples_leaf": randint(1, 30),
            "max_features": uniform(0.1, 0.9)}
HGB = {"learning_rate": loguniform(0.01, 0.5), "max_leaf_nodes": randint(4, 64),
       "min_samples_leaf": randint(5, 60), "l2_regularization": loguniform(1e-3, 10),
       "max_iter": randint(20, 300)}

REGRESSORS = {
    "RandomForest": (RandomForestRegressor(n_estimators=200, random_state=SEED), TREE_REG),
    "ExtraTrees": (ExtraTreesRegressor(n_estimators=200, random_state=SEED), TREE_REG),
    "HistGB": (HistGradientBoostingRegressor(random_state=SEED), HGB),
}
CLASSIFIERS = {
    "RandomForest": (RandomForestClassifier(n_estimators=200, random_state=SEED), TREE_CLF),
    "ExtraTrees": (ExtraTreesClassifier(n_estimators=200, random_state=SEED), TREE_CLF),
    "HistGB": (HistGradientBoostingClassifier(random_state=SEED), HGB),
}


def timed(func, *args, **kwargs):
    """Return ``(func(*args, **kwargs), elapsed seconds)``."""
    start = perf_counter()
    out = func(*args, **kwargs)
    return out, perf_counter() - start


def split3(X, y, stratify=False):
    """60 / 20 / 20 train / calibration / test split."""
    s = y if stratify else None
    X_tmp, X_test, y_tmp, y_te = train_test_split(X, y, test_size=0.2,
                                                random_state=SEED, stratify=s)
    s = y_tmp if stratify else None
    X_train, X_calibration, y_train, y_calibration = train_test_split(X_tmp, y_tmp, test_size=0.25,
                                              random_state=SEED, stratify=s)
    return X_train, X_calibration, X_test, y_train, y_calibration, y_te


def conventional_selection(obj, space, scoring, X_train, y_train, X_calibration, y_calibration):
    """Same candidates as glmagnostic, selected by ``scoring`` on calibration."""
    X = np.vstack([X_train, X_calibration])
    y = np.concatenate([y_train, y_calibration])
    fold = PredefinedSplit(np.r_[-np.ones(len(y_train)), np.zeros(len(y_calibration))])
    rs = RandomizedSearchCV(obj, space, n_iter=N_ITER, scoring=scoring, cv=fold,
                            refit=False, random_state=SEED).fit(X, y)
    return clone(obj).set_params(**rs.best_params_).fit(X_train, y_train)


def regression(name, X, y, family):
    rows = []
    X_train, X_calibration, X_test, y_train, y_calibration, y_te = split3(X, y)
    for est_name, (obj, space) in REGRESSORS.items():
        print(f"Fitting GLMAgnosticRegressor({est_name}) ...")
        gla = GLMAgnosticRegressor(obj, family=family, param_distributions=space,
                                   n_iter=N_ITER, seed=SEED)
        _, gla_time = timed(gla.fit, X_train, y_train,
                            X_calib=X_calibration, y_calib=y_calibration)
        print("Elapsed", gla_time)
        print("Benchmarking with other methods...")
        fitted = {
            "default": timed(clone(obj).fit, X_train, y_train),
            "conv": timed(conventional_selection, obj, space, "neg_mean_squared_error",
                          X_train, y_train, X_calibration, y_calibration),
            "glmagnostic": (gla.estimator_, gla_time),
        }
        print(f"Inference for GLMAgnosticRegressor({est_name}) ...")
        for how, (est, fit_time) in fitted.items():
            dist = FAMILIES[family]()
            mu, predict_time = timed(est.predict, X_test)
            rows.append({"dataset": name, "family": family, "estimator": est_name,
                         "selection": how,
                         "test_loglik/n": dist.loglik(y_te, mu) / len(y_te),
                         "test_RMSE": mean_squared_error(y_te, mu) ** 0.5,
                         "fit_time_s": fit_time, "predict_time_s": predict_time})
        print("Elapsed", sum(row["predict_time_s"] for row in rows[-len(fitted):]))
    return rows


def classification(name, X, y):
    rows = []
    X_train, X_calibration, X_test, y_train, y_calibration, y_te = split3(X, y, stratify=True)
    for est_name, (obj, space) in CLASSIFIERS.items():
        print(f"Fitting GLMAgnosticClassifier({est_name}) ...")
        gla = GLMAgnosticClassifier(obj, param_distributions=space,
                                    n_iter=N_ITER, seed=SEED)
        _, gla_time = timed(gla.fit, X_train, y_train,
                            X_calib=X_calibration, y_calib=y_calibration)
        print("Elapsed", gla_time)
        print("Benchmarking with other methods...")
        fitted = {
            "default": timed(clone(obj).fit, X_train, y_train),
            "conv": timed(conventional_selection, obj, space, "accuracy",
                          X_train, y_train, X_calibration, y_calibration),
            "glmagnostic": (gla.estimator_, gla_time),
        }
        print(f"Inference for GLMAgnosticClassifier({est_name}) ...")
        for how, (est, fit_time) in fitted.items():
            p, predict_time = timed(est.predict_proba, X_test)
            ll = Categorical(labels=est.classes_).loglik(y_te, p)
            rows.append({"dataset": name, "family": "categorical",
                         "estimator": est_name, "selection": how,
                         "test_loglik/n": ll / len(y_te),
                         "test_accuracy": accuracy_score(y_te, est.predict(X_test)),
                         "fit_time_s": fit_time, "predict_time_s": predict_time})
        print("Elapsed", sum(row["predict_time_s"] for row in rows[-len(fitted):]))
    return rows


def finite_difference_demo():
    """Continuous hyperparameters optimised by L-BFGS-B (finite differences)."""
    X, y = load_diabetes(return_X_y=True)
    X_train, X_calibration, X_test, y_train, y_calibration, y_te = split3(X, y)
    obj = make_pipeline(StandardScaler(), KernelRidge(kernel="rbf"))
    space = {"kernelridge__alpha": (1e-3, 10.0, "log"),
             "kernelridge__gamma": (1e-4, 1.0, "log")}
    out = []
    for method in ("L-BFGS-B", "Nelder-Mead", "Powell"):
        print(f"Fitting {method} in finite_difference_demo() ...")
        gla = GLMAgnosticRegressor(obj, family="gamma", param_distributions=space,
                                   method=method, n_iter=60)
        _, fit_time = timed(gla.fit, X_train, y_train,
                            X_calib=X_calibration, y_calib=y_calibration)
        print("Elapsed", fit_time)
        out.append({"method": method, "evals": len(gla.results_), "fit_time_s": fit_time,
                    "calib_loglik/n": gla.best_score_ / len(y_calibration),
                    "test_loglik/n": gla.loglik(X_test, y_te) / len(y_te),
                    **{k.split("__")[1]: round(v, 5) for k, v in gla.best_params_.items()}})
    return pd.DataFrame(out)


def plot(res, metric, title, path, log=False):
    """One panel per dataset, one row per estimator, one marker per method."""
    groups = list(res.groupby(["dataset", "family"], sort=False))
    fig, axes = plt.subplots(2, 3, figsize=(11, 5), sharex=log, sharey=True,
                             layout="constrained")
    for ax, ((dataset, family), g) in zip(axes.flat, groups):
        piv = g.pivot(index="estimator", columns="selection", values=metric)
        ax.hlines(piv.index, piv.min(axis=1), piv.max(axis=1), color="#d9d9d9", zorder=1)
        for how, color in COLORS.items():
            ax.scatter(piv[how], piv.index, s=SIZES[how], color=color, marker=MARKERS[how],
                       edgecolor="white", label=how, zorder=2)
        ax.set_title(f"{dataset} ({family})", fontsize=10)
        if log:
            ax.set_xscale("log")
            ax.xaxis.set_major_formatter("{x:g}")
        else:
            ax.locator_params(axis="x", nbins=5)
        ax.margins(x=0.1, y=0.25)
        ax.grid(axis="x", color="#eeeeee")
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
    fig.suptitle(title)
    fig.legend(*axes.flat[0].get_legend_handles_labels(), ncol=3, frameon=False,
               loc="outside lower center")
    plt.show()
    #fig.savefig(path, dpi=150)
    #plt.close(fig)


if __name__ == "__main__":

    pd.set_option("display.width", 200, "display.precision", 4)
    
    rows = []

    start = perf_counter()

    Xd, yd = load_diabetes(return_X_y=True)
    print("\n\n Fitting diabetes dataset with 'gaussian' family...")
    rows += regression("diabetes", Xd, yd, "gaussian")
    print("\n\n Fitting diabetes dataset with 'gamma' family...")
    rows += regression("diabetes", Xd, yd, "gamma")
    print("\n\n Fitting diabetes dataset with 'inverse_gaussian' family...")
    rows += regression("diabetes", Xd, yd, "inverse_gaussian")

    print("Elapsed", perf_counter() - start)

    for name, loader in [("breast_cancer", load_breast_cancer),
                         ("wine", load_wine), ("digits", load_digits)]:
        print(f"\n\n Fitting {name}...")
        rows += classification(name, *loader(return_X_y=True))

    res = pd.DataFrame(rows)
    res.to_csv("results_sklearn_datasets.csv", index=False)
    print(res.to_string(index=False))
    print("\nWins (test loglik) of glmagnostic vs conventional selection:")

    piv = res.pivot_table(index=["dataset", "family", "estimator"],
                          columns="selection", values="test_loglik/n")
    print(f"{(piv['glmagnostic'] >= piv['conv'] - 1e-12).sum()} / {len(piv)}")
    print("\nFinite-difference / derivative-free optimisation (KernelRidge, Gamma):")
    opt = finite_difference_demo()
    opt.to_csv("results_optimizers.csv", index=False)
    print(opt.to_string(index=False))

    plot(res, "test_loglik/n", "Test log-likelihood per observation (higher is better)",
         "test_loglik.png")
    plot(res, "fit_time_s", "Fit time in seconds (log scale, lower is better)",
         "fit_time.png", log=True)
