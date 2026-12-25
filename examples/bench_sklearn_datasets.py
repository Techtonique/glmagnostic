"""Benchmark glmagnostic on built-in scikit-learn datasets.

For each (dataset, estimator) we compare three ways of choosing the
hyperparameters, all using the same training / calibration / test split:

- ``default``   : estimator defaults (no tuning);
- ``conv``      : same candidates, chosen by conventional score on the
                  calibration set (MSE for regression, accuracy for
                  classification) via ``RandomizedSearchCV`` + ``PredefinedSplit``;
- ``glmagnostic``: same candidates, chosen by calibration log-likelihood.

Test metrics: mean log-likelihood per observation (higher is better) and
the conventional metric.
"""

import warnings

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
from tqdm.auto import tqdm

from glmagnostic import GLMAgnosticClassifier, GLMAgnosticRegressor
from glmagnostic.distributions import FAMILIES, Categorical

warnings.filterwarnings("ignore")
N_ITER, SEED = 25, 123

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


def split3(X, y, stratify=False):
    """60 / 20 / 20 train / calibration / test split."""
    s = y if stratify else None
    X_tmp, X_te, y_tmp, y_te = train_test_split(X, y, test_size=0.2,
                                                random_state=SEED, stratify=s)
    s = y_tmp if stratify else None
    X_tr, X_ca, y_tr, y_ca = train_test_split(X_tmp, y_tmp, test_size=0.25,
                                              random_state=SEED, stratify=s)
    return X_tr, X_ca, X_te, y_tr, y_ca, y_te


def conventional_selection(obj, space, scoring, X_tr, y_tr, X_ca, y_ca):
    """Same candidates as glmagnostic, selected by ``scoring`` on calibration."""
    X = np.vstack([X_tr, X_ca])
    y = np.concatenate([y_tr, y_ca])
    fold = PredefinedSplit(np.r_[-np.ones(len(y_tr)), np.zeros(len(y_ca))])
    rs = RandomizedSearchCV(obj, space, n_iter=N_ITER, scoring=scoring, cv=fold,
                            refit=False, random_state=SEED).fit(X, y)
    return clone(obj).set_params(**rs.best_params_).fit(X_tr, y_tr)


def regression(name, X, y, family):
    rows = []
    X_tr, X_ca, X_te, y_tr, y_ca, y_te = split3(X, y)
    for est_name, (obj, space) in tqdm(REGRESSORS.items(), desc=f"{name} ({family})"):
        gla = GLMAgnosticRegressor(obj, family=family, param_distributions=space,
                                   n_iter=N_ITER, seed=SEED, verbose=1)
        gla.fit(X_tr, y_tr, X_calib=X_ca, y_calib=y_ca)
        fitted = {
            "default": clone(obj).fit(X_tr, y_tr),
            "conv": conventional_selection(obj, space, "neg_mean_squared_error",
                                           X_tr, y_tr, X_ca, y_ca),
            "glmagnostic": gla.estimator_,
        }
        for how, est in fitted.items():
            dist = FAMILIES[family]()
            mu = est.predict(X_te)
            rows.append({"dataset": name, "family": family, "estimator": est_name,
                         "selection": how,
                         "test_loglik/n": dist.loglik(y_te, mu) / len(y_te),
                         "test_RMSE": mean_squared_error(y_te, mu) ** 0.5})
    return rows


def classification(name, X, y):
    rows = []
    X_tr, X_ca, X_te, y_tr, y_ca, y_te = split3(X, y, stratify=True)
    for est_name, (obj, space) in tqdm(CLASSIFIERS.items(), desc=name):
        gla = GLMAgnosticClassifier(obj, param_distributions=space,
                                    n_iter=N_ITER, seed=SEED, verbose=1)
        gla.fit(X_tr, y_tr, X_calib=X_ca, y_calib=y_ca)
        fitted = {
            "default": clone(obj).fit(X_tr, y_tr),
            "conv": conventional_selection(obj, space, "accuracy",
                                           X_tr, y_tr, X_ca, y_ca),
            "glmagnostic": gla.estimator_,
        }
        for how, est in fitted.items():
            p = est.predict_proba(X_te)
            ll = Categorical(labels=est.classes_).loglik(y_te, p)
            rows.append({"dataset": name, "family": "categorical",
                         "estimator": est_name, "selection": how,
                         "test_loglik/n": ll / len(y_te),
                         "test_accuracy": accuracy_score(y_te, est.predict(X_te))})
    return rows


def finite_difference_demo():
    """Continuous hyperparameters optimised by L-BFGS-B (finite differences)."""
    X, y = load_diabetes(return_X_y=True)
    X_tr, X_ca, X_te, y_tr, y_ca, y_te = split3(X, y)
    obj = make_pipeline(StandardScaler(), KernelRidge(kernel="rbf"))
    space = {"kernelridge__alpha": (1e-3, 10.0, "log"),
             "kernelridge__gamma": (1e-4, 1.0, "log")}
    out = []
    for method in tqdm(("L-BFGS-B", "Nelder-Mead", "Powell"), desc="scipy methods"):
        gla = GLMAgnosticRegressor(obj, family="gamma", param_distributions=space,
                                   method=method, n_iter=60, verbose=1)
        gla.fit(X_tr, y_tr, X_calib=X_ca, y_calib=y_ca)
        out.append({"method": method, "evals": len(gla.results_),
                    "calib_loglik/n": gla.best_score_ / len(y_ca),
                    "test_loglik/n": gla.loglik(X_te, y_te) / len(y_te),
                    **{k.split("__")[1]: round(v, 5) for k, v in gla.best_params_.items()}})
    return pd.DataFrame(out)


if __name__ == "__main__":
    pd.set_option("display.width", 200, "display.precision", 4)
    rows = []
    Xd, yd = load_diabetes(return_X_y=True)
    rows += regression("diabetes", Xd, yd, "gaussian")
    rows += regression("diabetes", Xd, yd, "gamma")
    rows += regression("diabetes", Xd, yd, "inverse_gaussian")
    for name, loader in [("breast_cancer", load_breast_cancer),
                         ("wine", load_wine), ("digits", load_digits)]:
        rows += classification(name, *loader(return_X_y=True))
    res = pd.DataFrame(rows)
    res.to_csv("results_sklearn_datasets.csv", index=False)
    print(res.to_string(index=False))
    print("\nWins (test loglik) of glmagnostic vs conventional selection:")
    piv = res.pivot_table(index=["dataset", "family", "estimator"],
                          columns="selection", values="test_loglik/n")
    print(f"{(piv['glmagnostic'] >= piv['conv'] - 1e-12).sum()} / {len(piv)}")
    print("\nFinite-difference / derivative-free optimisation (KernelRidge, Gamma):")
    print(finite_difference_demo().to_string(index=False))
