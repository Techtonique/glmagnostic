import pickle

import numpy as np
import pytest
from scipy.stats import norm
from sklearn.datasets import load_diabetes
from sklearn.linear_model import Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeClassifier

from glmagnostic import (Categorical, Gaussian, GLMAgnosticClassifier,
                         GLMAgnosticRegressor)

X, y = load_diabetes(return_X_y=True)
GRID = {"alpha": np.logspace(-3, 3, 200)}


@pytest.mark.parametrize("method", ["Nelder-Mead", "L-BFGS-B", "Powell"])
@pytest.mark.parametrize("low", [1e-3, 1e-4])  # optimum at a bound, near a bound
def test_continuous_search_reaches_the_grid_optimum(method, low):
    reg = GLMAgnosticRegressor(Ridge(), method=method,
                               param_distributions={"alpha": (low, 1e3, "log")})
    grid = GLMAgnosticRegressor(
        Ridge(), param_distributions={"alpha": np.geomspace(low, 1e3, 200)}, n_iter=200)
    assert reg.fit(X, y).best_score_ > grid.fit(X, y).best_score_ - 1e-3


@pytest.mark.parametrize("space", [(1, 61), (1, 61, "log")])
def test_finite_differences_move_integers(space):
    reg = GLMAgnosticRegressor(KNeighborsRegressor(), method="L-BFGS-B",
                               param_distributions={"n_neighbors": space})
    reg.fit(X, y)
    assert reg.best_score_ > reg.results_[0]["loglik"]


def test_new_data_do_not_change_the_dispersion():
    reg = GLMAgnosticRegressor(Ridge(), param_distributions=GRID)
    reg.fit(X[:300], y[:300], X_calib=X[300:400], y_calib=y[300:400])
    phi = np.mean((y[300:400] - reg.predict(X[300:400])) ** 2)
    expected = norm.logpdf(y[400:], reg.predict(X[400:]), phi ** 0.5).sum()
    assert np.isclose(reg.loglik(X[400:], y[400:]), expected, rtol=1e-5)
    assert np.isclose(reg.loglik(X[300:400], y[300:400]), reg.best_score_)


def test_family_still_estimates_the_dispersion_of_any_prediction():
    reg = GLMAgnosticRegressor(Ridge(), param_distributions=GRID).fit(X, y)
    assert np.isclose(reg.family_.loglik(y, y / 2), Gaussian().loglik(y, y / 2))


def test_zero_probabilities_are_bounded():
    p = np.array([[1.0, 0.0], [0.5, 0.5]])
    ll = Categorical(labels=[0, 1]).loglik([1, 0], p)
    assert np.isclose(ll, np.log(1e-5 / (1 + 1e-5)) + np.log(0.5))


def test_rare_classes_are_in_the_training_set():
    labels = np.repeat([0, 1, 2], [100, 100, 2])
    Z = np.random.default_rng(0).normal(size=(202, 3))
    for seed in range(20):
        clf = GLMAgnosticClassifier(DecisionTreeClassifier(random_state=0),
                                    {"max_depth": [2]}, n_iter=1, seed=seed)
        assert clf.fit(Z, labels).predict_proba(Z).shape == (202, 3)


@pytest.mark.parametrize("family, bad", [("gamma", 0), ("inverse_gaussian", 0),
                                         ("poisson", -1), ("tweedie", -1)])
def test_responses_outside_the_family_are_rejected(family, bad):
    y_bad = np.where(np.arange(len(y)) == 0, bad, y)
    reg = GLMAgnosticRegressor(Ridge(), family=family, param_distributions=GRID)
    with pytest.raises(ValueError, match="requires y"):
        reg.fit(X, y_bad)
    with pytest.raises(ValueError, match="requires y"):
        reg.fit(X, y, X_calib=X, y_calib=y_bad)


@pytest.mark.parametrize("family", ["poisson", "tweedie"])
def test_zero_responses_are_valid_for_counts_and_tweedie(family):
    y_zero = np.where(np.arange(len(y)) % 3 == 0, 0, y)
    reg = GLMAgnosticRegressor(Ridge(), family=family, param_distributions=GRID)
    assert np.isfinite(reg.fit(X, y_zero).best_score_)


@pytest.mark.parametrize("family", ["normal", "categorical"])
def test_unknown_family_lists_the_valid_ones(family):
    with pytest.raises(ValueError, match="gaussian.*poisson.*gamma"):
        GLMAgnosticRegressor(Ridge(), family=family).fit(X, y)


class NaNRidge(Ridge):
    def predict(self, X):
        return np.full(len(X), np.nan)


def test_no_usable_candidate_is_an_error():
    with pytest.raises(ValueError, match="No candidate"):
        GLMAgnosticRegressor(NaNRidge(), param_distributions=GRID).fit(X, y)


@pytest.mark.parametrize("method", ["random", "Powell", "Nelder-Mead", "L-BFGS-B"])
def test_progress_bar(method, capsys):
    space = {"alpha": [0.1, 1.0, 10.0] if method == "random" else (0.1, 10.0)}
    reg = GLMAgnosticRegressor(Ridge(), param_distributions=space, method=method)
    reg.fit(X, y)
    assert capsys.readouterr().err == ""
    pickle.loads(pickle.dumps(reg.set_params(verbose=1).fit(X, y)))
    err = capsys.readouterr().err
    assert "best=" in err
    if method == "random":  # the grid is smaller than n_iter
        assert "3/3" in err
