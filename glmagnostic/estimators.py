"""Likelihood-calibrated wrappers around arbitrary scikit-learn estimators."""

from copy import copy

import numpy as np
from scipy import optimize
from sklearn.base import (BaseEstimator, ClassifierMixin, MetaEstimatorMixin,
                          RegressorMixin, clone)
from sklearn.model_selection import ParameterSampler, train_test_split
from sklearn.utils.validation import check_is_fitted, has_fit_parameter
from tqdm.auto import tqdm

from .defaults import default_param_space, to_distributions
from .distributions import FAMILIES, Categorical, Distribution, Tweedie


class GLMAgnostic(MetaEstimatorMixin, BaseEstimator):
    """Base class: fit ``obj`` on training data, select its hyperparameters
    by maximising a log-likelihood on a separate calibration set.

    Parameters
    ----------
    obj : estimator object
        Any scikit-learn compatible estimator (``fit`` / ``predict`` or
        ``predict_proba``). It keeps its own training loss.
    family : str or Distribution
        Likelihood used for calibration.
    param_distributions : dict or None
        Search space. ``None`` uses the default space of ``obj`` (see
        :func:`glmagnostic.defaults.default_param_space`).

        - ``method="random"``: as in :class:`~sklearn.model_selection.ParameterSampler`
          (lists or ``scipy.stats`` distributions).
        - other methods: ``{name: (low, high)}`` or ``(low, high, "log")``.
          Parameters whose bounds are both ``int`` are rounded.
    n_iter : int, default=20
        Random search: number of candidates. Otherwise: evaluation budget
        passed to :func:`scipy.optimize.minimize`, which may stop earlier or
        exceed it (e.g. ``"L-BFGS-B"``, because of finite differences).
    method : str, default="random"
        ``"random"`` or any :func:`scipy.optimize.minimize` method, e.g.
        ``"L-BFGS-B"`` (finite-difference gradients), ``"Nelder-Mead"``,
        ``"Powell"``.
    calibration_size : float, default=0.3
        Fraction of ``X`` held out for calibration when ``X_calib`` is not
        given to :meth:`fit`.
    verbose : int, default=1
        0: silent. 1: ``tqdm`` progress bar, with the best log-likelihood so
        far. 2: progress bar and one line per evaluation.
    seed : int, default=123
        Random seed (calibration split and random search).

    Attributes
    ----------
    estimator_ : estimator
        ``obj`` refitted on the training data with ``best_params_``.
    best_params_ : dict
        Hyperparameters maximising the calibration log-likelihood.
    param_space_ : dict
        Search space actually used.
    best_score_ : float
        Calibration log-likelihood of ``estimator_``.
    results_ : list of dict
        Every evaluated ``params`` and its calibration ``loglik``.
    family_ : Distribution
        Likelihood object used for calibration.
    phi_ : float or None
        Dispersion of ``estimator_``, estimated on the calibration set.
    """

    def __init__(self, obj, family, param_distributions, n_iter=20,
                 method="random", calibration_size=0.3, verbose=1, seed=123):
        self.obj = obj
        self.family = family
        self.param_distributions = param_distributions
        self.n_iter = n_iter
        self.method = method
        self.calibration_size = calibration_size
        self.verbose = verbose
        self.seed = seed

    # -- hooks -------------------------------------------------------------
    def _make_family(self):
        if isinstance(self.family, Distribution):
            return self.family
        valid = [k for k, v in FAMILIES.items() if v is not Categorical]
        if self.family not in valid:
            raise ValueError(f"Unknown family {self.family!r}. Choose one of {valid}, "
                             "or pass a Distribution instance.")
        return FAMILIES[self.family]()

    def _predict_mean(self, est, X):
        return est.predict(X)

    def _stratify(self, y):
        return None

    # -- core engine -------------------------------------------------------
    def _fit_one(self, params, X, y, w):
        est = clone(self.obj).set_params(**params)
        if w is not None and has_fit_parameter(est, "sample_weight"):
            return est.fit(X, y, sample_weight=w)
        return est.fit(X, y)

    def _evaluate(self, params, X, y, w, Xc, yc, wc):
        est = self._fit_one(params, X, y, w)
        ll = self.family_.loglik(yc, self._predict_mean(est, Xc), wc)
        self.results_.append({"params": params, "loglik": ll})
        best = max(r["loglik"] for r in self.results_)
        self._bar.set_postfix(best=f"{best:.4f}", refresh=False)
        self._bar.update()
        if self.verbose > 1:
            self._bar.write(f"loglik={ll:.4f}  {params}")
        return ll, est

    def _random_search(self, *data):
        best = (-np.inf, None, None)
        for p in ParameterSampler(self.param_space_, self.n_iter,
                                  random_state=self.seed):
            ll, est = self._evaluate(p, *data)
            if ll > best[0]:
                best = (ll, p, est)
        return best

    def _scipy_search(self, *data):
        names = list(self.param_space_)
        specs = [self.param_space_[k] for k in names]
        log = np.array([len(s) > 2 and s[2] == "log" for s in specs])
        is_int = [isinstance(s[0], int) and isinstance(s[1], int) for s in specs]
        lo = np.array([s[0] for s in specs], float)
        hi = np.array([s[1] for s in specs], float)
        lo[log], hi[log] = np.log(lo[log]), np.log(hi[log])
        cache, best = {}, [-np.inf, None, None]

        def to_params(z):
            v = np.where(log, np.exp(z), z)
            return {k: int(round(x)) if i else float(x)
                    for k, x, i in zip(names, v, is_int)}

        def objective(z):
            inside = np.clip(z, lo, hi)
            p = to_params(inside)
            key = tuple(p.values())
            if key not in cache:
                ll, est = self._evaluate(p, *data)
                cache[key] = ll
                if ll > best[0]:
                    best[:] = [ll, p, est]
            return -cache[key] + np.sum(((z - inside) / (hi - lo)) ** 2)

        z0, bounds = (lo + hi) / 2, list(zip(lo, hi))
        if self.method in ("L-BFGS-B", "TNC"):
            # finite-difference step: one unit for integers, else scipy's default
            unit = np.where(log, np.log1p(np.exp(-lo)), 1.0)
            step = np.where(is_int, unit, 1e-8)
            opts = {"maxfun": self.n_iter, "eps": step}
        else:
            opts = {"maxfev": self.n_iter}
        if self.method == "Nelder-Mead":
            # scipy's default first steps are negligible when z0 is close to 0, and
            # its simplex can collapse on bounds: the objective's penalty replaces them
            bounds = None
            opts["initial_simplex"] = np.vstack([z0, z0 + np.diag((hi - lo) / 4)])
        optimize.minimize(objective, z0, method=self.method,
                          bounds=bounds, options=opts)
        return tuple(best)

    def fit(self, X, y, sample_weight=None, X_calib=None, y_calib=None,
            sample_weight_calib=None):
        """Fit candidates on ``(X, y)`` and select by calibration likelihood.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training inputs.
        y : array-like of shape (n_samples,)
            Training responses.
        sample_weight : array-like of shape (n_samples,), default=None
            Weights (e.g. exposure), passed to ``obj.fit`` when supported and
            used in the likelihood.
        X_calib, y_calib : array-like, default=None
            Calibration set. If ``None``, a ``calibration_size`` fraction of
            ``(X, y)`` is held out.
        sample_weight_calib : array-like, default=None
            Calibration weights.

        Returns
        -------
        self : object
            Fitted estimator.
        """
        self.family_ = self._make_family()
        self.family_.check_y(y if X_calib is None else y_calib)
        if X_calib is None:
            arrays = [X, y] + ([] if sample_weight is None else [sample_weight])
            parts = train_test_split(*arrays, test_size=self.calibration_size,
                                     random_state=self.seed,
                                     stratify=self._stratify(y))
            X, X_calib, y, y_calib = parts[:4]
            if sample_weight is not None:
                sample_weight, sample_weight_calib = parts[4:]
        self.results_ = []
        self.param_space_ = self.param_distributions
        if self.param_space_ is None:
            space = default_param_space(self.obj)
            self.param_space_ = (to_distributions(space)
                                 if self.method == "random" else space)
        data = (X, y, sample_weight, X_calib, y_calib, sample_weight_calib)
        search = self._random_search if self.method == "random" else self._scipy_search
        # scipy methods may stop before or after n_iter: no known total
        total = (len(ParameterSampler(self.param_space_, self.n_iter))
                 if self.method == "random" else None)
        try:
            with tqdm(total=total, desc=type(self.obj).__name__, unit="fit",
                      leave=None, disable=not self.verbose) as self._bar:
                self.best_score_, self.best_params_, self.estimator_ = search(*data)
        finally:
            del self._bar  # keeps the fitted object picklable
        if self.estimator_ is None:
            del self.estimator_
            raise ValueError("No candidate has a finite calibration log-likelihood. "
                             "Check y, the predictions of obj and the search space.")
        self.phi_ = self.family_.phi
        if self.family_.has_dispersion and self.phi_ is None:
            self.loglik(X_calib, y_calib, sample_weight_calib)
            self.phi_ = self.family_.phi_
        return self

    def loglik(self, X, y, sample_weight=None):
        """Log-likelihood of ``(X, y)`` under the fitted model.

        The dispersion is ``phi_``, estimated on the calibration set.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Inputs.
        y : array-like of shape (n_samples,)
            Responses.
        sample_weight : array-like of shape (n_samples,), default=None
            Weights.

        Returns
        -------
        float
            Total log-likelihood.
        """
        check_is_fitted(self, "estimator_")
        family = self.family_
        if self.phi_ is not None:
            family = copy(family)
            family.phi = self.phi_
        return family.loglik(y, self._predict_mean(self.estimator_, X),
                             sample_weight)


class GLMAgnosticRegressor(RegressorMixin, GLMAgnostic):
    """Regression estimator calibrated by an exponential-family likelihood.

    ``obj.predict(X)`` is read as ``E[Y | X]`` under ``family``.

    Parameters
    ----------
    obj : estimator object
        Any scikit-learn regressor.
    family : {"gaussian", "poisson", "gamma", "inverse_gaussian", "tweedie"} \
            or Distribution, default="gaussian"
        Calibration likelihood.
    param_distributions : dict, default=None
        See :class:`GLMAgnostic`. ``None`` uses defaults for ``obj``.
    power : float, default=1.5
        Tweedie power, used only when ``family="tweedie"``.
    n_iter, method, calibration_size, verbose, seed
        See :class:`GLMAgnostic`.

    Examples
    --------
    >>> from sklearn.ensemble import RandomForestRegressor
    >>> from scipy.stats import randint
    >>> reg = GLMAgnosticRegressor(RandomForestRegressor(), family="poisson",
    ...     param_distributions={"min_samples_leaf": randint(1, 50)})
    >>> reg.fit(X, y).predict(X)  # doctest: +SKIP
    """

    def __init__(self, obj, family="gaussian", param_distributions=None,
                 power=1.5, n_iter=20, method="random", calibration_size=0.3,
                 verbose=1, seed=123):
        super().__init__(obj, family, param_distributions, n_iter, method,
                         calibration_size, verbose, seed)
        self.power = power

    def _make_family(self):
        if self.family == "tweedie":
            return Tweedie(power=self.power)
        return super()._make_family()

    def predict(self, X):
        """Predict conditional means.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Inputs.

        Returns
        -------
        ndarray of shape (n_samples,)
            Predicted ``E[Y | X]``.
        """
        check_is_fitted(self, "estimator_")
        return self.estimator_.predict(X)


class GLMAgnosticClassifier(ClassifierMixin, GLMAgnostic):
    """Classifier calibrated by the Bernoulli / categorical likelihood.

    Parameters
    ----------
    obj : estimator object
        Any scikit-learn classifier with ``predict_proba``.
    param_distributions : dict, default=None
        See :class:`GLMAgnostic`. ``None`` uses defaults for ``obj``.
    n_iter, method, calibration_size, verbose, seed
        See :class:`GLMAgnostic`.
    """

    def __init__(self, obj, param_distributions=None, n_iter=20,
                 method="random", calibration_size=0.3, verbose=1, seed=123):
        super().__init__(obj, "categorical", param_distributions, n_iter,
                         method, calibration_size, verbose, seed)

    def _make_family(self):
        return Categorical(labels=self.classes_)

    def _predict_mean(self, est, X):
        return est.predict_proba(X)

    def _stratify(self, y):
        # impossible if a class has a single observation
        return y if np.unique(y, return_counts=True)[1].min() > 1 else None

    def fit(self, X, y, **kwargs):
        self.classes_ = np.unique(y)
        return super().fit(X, y, **kwargs)

    fit.__doc__ = GLMAgnostic.fit.__doc__

    def predict_proba(self, X):
        """Predict class probabilities.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Inputs.

        Returns
        -------
        ndarray of shape (n_samples, n_classes)
            Class probabilities, columns ordered as ``classes_``.
        """
        check_is_fitted(self, "estimator_")
        return self.estimator_.predict_proba(X)

    def predict(self, X):
        """Predict class labels.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Inputs.

        Returns
        -------
        ndarray of shape (n_samples,)
            Predicted labels.
        """
        check_is_fitted(self, "estimator_")
        return self.estimator_.predict(X)
