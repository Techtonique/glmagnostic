"""Exponential-family log-likelihoods used as calibration criteria."""

import numpy as np
from scipy import optimize, special, stats
from sklearn.metrics import log_loss, mean_tweedie_deviance

_EPS = 1e-10


class Distribution:
    """Base class for a log-likelihood criterion.

    Subclasses implement ``_logpdf(y, mu, phi, w)``. When the family has a
    free dispersion parameter (``has_dispersion = True``) and ``phi`` is
    ``None``, ``phi`` is profiled out by maximum likelihood with
    :func:`scipy.optimize.minimize_scalar`.

    Parameters
    ----------
    phi : float or None, default=None
        Dispersion parameter. ``None`` means estimated by maximum likelihood.
    """

    has_dispersion = True
    positive = True
    y_min = None  # lower bound of the responses, None if unbounded
    y_min_included = True

    def __init__(self, phi=None):
        self.phi = phi

    def check_y(self, y):
        """Raise a ``ValueError`` if ``y`` has values the family cannot take."""
        if self.y_min is None:
            return
        y = np.asarray(y, dtype=float)
        ok = y >= self.y_min if self.y_min_included else y > self.y_min
        if not ok.all():
            sign = ">=" if self.y_min_included else ">"
            raise ValueError(
                f"{type(self).__name__} family requires y {sign} {self.y_min}, but "
                f"{(~ok).sum()} of {y.size} values are not (min(y) = {y.min():g}).")

    def _prepare(self, y, mu, sample_weight):
        self.check_y(y)
        y = np.asarray(y, dtype=float)
        mu = np.asarray(mu, dtype=float)
        if self.positive:
            mu = np.clip(mu, _EPS, None)
        w = np.ones_like(y) if sample_weight is None else np.asarray(sample_weight, float)
        return y, mu, w

    def loglik(self, y, mu, sample_weight=None):
        """Total (weighted) log-likelihood of ``y`` given predicted means ``mu``.

        Parameters
        ----------
        y : array-like of shape (n_samples,)
            Observed responses.
        mu : array-like of shape (n_samples,)
            Predicted conditional means.
        sample_weight : array-like of shape (n_samples,), default=None
            Prior weights (e.g. exposure). The variance is ``phi * V(mu) / w``.

        Returns
        -------
        float
            Log-likelihood (higher is better).
        """
        y, mu, w = self._prepare(y, mu, sample_weight)
        if not self.has_dispersion:
            return float(np.sum(self._logpdf(y, mu, 1.0, w)))
        if self.phi is not None:
            return float(np.sum(self._logpdf(y, mu, self.phi, w)))
        res = optimize.minimize_scalar(
            lambda lp: -np.sum(self._logpdf(y, mu, np.exp(lp), w)),
            bounds=(-20.0, 20.0), method="bounded",
        )
        self.phi_ = float(np.exp(res.x))
        return float(-res.fun)


class Gaussian(Distribution):
    """Normal distribution, ``Var = phi / w``."""

    positive = False

    def _logpdf(self, y, mu, phi, w):
        return stats.norm.logpdf(y, loc=mu, scale=np.sqrt(phi / w))


class Poisson(Distribution):
    """Poisson distribution (``phi = 1``).

    Accepts non-integer rates ``y = counts / exposure`` with
    ``sample_weight = exposure``, as in claim-frequency modelling.
    """

    has_dispersion = False
    y_min = 0

    def _logpdf(self, y, mu, phi, w):
        return w * (special.xlogy(y, mu) - mu) - special.gammaln(w * y + 1)


class Gamma(Distribution):
    """Gamma distribution, ``Var = phi * mu**2 / w``."""

    y_min, y_min_included = 0, False

    def _logpdf(self, y, mu, phi, w):
        a = w / phi
        return stats.gamma.logpdf(y, a=a, scale=mu / a)


class InverseGaussian(Distribution):
    """Inverse Gaussian distribution, ``Var = phi * mu**3 / w``."""

    y_min, y_min_included = 0, False

    def _logpdf(self, y, mu, phi, w):
        lam = w / phi  # shape parameter
        return stats.invgauss.logpdf(y, mu=mu / lam, scale=lam)


class Tweedie(Distribution):
    """Tweedie compound Poisson-Gamma family (quasi-likelihood).

    The Tweedie density has no closed form, so the criterion is the
    quasi log-likelihood ``-sum(w * d(y, mu)) / 2`` (with ``phi = 1``), where
    ``d`` is the unit deviance. Hyperparameter rankings are the same as those
    given by the exact likelihood with a common ``phi``.

    Parameters
    ----------
    power : float, default=1.5
        Tweedie power ``p``, with ``Var = phi * mu**p``.
    """

    has_dispersion = False

    def __init__(self, power=1.5):
        super().__init__(phi=1.0)
        self.power = power

    @property
    def y_min(self):
        return 0 if self.power >= 1 else None

    @property
    def y_min_included(self):
        return self.power < 2

    def loglik(self, y, mu, sample_weight=None):
        y, mu, w = self._prepare(y, mu, sample_weight)
        dev = mean_tweedie_deviance(y, mu, sample_weight=w, power=self.power)
        return float(-0.5 * dev * w.sum())


class Categorical(Distribution):
    """Bernoulli / categorical distribution for classifiers.

    ``mu`` is the ``(n_samples, n_classes)`` output of ``predict_proba``.

    Parameters
    ----------
    labels : array-like, default=None
        Class labels in the column order of ``mu``.
    eps : float, default=1e-5
        Lower bound for probabilities, which are then renormalised. Without
        it, a single zero (common with forests) dominates the likelihood.
    """

    has_dispersion = False

    def __init__(self, labels=None, eps=1e-5):
        super().__init__(phi=1.0)
        self.labels = labels
        self.eps = eps

    def loglik(self, y, mu, sample_weight=None):
        mu = np.clip(mu, self.eps, None)
        mu = mu / mu.sum(axis=1, keepdims=True)
        return float(-log_loss(y, mu, sample_weight=sample_weight,
                               labels=self.labels, normalize=False))


Bernoulli = Categorical

FAMILIES = {
    "gaussian": Gaussian,
    "poisson": Poisson,
    "gamma": Gamma,
    "inverse_gaussian": InverseGaussian,
    "tweedie": Tweedie,
    "bernoulli": Bernoulli,
    "categorical": Categorical,
    "multinomial": Categorical,
}
