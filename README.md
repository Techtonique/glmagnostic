# glmagnostic

Generalized non-linear models.

![PyPI](https://img.shields.io/pypi/v/glmagnostic)[![PyPI - License](https://img.shields.io/pypi/l/glmagnostic)](https://github.com/Techtonique/glmagnostic/blob/master/LICENSE)[![Downloads](https://pepy.tech/badge/glmagnostic)](https://pepy.tech/project/glmagnostic) [![Documentation](https://img.shields.io/badge/documentation-is_here-green)](https://techtonique.github.io/glmagnostic/)

## Analogy with classical GLMs

A GLM has a **distribution** from the exponential family, a **link** `g`, and free parameters `β`
with `g(E[Y|X]) = Xβ`. The parameters `β` are found by maximising the log-likelihood, often with a
**penalty** (ridge, lasso) to prevent overfitting.

`glmagnostic` keeps the distribution and the likelihood maximisation, but changes what is optimised:

- the **free parameters are the hyperparameters `θ`** of an arbitrary ML estimator. For each `θ`,
  the estimator is fitted on the training set with its own loss, giving `f̂_θ(X) = E[Y|X]`;
- `θ` is chosen by maximising the log-likelihood of `f̂_θ` on a held-out **calibration set**;
- there is **no explicit penalty**: evaluating the likelihood out of sample plays that role.
  An over-flexible `f̂_θ` fits noise in the training data and loses likelihood on the calibration set.

| Classical GLM | glmagnostic |
|---|---|
| `E[Y\|X] = g⁻¹(Xβ)` | `E[Y\|X] = f̂_θ(X)`, any estimator fitted on the training set (no link needed) |
| Free parameters: coefficients `β` | Free parameters: hyperparameters `θ` (e.g. a tree's `max_depth`, a booster's `learning_rate`) |
| `β̂ = argmax` log-likelihood **+ penalty**, on training data | `θ̂ = argmax` log-likelihood, on the **calibration set** |
| Overfitting controlled by the penalty term | Overfitting controlled by the hold-out set (implicit penalty) |
| Optimised by IRLS / Newton (analytical gradients) | Optimised by random search, finite differences or derivative-free methods; `n_iter` sets the budget |
| Family: Gaussian, Poisson, Gamma, Inverse Gaussian, Tweedie, Binomial, Multinomial | Same families, chosen with `family=` |
| Dispersion `φ` estimated from residuals | `φ` profiled by maximum likelihood on the calibration set |
| Prior weights / exposure | `sample_weight` (e.g. `y = ClaimNb / Exposure`, `w = Exposure`) |
| Deviance / log-likelihood for model comparison | `best_score_`, `loglik(X, y)` |

Because `θ ↦ f̂_θ` is treated as a black box, the estimator never needs analytical derivatives of
the log-likelihood. A random forest trained on squared error, with its hyperparameters fitted by
Poisson likelihood, plays the role of a Poisson GLM whose `Xβ` has been replaced by a forest.

With a Gaussian family and estimated `φ`, maximising the log-likelihood is equivalent to minimising
MSE, so `family="gaussian"` reproduces ordinary MSE-based tuning, just as a Gaussian GLM reduces
to least squares.

## How it works

1. Fit `obj` on the training set with its usual objective.
2. Read `obj.predict` (or `predict_proba`) as the conditional mean of a chosen distribution.
3. Pick hyperparameters that maximise that distribution's log-likelihood on a separate calibration set.

```python
from scipy.stats import randint, loguniform
from sklearn.ensemble import HistGradientBoostingRegressor
from glmagnostic import GLMAgnosticRegressor

reg = GLMAgnosticRegressor(
    HistGradientBoostingRegressor(),          # trained with squared error
    family="poisson",                         # calibrated with Poisson likelihood
    param_distributions={"learning_rate": loguniform(0.01, 0.3),
                         "min_samples_leaf": randint(20, 500)},
    n_iter=20,
)
reg.fit(X, y, sample_weight=exposure)          # or X_calib=..., y_calib=...
reg.predict(X_new); reg.best_params_; reg.loglik(X_test, y_test)
```

## Families and search

Families: `gaussian`, `poisson`, `gamma`, `inverse_gaussian`, `tweedie` (quasi-likelihood, `power=`),
and `GLMAgnosticClassifier` for `bernoulli` / `categorical`. Dispersion `phi` is profiled by MLE
on the calibration set, then kept for new data.

Search: `method="random"` (`ParameterSampler`), or any `scipy.optimize.minimize` method
(`"L-BFGS-B"` = finite-difference gradients, `"Nelder-Mead"`, `"Powell"`) with
`param_distributions={"alpha": (1e-3, 10.0, "log"), ...}`.

Progress: `verbose=1` shows a `tqdm` bar with the best log-likelihood so far, for every `method`;
`verbose=2` also prints each evaluation.

Default search spaces: with `param_distributions=None`, a default space is used for common
scikit-learn estimators (random forests, extra trees, decision trees, gradient boosting,
`HistGradientBoosting*`, `KernelRidge`, `Ridge`, `Lasso`, `ElasticNet`, `LogisticRegression`,
`SVR`/`SVC`, k-NN, MLP), including as the last step of a `Pipeline`. It works with every `method`.

```python
GLMAgnosticRegressor(RandomForestRegressor(), family="gamma").fit(X, y)
GLMAgnosticClassifier(make_pipeline(StandardScaler(), LogisticRegression()), method="Powell").fit(X, y)
default_param_space(RandomForestRegressor())   # inspect; fitted space in `param_space_`
```

Benchmarks: [`examples/bench_sklearn_datasets.py`](examples/bench_sklearn_datasets.py), [`examples/bench_insurance_claims.py`](examples/bench_insurance_claims.py).
