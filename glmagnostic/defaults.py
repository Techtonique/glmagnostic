"""Default hyperparameter search spaces for common scikit-learn estimators.

Each space is ``{name: (low, high)}`` or ``(low, high, "log")``; parameters
whose bounds are both ``int`` are integers. The same format serves random
search (converted with :func:`to_distributions`) and ``scipy.optimize``.
"""

from scipy.stats import loguniform, randint, uniform

_TREE = {"max_depth": (2, 30), "min_samples_leaf": (1, 50),
         "max_features": (0.1, 1.0)}
_GB = {"learning_rate": (0.01, 0.3, "log"), "n_estimators": (50, 500),
       "max_depth": (2, 8), "min_samples_leaf": (1, 50), "subsample": (0.5, 1.0)}
_HGB = {"learning_rate": (0.01, 0.3, "log"), "max_iter": (50, 500),
        "max_leaf_nodes": (8, 64), "min_samples_leaf": (5, 200),
        "l2_regularization": (1e-4, 10.0, "log")}
_KNN = {"n_neighbors": (1, 50)}
_MLP = {"alpha": (1e-6, 1e-1, "log"), "learning_rate_init": (1e-4, 1e-2, "log")}

DEFAULT_SPACES = {
    "RandomForestRegressor": _TREE, "RandomForestClassifier": _TREE,
    "ExtraTreesRegressor": _TREE, "ExtraTreesClassifier": _TREE,
    "DecisionTreeRegressor": _TREE, "DecisionTreeClassifier": _TREE,
    "GradientBoostingRegressor": _GB, "GradientBoostingClassifier": _GB,
    "HistGradientBoostingRegressor": _HGB, "HistGradientBoostingClassifier": _HGB,
    "KNeighborsRegressor": _KNN, "KNeighborsClassifier": _KNN,
    "MLPRegressor": _MLP, "MLPClassifier": _MLP,
    "KernelRidge": {"alpha": (1e-4, 10.0, "log"), "gamma": (1e-4, 1.0, "log")},
    "Ridge": {"alpha": (1e-4, 1e3, "log")},
    "RidgeClassifier": {"alpha": (1e-4, 1e3, "log")},
    "Lasso": {"alpha": (1e-5, 10.0, "log")},
    "ElasticNet": {"alpha": (1e-5, 10.0, "log"), "l1_ratio": (0.01, 1.0)},
    "LogisticRegression": {"C": (1e-3, 1e3, "log")},
    "SVR": {"C": (1e-2, 1e3, "log"), "gamma": (1e-4, 1.0, "log"),
            "epsilon": (1e-3, 1.0, "log")},
    "SVC": {"C": (1e-2, 1e3, "log"), "gamma": (1e-4, 1.0, "log")},
}


def default_param_space(estimator):
    """Return the default search space (bounds format) for ``estimator``.

    For a :class:`~sklearn.pipeline.Pipeline`, the space of its final step is
    returned with ``"<step>__"`` prefixes. Subclasses of a known estimator
    inherit its space.

    Parameters
    ----------
    estimator : estimator object
        Unfitted scikit-learn estimator or pipeline.

    Returns
    -------
    dict
        ``{name: (low, high)}`` or ``{name: (low, high, "log")}``.

    Raises
    ------
    ValueError
        If no default exists for the estimator.
    """
    if hasattr(estimator, "steps"):
        name, last = estimator.steps[-1]
        return {f"{name}__{k}": v for k, v in default_param_space(last).items()}
    for cls in type(estimator).__mro__:
        if cls.__name__ in DEFAULT_SPACES:
            return dict(DEFAULT_SPACES[cls.__name__])
    raise ValueError(
        f"No default search space for {type(estimator).__name__}; "
        f"pass `param_distributions`. Estimators with defaults: "
        f"{', '.join(sorted(DEFAULT_SPACES))}.")


def to_distributions(space):
    """Convert a bounds-format space to ``scipy.stats`` distributions.

    Parameters
    ----------
    space : dict
        ``{name: (low, high)}`` or ``(low, high, "log")``.

    Returns
    -------
    dict
        ``{name: distribution}`` usable by
        :class:`~sklearn.model_selection.ParameterSampler`.
    """
    out = {}
    for k, (lo, hi, *scale) in space.items():
        if isinstance(lo, int) and isinstance(hi, int):
            out[k] = randint(lo, hi + 1)
        elif scale == ["log"]:
            out[k] = loguniform(lo, hi)
        else:
            out[k] = uniform(lo, hi - lo)
    return out
