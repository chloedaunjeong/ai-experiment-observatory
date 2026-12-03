"""The planned experiment grid: 12 honest runs plus 1 deliberate leakage run.

Edit this list to add your own runs. Write the reason for each change in DECISIONS.md.
"""

# The baseline: the simplest reasonable model. Every candidate must beat it.
BASELINE = ("logistic_regression", {"C": 1.0})

FIRST_THREE = [
    BASELINE,
    ("random_forest", {"n_estimators": 200, "max_depth": 10}),
    ("hist_gradient_boosting", {"learning_rate": 0.1, "max_iter": 200}),
]

GRID = FIRST_THREE + [
    ("logistic_regression", {"C": 1.0, "class_weight": "balanced"}),
    ("logistic_regression", {"C": 0.1, "class_weight": "balanced"}),
    ("logistic_regression", {"C": 10.0, "class_weight": "balanced"}),
    ("random_forest", {"n_estimators": 200, "max_depth": 10, "class_weight": "balanced_subsample"}),
    ("random_forest", {"n_estimators": 400, "max_depth": None, "min_samples_leaf": 5, "class_weight": "balanced_subsample"}),
    ("random_forest", {"n_estimators": 200, "max_depth": 6, "class_weight": "balanced_subsample"}),
    ("hist_gradient_boosting", {"learning_rate": 0.1, "max_iter": 200, "class_weight": "balanced"}),
    ("hist_gradient_boosting", {"learning_rate": 0.05, "max_iter": 400, "class_weight": "balanced"}),
    ("hist_gradient_boosting", {"learning_rate": 0.05, "max_iter": 400, "max_depth": 4, "class_weight": "balanced"}),
]

LEAKAGE_RUN = ("hist_gradient_boosting", {"learning_rate": 0.1, "max_iter": 200, "class_weight": "balanced"})

# Candidates = every grid configuration except the baseline.
CANDIDATES = [run for run in GRID if run != BASELINE]
