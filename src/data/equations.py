
"""
Central equation registry for the Grokked Surrogates project.

This module:
- Defines candidate mathematical equations.
- Stores equation metadata and valid input domains.
- Evaluates equations on NumPy input arrays.
- Validates equation definitions and outputs.

Input convention:
    X has shape (N, D), where:
        N = number of samples
        D = number of input variables

Output convention:
    y has shape (N,)
"""

from dataclasses import dataclass
from typing import Callable

import numpy as np


# ============================================================
# 1. Equation structure
# ============================================================

@dataclass(frozen=True)
class Equation:
    id: str
    expression: str
    function: Callable
    variables: tuple
    domain: tuple
    family: str
    difficulty: str
    description: str = ""

    @property
    def dimension(self):
        return len(self.variables)


# ============================================================
# 2. Polynomial equations
# ============================================================

def poly_001(X):
    x = X[:, 0]
    return x**2 + 2*x + 1


def poly_002(X):
    x = X[:, 0]
    return x**3 - x


def poly_003(X):
    x = X[:, 0]
    return x**4 + 2*x**2 + 1


def poly_004(X):
    x = X[:, 0]
    return 2*x**2 - 3*x + 1


def poly_005(X):
    x = X[:, 0]
    return x**5 - 2*x**3 + x


def poly_006(X):
    x = X[:, 0]
    return x**3 + 2*x**2 - x + 3


# ============================================================
# 3. Trigonometric equations
# ============================================================

def trig_001(X):
    x = X[:, 0]
    return np.sin(x)


def trig_002(X):
    x = X[:, 0]
    return np.cos(x) + 0.5*x


def trig_003(X):
    x = X[:, 0]
    return np.sin(2*x)


def trig_004(X):
    x = X[:, 0]
    return np.sin(x) + np.cos(x)


def trig_005(X):
    x = X[:, 0]
    return np.sin(x**2)


# ============================================================
# 4. Exponential equations
# ============================================================

def exp_001(X):
    x = X[:, 0]
    return np.exp(x)


def exp_002(X):
    x = X[:, 0]
    return np.exp(-x)


def exp_003(X):
    x = X[:, 0]
    return 2**x


def exp_004(X):
    x = X[:, 0]
    return np.exp(0.5*x)


def exp_005(X):
    x = X[:, 0]
    return np.exp(x**2)


# ============================================================
# 5. Logarithmic equations
# ============================================================

def log_001(X):
    x = X[:, 0]
    return np.log(x)


def log_002(X):
    x = X[:, 0]
    return np.log(1 + x)


def log_003(X):
    x = X[:, 0]
    return np.log(x**2 + 1)


def log_004(X):
    x = X[:, 0]
    return np.log(2*x + 1)


# ============================================================
# 6. Mixed / compositional equations
# ============================================================

def mixed_001(X):
    x = X[:, 0]
    return x**2 + np.sin(x)


def mixed_002(X):
    x = X[:, 0]
    return np.exp(x) + x**2


def mixed_003(X):
    x = X[:, 0]
    return np.cos(x) + x**3


def mixed_004(X):
    x = X[:, 0]
    return np.sin(x) * np.exp(0.5*x)


def mixed_005(X):
    x = X[:, 0]
    return np.log(x**2 + 1) + np.sin(x)


# ============================================================
# 7. Multivariable equations
# ============================================================

def multi_001(X):
    x1 = X[:, 0]
    x2 = X[:, 1]
    return x1**2 + x2


def multi_002(X):
    x1 = X[:, 0]
    x2 = X[:, 1]
    return x1*x2 + 1


def multi_003(X):
    x1 = X[:, 0]
    x2 = X[:, 1]
    return x1**2 + x2**2


def multi_004(X):
    x1 = X[:, 0]
    x2 = X[:, 1]
    return np.sin(x1) + x2**2


def multi_005(X):
    x1 = X[:, 0]
    x2 = X[:, 1]
    return np.exp(0.2*x1) + x2


# ============================================================
# 8. Equation registry
# ============================================================

EQUATIONS = {

    # ---------------- Polynomial ----------------

    "poly_001": Equation(
        id="poly_001",
        expression="x**2 + 2*x + 1",
        function=poly_001,
        variables=("x",),
        domain=((-5.0, 5.0),),
        family="polynomial",
        difficulty="easy",
        description="Quadratic polynomial with a shifted constant.",
    ),

    "poly_002": Equation(
        id="poly_002",
        expression="x**3 - x",
        function=poly_002,
        variables=("x",),
        domain=((-3.0, 3.0),),
        family="polynomial",
        difficulty="easy",
        description="Cubic polynomial.",
    ),

    "poly_003": Equation(
        id="poly_003",
        expression="x**4 + 2*x**2 + 1",
        function=poly_003,
        variables=("x",),
        domain=((-2.0, 2.0),),
        family="polynomial",
        difficulty="medium",
        description="Quartic polynomial with even powers.",
    ),

    "poly_004": Equation(
        id="poly_004",
        expression="2*x**2 - 3*x + 1",
        function=poly_004,
        variables=("x",),
        domain=((-3.0, 3.0),),
        family="polynomial",
        difficulty="easy",
        description="Quadratic polynomial with non-unit coefficients.",
    ),

    "poly_005": Equation(
        id="poly_005",
        expression="x**5 - 2*x**3 + x",
        function=poly_005,
        variables=("x",),
        domain=((-2.0, 2.0),),
        family="polynomial",
        difficulty="hard",
        description="Higher-degree polynomial.",
    ),

    "poly_006": Equation(
        id="poly_006",
        expression="x**3 + 2*x**2 - x + 3",
        function=poly_006,
        variables=("x",),
        domain=((-3.0, 3.0),),
        family="polynomial",
        difficulty="medium",
        description="Cubic polynomial with multiple coefficients.",
    ),

    # ---------------- Trigonometric ----------------

    "trig_001": Equation(
        id="trig_001",
        expression="sin(x)",
        function=trig_001,
        variables=("x",),
        domain=((-5.0, 5.0),),
        family="trigonometric",
        difficulty="easy",
        description="Basic sine function.",
    ),

    "trig_002": Equation(
        id="trig_002",
        expression="cos(x) + 0.5*x",
        function=trig_002,
        variables=("x",),
        domain=((-5.0, 5.0),),
        family="trigonometric",
        difficulty="medium",
        description="Cosine with a linear term.",
    ),

    "trig_003": Equation(
        id="trig_003",
        expression="sin(2*x)",
        function=trig_003,
        variables=("x",),
        domain=((-5.0, 5.0),),
        family="trigonometric",
        difficulty="easy",
        description="Sine with increased frequency.",
    ),

    "trig_004": Equation(
        id="trig_004",
        expression="sin(x) + cos(x)",
        function=trig_004,
        variables=("x",),
        domain=((-5.0, 5.0),),
        family="trigonometric",
        difficulty="medium",
        description="Combination of sine and cosine.",
    ),

    "trig_005": Equation(
        id="trig_005",
        expression="sin(x**2)",
        function=trig_005,
        variables=("x",),
        domain=((-3.0, 3.0),),
        family="trigonometric",
        difficulty="medium",
        description="Sine composed with a quadratic argument.",
    ),

    # ---------------- Exponential ----------------

    "exp_001": Equation(
        id="exp_001",
        expression="exp(x)",
        function=exp_001,
        variables=("x",),
        domain=((-2.0, 2.0),),
        family="exponential",
        difficulty="easy",
        description="Natural exponential function.",
    ),

    "exp_002": Equation(
        id="exp_002",
        expression="exp(-x)",
        function=exp_002,
        variables=("x",),
        domain=((-2.0, 2.0),),
        family="exponential",
        difficulty="easy",
        description="Decaying exponential.",
    ),

    "exp_003": Equation(
        id="exp_003",
        expression="2**x",
        function=exp_003,
        variables=("x",),
        domain=((-3.0, 3.0),),
        family="exponential",
        difficulty="easy",
        description="Exponential function with base two.",
    ),

    "exp_004": Equation(
        id="exp_004",
        expression="exp(0.5*x)",
        function=exp_004,
        variables=("x",),
        domain=((-3.0, 3.0),),
        family="exponential",
        difficulty="medium",
        description="Scaled exponential growth.",
    ),

    "exp_005": Equation(
        id="exp_005",
        expression="exp(x**2)",
        function=exp_005,
        variables=("x",),
        domain=((-2.0, 2.0),),
        family="exponential",
        difficulty="medium",
        description="Exponential of a quadratic expression.",
    ),

    # ---------------- Logarithmic ----------------

    "log_001": Equation(
        id="log_001",
        expression="log(x)",
        function=log_001,
        variables=("x",),
        domain=((0.1, 5.0),),
        family="logarithmic",
        difficulty="easy",
        description="Natural logarithm.",
    ),

    "log_002": Equation(
        id="log_002",
        expression="log(1 + x)",
        function=log_002,
        variables=("x",),
        domain=((0.1, 5.0),),
        family="logarithmic",
        difficulty="easy",
        description="Logarithm with a shifted argument.",
    ),

    "log_003": Equation(
        id="log_003",
        expression="log(x**2 + 1)",
        function=log_003,
        variables=("x",),
        domain=((-3.0, 3.0),),
        family="logarithmic",
        difficulty="medium",
        description="Logarithm of a quadratic expression.",
    ),

    "log_004": Equation(
        id="log_004",
        expression="log(2*x + 1)",
        function=log_004,
        variables=("x",),
        domain=((0.1, 3.0),),
        family="logarithmic",
        difficulty="medium",
        description="Logarithm with a scaled argument.",
    ),

    # ---------------- Mixed ----------------

    "mixed_001": Equation(
        id="mixed_001",
        expression="x**2 + sin(x)",
        function=mixed_001,
        variables=("x",),
        domain=((-3.0, 3.0),),
        family="mixed",
        difficulty="medium",
        description="Polynomial and trigonometric combination.",
    ),

    "mixed_002": Equation(
        id="mixed_002",
        expression="exp(x) + x**2",
        function=mixed_002,
        variables=("x",),
        domain=((-2.0, 2.0),),
        family="mixed",
        difficulty="medium",
        description="Exponential and polynomial combination.",
    ),

    "mixed_003": Equation(
        id="mixed_003",
        expression="cos(x) + x**3",
        function=mixed_003,
        variables=("x",),
        domain=((-3.0, 3.0),),
        family="mixed",
        difficulty="medium",
        description="Cubic and cosine combination.",
    ),

    "mixed_004": Equation(
        id="mixed_004",
        expression="sin(x) * exp(0.5*x)",
        function=mixed_004,
        variables=("x",),
        domain=((-2.0, 2.0),),
        family="mixed",
        difficulty="hard",
        description="Multiplicative trigonometric and exponential composition.",
    ),

    "mixed_005": Equation(
        id="mixed_005",
        expression="log(x**2 + 1) + sin(x)",
        function=mixed_005,
        variables=("x",),
        domain=((-3.0, 3.0),),
        family="mixed",
        difficulty="hard",
        description="Logarithmic and trigonometric combination.",
    ),

    # ---------------- Multivariable ----------------

    "multi_001": Equation(
        id="multi_001",
        expression="x1**2 + x2",
        function=multi_001,
        variables=("x1", "x2"),
        domain=((-3.0, 3.0), (-3.0, 3.0)),
        family="multivariable",
        difficulty="easy",
        description="Quadratic first variable and linear second variable.",
    ),

    "multi_002": Equation(
        id="multi_002",
        expression="x1*x2 + 1",
        function=multi_002,
        variables=("x1", "x2"),
        domain=((-3.0, 3.0), (-3.0, 3.0)),
        family="multivariable",
        difficulty="easy",
        description="Product of two variables with a constant.",
    ),

    "multi_003": Equation(
        id="multi_003",
        expression="x1**2 + x2**2",
        function=multi_003,
        variables=("x1", "x2"),
        domain=((-3.0, 3.0), (-3.0, 3.0)),
        family="multivariable",
        difficulty="medium",
        description="Sum of squares.",
    ),

    "multi_004": Equation(
        id="multi_004",
        expression="sin(x1) + x2**2",
        function=multi_004,
        variables=("x1", "x2"),
        domain=((-5.0, 5.0), (-3.0, 3.0)),
        family="multivariable",
        difficulty="medium",
        description="Trigonometric and quadratic terms across variables.",
    ),

    "multi_005": Equation(
        id="multi_005",
        expression="exp(0.2*x1) + x2",
        function=multi_005,
        variables=("x1", "x2"),
        domain=((-3.0, 3.0), (-3.0, 3.0)),
        family="multivariable",
        difficulty="medium",
        description="Exponential first variable and linear second variable.",
    ),
}


# ============================================================
# 9. Registry utilities
# ============================================================

def get_equation(equation_id):
    """Retrieve an equation by its unique ID."""

    if equation_id not in EQUATIONS:
        raise KeyError(
            f"Unknown equation ID: {equation_id}. "
            f"Available IDs: {list(EQUATIONS.keys())}"
        )

    return EQUATIONS[equation_id]


def list_equations(family=None, difficulty=None):
    """Return equation IDs matching optional filters."""

    results = []

    for equation_id, equation in EQUATIONS.items():

        if family is not None and equation.family != family:
            continue

        if difficulty is not None and equation.difficulty != difficulty:
            continue

        results.append(equation_id)

    return results


def validate_input(equation, X):
    """Validate input shape and domain."""

    X = np.asarray(X, dtype=np.float64)

    if X.ndim != 2:
        raise ValueError(
            f"Input must be a 2D array. Received shape {X.shape}."
        )

    if X.shape[1] != equation.dimension:
        raise ValueError(
            f"{equation.id} expects {equation.dimension} input variables, "
            f"but received {X.shape[1]}."
        )

    if not np.all(np.isfinite(X)):
        raise ValueError("Input contains NaN or Inf.")

    for column, (lower, upper) in enumerate(equation.domain):

        if np.any(X[:, column] < lower) or np.any(X[:, column] > upper):
            raise ValueError(
                f"Input column {column} violates the domain "
                f"[{lower}, {upper}] of {equation.id}."
            )

    return X


def evaluate_equation(equation_id, X):
    """Validate and evaluate an equation."""

    equation = get_equation(equation_id)

    X = validate_input(equation, X)

    y = np.asarray(equation.function(X), dtype=np.float64)

    if y.shape != (X.shape[0],):
        raise ValueError(
            f"{equation.id} returned shape {y.shape}. "
            f"Expected {(X.shape[0],)}."
        )

    if not np.all(np.isfinite(y)):
        raise ValueError(
            f"{equation.id} produced NaN or Inf outputs."
        )

    return y


def validate_registry():
    """Validate registry metadata and equation implementations."""

    if not EQUATIONS:
        raise ValueError("The equation registry is empty.")

    for equation_id, equation in EQUATIONS.items():

        if equation_id != equation.id:
            raise ValueError(
                f"Registry key {equation_id} does not match "
                f"equation ID {equation.id}."
            )

        if equation.dimension != len(equation.domain):
            raise ValueError(
                f"{equation.id}: variable and domain counts differ."
            )

        if equation.dimension < 1:
            raise ValueError(
                f"{equation.id}: dimension must be positive."
            )

        if len(set(equation.variables)) != equation.dimension:
            raise ValueError(
                f"{equation.id}: variable names must be unique."
            )

        for lower, upper in equation.domain:

            if not np.isfinite(lower) or not np.isfinite(upper):
                raise ValueError(
                    f"{equation.id}: domain bounds must be finite."
                )

            if lower >= upper:
                raise ValueError(
                    f"{equation.id}: invalid domain [{lower}, {upper}]."
                )

        # Generate test points inside each equation's domain.
        midpoint = np.array([
            (lower + upper) / 2
            for lower, upper in equation.domain
        ])

        X = midpoint.reshape(1, equation.dimension)

        y = evaluate_equation(equation_id, X)

        if y.shape != (1,):
            raise ValueError(
                f"{equation.id}: unexpected output shape {y.shape}."
            )

    return True
