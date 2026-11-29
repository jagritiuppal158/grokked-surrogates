"""
Automated tests for the mathematical equation registry.

These tests verify registry integrity, equation evaluation,
input validation, dimensional consistency, determinism,
and basic data-handling behaviour.
"""
import numpy as np
import pytest

from src.data.equations import (
    EQUATIONS,
    evaluate_equation,
    get_equation,
    list_equations,
    validate_registry,
)


def test_registry_validation():
    validate_registry()


def test_registry_contains_30_equations():
    assert len(EQUATIONS) == 30


def test_equation_ids_are_unique():
    ids = [equation.id for equation in EQUATIONS.values()]
    assert len(ids) == len(set(ids))


def test_family_distribution():

    expected = {
        "polynomial": 6,
        "trigonometric": 5,
        "exponential": 5,
        "logarithmic": 4,
        "mixed": 5,
        "multivariable": 5,
    }

    actual = {}

    for equation in EQUATIONS.values():
        actual[equation.family] = (
            actual.get(equation.family, 0) + 1
        )

    assert actual == expected


def test_polynomial_evaluation():

    X = np.array([
        [-2.0],
        [-1.0],
        [0.0],
        [1.0],
        [2.0],
    ])

    expected = np.array([1.0, 0.0, 1.0, 4.0, 9.0])

    actual = evaluate_equation("poly_001", X)

    np.testing.assert_allclose(actual, expected)


def test_multivariable_evaluation():

    X = np.array([
        [1.0, 2.0],
        [2.0, 3.0],
        [-1.0, 2.0],
    ])

    expected = np.array([3.0, 7.0, 3.0])

    actual = evaluate_equation("multi_001", X)

    np.testing.assert_allclose(actual, expected)


def test_single_point_evaluation():

    X = np.array([[2.0]])

    y = evaluate_equation("poly_001", X)

    assert y.shape == (1,)
    assert y[0] == 9.0


def test_batch_consistency():

    X = np.linspace(-2, 2, 100).reshape(-1, 1)

    full = evaluate_equation("poly_001", X)

    chunks = np.concatenate([
        evaluate_equation("poly_001", X[:30]),
        evaluate_equation("poly_001", X[30:70]),
        evaluate_equation("poly_001", X[70:]),
    ])

    np.testing.assert_allclose(full, chunks)


def test_determinism():

    X = np.array([
        [-2.0],
        [0.0],
        [2.0],
    ])

    y1 = evaluate_equation("poly_001", X)
    y2 = evaluate_equation("poly_001", X)

    np.testing.assert_array_equal(y1, y2)


def test_integer_inputs():

    X = np.array([
        [-2],
        [-1],
        [0],
        [1],
        [2],
    ])

    expected = np.array([1, 0, 1, 4, 9])

    actual = evaluate_equation("poly_001", X)

    np.testing.assert_allclose(actual, expected)


@pytest.mark.parametrize(
    "bad_input",
    [
        np.array([[np.nan]]),
        np.array([[np.inf]]),
        np.array([[-np.inf]]),
    ],
)
def test_non_finite_inputs_rejected(bad_input):

    with pytest.raises((ValueError, AssertionError)):
        evaluate_equation("poly_001", bad_input)


def test_wrong_dimensions_rejected():

    X = np.array([[1.0, 2.0]])

    with pytest.raises((ValueError, AssertionError)):
        evaluate_equation("poly_001", X)


def test_out_of_domain_input_rejected():

    X = np.array([[100.0]])

    with pytest.raises((ValueError, AssertionError)):
        evaluate_equation("poly_001", X)


def test_invalid_equation_id_rejected():

    X = np.array([[1.0]])

    with pytest.raises((KeyError, ValueError)):
        evaluate_equation("nonexistent_equation", X)


def test_equation_lookup():

    equation = get_equation("poly_001")

    assert equation.id == "poly_001"


def test_family_filtering():

    polynomial_equations = list_equations(
        family="polynomial"
    )

    assert len(polynomial_equations) == 6


def test_empty_batch():

    X = np.empty((0, 1))

    y = evaluate_equation("poly_001", X)

    assert y.shape == (0,)
