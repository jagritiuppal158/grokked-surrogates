import numpy as np
import pandas as pd

from src.sr.select_formula import select_formula


class FakeModel:
    def __init__(self, complexities, predictions):
        self.equations_ = pd.DataFrame({"complexity": complexities})
        self._predictions = predictions

    def predict(self, X, index=None):
        return self._predictions[index]


def test_selects_simplest_formula_within_five_percent():
    y = np.array([0.0, 1.0, 2.0, 3.0])
    var = np.var(y)
    # NMSE targets: 1.00, 1.04, and 1.10. The third candidate is outside 5%.
    predictions = [
        y + np.sqrt(1.00 * var),
        y + np.sqrt(1.04 * var),
        y + np.sqrt(1.10 * var),
    ]
    model = FakeModel([10, 5, 2], predictions)
    idx, loss = select_formula(model, np.ones((len(y), 1)), y, eps=0.05)
    assert idx == 1
    assert np.isclose(loss, 1.04)
