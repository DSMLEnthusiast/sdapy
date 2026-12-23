import pytest
from numpy.testing import assert_array_equal

from sdapy.core._validation import ForwardSelectionInputs
from sdapy.dyn._validation import PredictionInputs


def test_forward_selection_inputs_validate_and_convert():
    inputs = ForwardSelectionInputs(
        [[1, 2], [1, 3]], [4, 6], [[1, 4]], [8], None, 0, 50, 0.05, None
    )
    x, y, x_val, y_val, names = inputs.validate()
    assert_array_equal(x, [[1.0, 2.0], [1.0, 3.0]])
    assert_array_equal(y, [[4.0], [6.0]])
    assert_array_equal(x_val, [[1.0, 4.0]])
    assert_array_equal(y_val, [[8.0]])
    assert names == ("x0", "x1")


def test_forward_selection_inputs_reject_invalid_validation_bias():
    inputs = ForwardSelectionInputs(
        [[1, 2], [1, 3]], [4, 6], [[0, 4]], [8], None, 0, 50, 0.05, None
    )
    with pytest.raises(ValueError, match="bias column"):
        inputs.validate()


def test_prediction_inputs_validate_forcing_shape():
    inputs = PredictionInputs([[1], [2]], None, [[3]], 1, 1, 1)
    with pytest.raises(ValueError, match="sample count or variable count"):
        inputs.validate()
