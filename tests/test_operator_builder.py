"""Custom operator requests: the spec is validated strictly."""
import pytest

from remix_backtest.operators.custom import OperatorRequest
from remix_backtest.testing import OPERATOR_SPEC as SPEC


# ---------------------------------------------------------------- spec

def test_spec_is_validated_strictly():
    OperatorRequest.model_validate(SPEC)
    for bad in [{"name": "Bad Name"}, {"output": "orders"}, {"inputs": {"x": "tensor"}}, {"inputs": {}}, {"params": {"w": {"type": "list"}}}, {"examples": []}]:
        with pytest.raises(ValueError):
            OperatorRequest.model_validate({**SPEC, **bad})
