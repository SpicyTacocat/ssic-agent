import math

import pytest
from try_pipeline import same_code


@pytest.mark.parametrize(
    ("agent", "gold", "expected"),
    [
        ("82304", "82304", True),
        ("82304", "70201", False),
        (None, "70201", False),
        (None, math.nan, True),  # pandas reads a blank gold cell as NaN
        (None, None, True),
        ("82304", math.nan, False),
    ],
)
def test_same_code(agent, gold, expected):
    assert same_code(agent, gold) is expected
