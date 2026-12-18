"""Helpers for the offline check.py in each study."""
import numpy as np


def compare(actual, expected):
    """Assert that a recomputed summary equals the saved one, key by key."""
    if isinstance(expected, dict):
        assert actual.keys() == expected.keys()
        for k in expected:
            compare(actual[k], expected[k])
    elif isinstance(expected, str):
        assert actual == expected
    else:
        np.testing.assert_allclose(actual, expected, rtol=1e-9, atol=1e-9)
