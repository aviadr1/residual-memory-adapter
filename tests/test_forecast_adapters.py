"""Behavioral checks for the prediction-only and pending-order adapters."""
import numpy as np
import pytest

from residual_memory_adapter import ForecastAdapter, ForecastBlend, PendingOrderAdapter


def test_forecast_blend_is_discounted_and_handles_missing_predictions():
    model = ForecastBlend(half_life=1)
    np.testing.assert_array_equal(model.predict([1, 1], [4, np.nan]), [1, 1])
    model.update([0], [2], [2])
    model.update([0, 1], [2, np.nan], [0, 5])
    assert model.weight == pytest.approx(1 / 3)
    np.testing.assert_allclose(model.predict([1, 1], [4, np.nan]), [2, 1])


def test_no_correction_before_out_of_sample_evidence():
    model = ForecastAdapter(4)
    p = np.array([10., 20., 17., 12.])
    for _ in range(2):
        np.testing.assert_array_equal(model.predict(p), p)
        model.update(p, p + 2.)
    for _ in range(60):
        model.update(p, p + 2.)
    assert 0 < model.correction_weight <= 1
    np.testing.assert_allclose(model.predict(p), p + 2., atol=.2)


def test_reference_can_teach_a_relationship_without_future_values():
    model = ForecastAdapter(6)
    rng = np.random.default_rng(123)
    p = np.full(6, 100.)
    for i in range(200):
        ref = p + rng.normal(size=6)
        model.update(p, p + .5 * (ref - p), reference=ref)
    ref = p + np.linspace(-1, 1, 6)
    np.testing.assert_allclose(model.predict(p, reference=ref), (p + ref) / 2, atol=.08)
    np.testing.assert_array_equal(model.predict(p), model.predict(p, reference=[np.nan] * 6))


def test_invalid_block_does_not_change_memory():
    model = ForecastAdapter(3)
    model.update([1, 2, 3], [1, 2, 5])
    model.update([1, 2, 3], [np.nan, 2, 6])
    before = model.predict([2, 3, 4])
    with pytest.raises(ValueError):
        model.update([2, 3, 4], [1, np.inf, 2])
    np.testing.assert_array_equal(model.predict([2, 3, 4]), before)
    model.update([np.nan] * 3, [np.nan] * 3)
    assert np.isfinite(model.predict([2, 3, 4])).all()


def delivery():
    base = np.repeat([4., 8., 12., 16.], 40)
    y = np.tile(np.arange(1., 11.), 16)
    received = np.datetime64("2024-01-01") + np.arange(len(y))
    return PendingOrderAdapter(base, y, received, n_regions=2)


def test_pending_receipts_and_midnight_ties_are_censored():
    p = np.full(100, 8.)
    orders = np.repeat(np.datetime64("2025-01-01T12:00"), len(p))
    ids = np.zeros(len(p), dtype=int)
    predictions = []
    for time in ["NaT", "2025-01-05", "2025-01-10"]:
        model = delivery()
        np.testing.assert_array_equal(model.predict(p), p)
        observed, expected = model.update_day(
            "2025-01-05", orders, [time] * len(p), p, regions=ids)
        assert observed == 0 and expected > 0
        predictions.append(model.predict([8., 8.], regions=[0, 1]))
    np.testing.assert_array_equal(predictions[0], predictions[1])
    np.testing.assert_array_equal(predictions[0], predictions[2])
    assert predictions[0][0] > predictions[0][1] > 8.


def test_receipts_update_once_and_timeout_is_not_a_delivery():
    model = delivery()
    obs, _ = model.update_day("2025-02-01", ["2025-01-01T12", "2025-01-26"],
                              ["2025-01-31T12", "2025-01-31T23"], [8., 8.], regions=[0, 1])
    assert obs == 1
    with pytest.raises(ValueError, match="calendar day"):
        model.update_day("2025-02-01", [], [], [])
    with pytest.raises(ValueError, match="region"):
        model.update_day("2025-02-02", ["2025-02-01"], ["NaT"], [8.], regions=[2])
    assert model.update_day("2025-02-02", [], [], []) == (0., 0.)


def test_constant_predictions_with_timeouts_are_finite():
    model = PendingOrderAdapter([3.] * 25, [30.] * 25, ["NaT"] * 25)
    np.testing.assert_array_equal(model.predict([-1, 3, 60]), [0., 3., 30.])
    with pytest.raises(ValueError, match="durations"):
        PendingOrderAdapter([1, 2], [3, 4], ["NaT", "2025-01-01"])
