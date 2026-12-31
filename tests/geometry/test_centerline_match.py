"""A detected centerline against a mapped one: signs, and the measurement the slice solver makes."""

from __future__ import annotations

import numpy as np
import pytest

from csnav.geometry.centerline_match import line_error, line_middle

NORTH_SOUTH = [np.array([[0.0, -100.0], [0.0, 100.0]])]  # bearing 0, so its normal points west


def test_errors_are_detected_minus_mapped_at_the_middle():
    east = np.array([[2.0, -30.0], [2.0, 50.0]])
    np.testing.assert_allclose(line_middle(east), [2.0, 10.0])
    error = line_error(east, NORTH_SOUTH)
    assert (error.offset_m, error.bearing_error_deg) == pytest.approx((-2.0, 0.0))  # east = against the normal
    assert line_error(east - [5.0, 0.0], NORTH_SOUTH).offset_m == pytest.approx(3.0)
    # Drawn the other way round it is the same line; tilted clockwise the bearing error is positive.
    assert line_error(east[::-1], NORTH_SOUTH).offset_m == pytest.approx(-2.0)
    a = np.radians(3.0)
    tilted = np.array([-40.0, 40.0])[:, None] * np.array([np.sin(a), np.cos(a)])
    assert line_error(tilted, NORTH_SOUTH).bearing_error_deg == pytest.approx(3.0)


def test_a_detection_beyond_the_mapped_end_is_measured_against_its_continuation():
    assert line_error(np.array([[1.0, 120.0], [1.0, 160.0]]), NORTH_SOUTH).offset_m == pytest.approx(-1.0)


def test_no_length_no_error():
    assert line_error(np.array([[0.0, 0.0], [0.0, 10.0]]), [np.zeros((2, 2))]) is None
