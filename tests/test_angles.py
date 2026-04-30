"""Unit tests for angle calculation, accuracy scoring, and occlusion detection."""

import math
import numpy as np
import pytest
import sys, os

# Ensure project root is importable
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pose_estimation as pe


class TestCalculateAngle:
    """3D dot-product angle at vertex b."""

    def test_straight_line_180(self):
        a = np.array([1.0, 0.0, 0.0])
        b = np.array([0.0, 0.0, 0.0])
        c = np.array([-1.0, 0.0, 0.0])
        assert abs(pe.calculate_angle(a, b, c) - 180.0) < 0.01

    def test_right_angle_90(self):
        a = np.array([1.0, 0.0, 0.0])
        b = np.array([0.0, 0.0, 0.0])
        c = np.array([0.0, 1.0, 0.0])
        assert abs(pe.calculate_angle(a, b, c) - 90.0) < 0.01

    def test_acute_angle_60(self):
        a = np.array([1.0, 0.0, 0.0])
        b = np.array([0.0, 0.0, 0.0])
        c = np.array([0.5, math.sqrt(3) / 2, 0.0])
        assert abs(pe.calculate_angle(a, b, c) - 60.0) < 0.05

    def test_zero_length_vector_returns_zero(self):
        a = np.array([0.0, 0.0, 0.0])
        b = np.array([0.0, 0.0, 0.0])
        c = np.array([1.0, 0.0, 0.0])
        assert pe.calculate_angle(a, b, c) == 0.0

    def test_3d_angle(self):
        """Angle in 3D space (not axis-aligned)."""
        a = np.array([1.0, 1.0, 0.0])
        b = np.array([0.0, 0.0, 0.0])
        c = np.array([0.0, 1.0, 1.0])
        expected = math.degrees(math.acos(1.0 / 2.0))  # 60°
        assert abs(pe.calculate_angle(a, b, c) - expected) < 0.05

    def test_numerical_stability_near_180(self):
        """Nearly collinear points should not crash."""
        a = np.array([1e-10, 0.0, 0.0])
        b = np.array([0.0, 0.0, 0.0])
        c = np.array([-1e-10, 1e-15, 0.0])
        angle = pe.calculate_angle(a, b, c)
        assert 0.0 <= angle <= 180.0


class TestAngleAccuracy:
    def test_perfect_match(self):
        assert pe.angle_accuracy(90.0, 90.0, 10.0) == 1.0

    def test_at_tolerance_boundary(self):
        assert abs(pe.angle_accuracy(100.0, 90.0, 10.0)) < 0.01

    def test_beyond_tolerance(self):
        assert pe.angle_accuracy(110.0, 90.0, 10.0) == 0.0

    def test_half_tolerance(self):
        assert abs(pe.angle_accuracy(95.0, 90.0, 10.0) - 0.5) < 0.01

    def test_zero_tolerance(self):
        assert pe.angle_accuracy(90.0, 90.0, 0.0) == 1.0
        assert pe.angle_accuracy(91.0, 90.0, 0.0) == 0.0


class TestMirrorLabel:
    def test_left_to_right(self):
        assert pe.mirror_label("L Elbow") == "R Elbow"

    def test_right_to_left(self):
        assert pe.mirror_label("R Knee") == "L Knee"

    def test_no_side(self):
        assert pe.mirror_label("Center") is None


class TestAngleSmoother:
    def test_first_value_passed_through(self):
        s = pe.AngleSmoother(alpha=0.3)
        assert s.smooth("test", 90.0) == 90.0

    def test_subsequent_values_smoothed(self):
        s = pe.AngleSmoother(alpha=0.5)
        s.smooth("test", 100.0)
        result = s.smooth("test", 80.0)
        assert abs(result - 90.0) < 0.01  # 0.5*80 + 0.5*100

    def test_reset_clears_history(self):
        s = pe.AngleSmoother(alpha=0.3)
        s.smooth("test", 100.0)
        s.reset()
        assert s.smooth("test", 50.0) == 50.0  # first value again
