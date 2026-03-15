"""
test_angle_calculator.py — Unit tests for the angle calculator module.
"""

import sys
import math
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from core.angle_calculator import (
    calculate_angle,
    calculate_all_joint_angles,
    JOINT_DEFINITIONS,
)


def test_right_angle():
    """90° angle between perpendicular vectors."""
    a = np.array([1, 0, 0])
    b = np.array([0, 0, 0])
    c = np.array([0, 1, 0])
    angle = calculate_angle(a, b, c)
    assert abs(angle - 90.0) < 0.01, f"Expected 90.0, got {angle}"
    print(f"  ✅ Right angle: {angle}° (expected 90.0°)")


def test_straight_line():
    """180° angle for collinear points."""
    a = np.array([-1, 0, 0])
    b = np.array([0, 0, 0])
    c = np.array([1, 0, 0])
    angle = calculate_angle(a, b, c)
    assert abs(angle - 180.0) < 0.01, f"Expected 180.0, got {angle}"
    print(f"  ✅ Straight line: {angle}° (expected 180.0°)")


def test_zero_angle():
    """0° angle when both vectors point the same way."""
    a = np.array([1, 0, 0])
    b = np.array([0, 0, 0])
    c = np.array([1, 0, 0])
    angle = calculate_angle(a, b, c)
    assert abs(angle - 0.0) < 0.01, f"Expected 0.0, got {angle}"
    print(f"  ✅ Zero angle: {angle}° (expected 0.0°)")


def test_45_degrees():
    """45° angle."""
    a = np.array([1, 0, 0])
    b = np.array([0, 0, 0])
    c = np.array([1, 1, 0])
    angle = calculate_angle(a, b, c)
    assert abs(angle - 45.0) < 0.01, f"Expected 45.0, got {angle}"
    print(f"  ✅ 45 degrees: {angle}° (expected 45.0°)")


def test_60_degrees():
    """60° angle."""
    a = np.array([1, 0, 0])
    b = np.array([0, 0, 0])
    c = np.array([0.5, math.sqrt(3) / 2, 0])
    angle = calculate_angle(a, b, c)
    assert abs(angle - 60.0) < 0.01, f"Expected 60.0, got {angle}"
    print(f"  ✅ 60 degrees: {angle}° (expected 60.0°)")


def test_120_degrees():
    """120° angle."""
    a = np.array([1, 0, 0])
    b = np.array([0, 0, 0])
    c = np.array([-0.5, math.sqrt(3) / 2, 0])
    angle = calculate_angle(a, b, c)
    assert abs(angle - 120.0) < 0.01, f"Expected 120.0, got {angle}"
    print(f"  ✅ 120 degrees: {angle}° (expected 120.0°)")


def test_3d_angle():
    """3D angle computation."""
    a = np.array([1, 0, 0])
    b = np.array([0, 0, 0])
    c = np.array([0, 0, 1])
    angle = calculate_angle(a, b, c, use_3d=True)
    assert abs(angle - 90.0) < 0.01, f"Expected 90.0, got {angle}"
    print(f"  ✅ 3D right angle: {angle}° (expected 90.0°)")


def test_2d_mode():
    """2D mode should ignore Z coordinate."""
    a = np.array([1, 0, 5])  # Z should be ignored
    b = np.array([0, 0, 10])
    c = np.array([0, 1, -3])
    angle = calculate_angle(a, b, c, use_3d=False)
    assert abs(angle - 90.0) < 0.01, f"Expected 90.0, got {angle}"
    print(f"  ✅ 2D mode (ignore Z): {angle}° (expected 90.0°)")


def test_overlapping_points():
    """Should handle overlapping points gracefully (return 0)."""
    a = np.array([0, 0, 0])
    b = np.array([0, 0, 0])
    c = np.array([1, 0, 0])
    angle = calculate_angle(a, b, c)
    assert angle == 0.0, f"Expected 0.0 for overlapping points, got {angle}"
    print(f"  ✅ Overlapping points: {angle}° (expected 0.0°)")


def test_all_joint_angles_count():
    """calculate_all_joint_angles should return angles for all defined joints."""
    # Create 33 fake landmarks (x, y, z, visibility)
    np.random.seed(42)
    landmarks = [(np.random.rand(), np.random.rand(), np.random.rand(), 1.0) for _ in range(33)]
    angles = calculate_all_joint_angles(landmarks)
    assert len(angles) == len(JOINT_DEFINITIONS), (
        f"Expected {len(JOINT_DEFINITIONS)} joints, got {len(angles)}"
    )
    print(f"  ✅ All joints computed: {len(angles)} joints")


def test_all_joint_angles_range():
    """All angles should be in [0, 180] range."""
    np.random.seed(42)
    landmarks = [(np.random.rand(), np.random.rand(), np.random.rand(), 1.0) for _ in range(33)]
    angles = calculate_all_joint_angles(landmarks)
    for joint, angle in angles.items():
        assert 0 <= angle <= 180, f"{joint}: angle {angle} out of [0, 180] range"
    print(f"  ✅ All angles in [0°, 180°] range")


if __name__ == "__main__":
    print("=" * 50)
    print("  Angle Calculator Tests")
    print("=" * 50)

    tests = [
        test_right_angle,
        test_straight_line,
        test_zero_angle,
        test_45_degrees,
        test_60_degrees,
        test_120_degrees,
        test_3d_angle,
        test_2d_mode,
        test_overlapping_points,
        test_all_joint_angles_count,
        test_all_joint_angles_range,
    ]

    passed = 0
    failed = 0
    for test in tests:
        try:
            test()
            passed += 1
        except Exception as e:
            print(f"  ❌ {test.__name__}: {e}")
            failed += 1

    print(f"\n{'=' * 50}")
    print(f"  Results: {passed} passed, {failed} failed")
    print(f"{'=' * 50}")
