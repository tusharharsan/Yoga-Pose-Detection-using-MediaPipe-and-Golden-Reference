"""
test_heuristic_engine.py — Unit tests for the heuristic engine module.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.heuristic_engine import (
    PoseError,
    GoldenReference,
    compare_pose,
    generate_feedback,
    generate_vapi_prompt,
    get_pose_score,
)


def _make_golden():
    """Create a mock golden reference for testing."""
    return GoldenReference(
        pose_name="test_pose",
        joints={
            "right_knee": {"ideal_angle": 90.0, "tolerance": 15.0},
            "left_elbow": {"ideal_angle": 180.0, "tolerance": 10.0},
            "left_shoulder": {"ideal_angle": 90.0, "tolerance": 12.0},
            "right_hip": {"ideal_angle": 160.0, "tolerance": 20.0},
        },
    )


def test_compare_all_pass():
    """All joints within tolerance should pass."""
    golden = _make_golden()
    live = {
        "right_knee": 85.0,     # delta=5, tol=15 → PASS
        "left_elbow": 175.0,    # delta=5, tol=10 → PASS
        "left_shoulder": 88.0,  # delta=2, tol=12 → PASS
        "right_hip": 155.0,     # delta=5, tol=20 → PASS
    }
    errors = compare_pose(live, golden)
    assert all(e.passed for e in errors), "Expected all joints to pass"
    print("  ✅ All pass: correct")


def test_compare_some_fail():
    """Joints exceeding tolerance should fail."""
    golden = _make_golden()
    live = {
        "right_knee": 78.0,     # delta=12, tol=15 → PASS
        "left_elbow": 165.0,    # delta=15, tol=10 → FAIL
        "left_shoulder": 95.0,  # delta=5, tol=12 → PASS
        "right_hip": 120.0,     # delta=40, tol=20 → FAIL
    }
    errors = compare_pose(live, golden)
    results = {e.joint: e.passed for e in errors}
    assert results["right_knee"] == True
    assert results["left_elbow"] == False
    assert results["left_shoulder"] == True
    assert results["right_hip"] == False
    print("  ✅ Partial fail: correct")


def test_compare_at_boundary():
    """Joints exactly at tolerance boundary should pass."""
    golden = _make_golden()
    live = {
        "right_knee": 75.0,   # delta=15, tol=15 → PASS (exactly at threshold)
        "left_elbow": 170.0,  # delta=10, tol=10 → PASS
    }
    errors = compare_pose(live, golden)
    assert all(e.passed for e in errors), "Exactly at tolerance should pass"
    print("  ✅ Boundary case: correct")


def test_compare_just_over():
    """Joints just over tolerance should fail."""
    golden = _make_golden()
    live = {
        "right_knee": 74.9,   # delta=15.1, tol=15 → FAIL
    }
    errors = compare_pose(live, golden)
    assert not errors[0].passed, "Just over tolerance should fail"
    print("  ✅ Just over threshold: correct")


def test_missing_joints():
    """Missing joints in live data should be skipped."""
    golden = _make_golden()
    live = {"right_knee": 90.0}  # only 1 of 4 joints
    errors = compare_pose(live, golden)
    assert len(errors) == 1, f"Expected 1 comparison, got {len(errors)}"
    print("  ✅ Missing joints handled: correct")


def test_visibility_filtering():
    """Low-visibility joints should be skipped."""
    golden = _make_golden()
    live = {
        "right_knee": 50.0,    # delta=40 → would FAIL
        "left_elbow": 180.0,
    }
    visibility = {
        "right_knee": 0.2,   # below threshold → skip
        "left_elbow": 0.9,   # above threshold → include
    }
    errors = compare_pose(live, golden, min_visibility=visibility, visibility_threshold=0.5)
    joints_checked = {e.joint for e in errors}
    assert "right_knee" not in joints_checked, "Low-vis joint should be skipped"
    assert "left_elbow" in joints_checked
    print("  ✅ Visibility filtering: correct")


def test_feedback_generation():
    """Feedback should only be generated for failed joints."""
    errors = [
        PoseError("right_knee", 85.0, 90.0, 5.0, 15.0, True),   # PASS
        PoseError("left_elbow", 165.0, 180.0, 15.0, 10.0, False),  # FAIL
    ]
    feedback = generate_feedback(errors)
    assert len(feedback) == 1, f"Expected 1 feedback, got {len(feedback)}"
    assert "elbow" in feedback[0].lower()
    print(f"  ✅ Feedback generation: \"{feedback[0][:60]}...\"")


def test_vapi_prompt_perfect():
    """Perfect pose should generate a congratulations prompt."""
    errors = [
        PoseError("right_knee", 90.0, 90.0, 0.0, 15.0, True),
    ]
    prompt = generate_vapi_prompt(errors, "downdog")
    assert "great" in prompt.lower() or "perfect" in prompt.lower()
    print(f"  ✅ VAPI perfect prompt: \"{prompt[:60]}...\"")


def test_vapi_prompt_correction():
    """Failed pose should generate a correction prompt."""
    errors = [
        PoseError("right_knee", 60.0, 90.0, 30.0, 15.0, False),
    ]
    prompt = generate_vapi_prompt(errors, "warrior_ii")
    assert "correction" in prompt.lower() or "warrior" in prompt.lower()
    print(f"  ✅ VAPI correction prompt: \"{prompt[:60]}...\"")


def test_pose_score_perfect():
    """Perfect pose should score 100."""
    errors = [
        PoseError("right_knee", 90.0, 90.0, 0.0, 15.0, True),
        PoseError("left_elbow", 180.0, 180.0, 0.0, 10.0, True),
    ]
    score = get_pose_score(errors)
    assert score == 100.0, f"Expected 100.0, got {score}"
    print(f"  ✅ Perfect score: {score}")


def test_pose_score_partial():
    """Partially correct pose should score between 0 and 100."""
    errors = [
        PoseError("right_knee", 90.0, 90.0, 0.0, 15.0, True),    # perfect
        PoseError("left_elbow", 165.0, 180.0, 15.0, 10.0, False), # bad
    ]
    score = get_pose_score(errors)
    assert 0 < score < 100, f"Expected partial score, got {score}"
    print(f"  ✅ Partial score: {score}")


def test_direction_detection():
    """PoseError should correctly identify open vs closed direction."""
    too_open = PoseError("right_knee", 120.0, 90.0, 30.0, 15.0, False)
    too_closed = PoseError("right_knee", 60.0, 90.0, 30.0, 15.0, False)
    assert too_open.direction == "too_open"
    assert too_closed.direction == "too_closed"
    print("  ✅ Direction detection: correct")


if __name__ == "__main__":
    print("=" * 50)
    print("  Heuristic Engine Tests")
    print("=" * 50)

    tests = [
        test_compare_all_pass,
        test_compare_some_fail,
        test_compare_at_boundary,
        test_compare_just_over,
        test_missing_joints,
        test_visibility_filtering,
        test_feedback_generation,
        test_vapi_prompt_perfect,
        test_vapi_prompt_correction,
        test_pose_score_perfect,
        test_pose_score_partial,
        test_direction_detection,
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
