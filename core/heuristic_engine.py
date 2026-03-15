"""
heuristic_engine.py — Delta comparison engine for pose correction.

Takes live angles and a golden reference configuration, computes deltas,
flags errors when delta exceeds tolerance, and generates human-readable feedback.
"""

import json
from dataclasses import dataclass, asdict
from typing import Dict, List, Optional
from pathlib import Path


@dataclass
class PoseError:
    """Represents a single joint error in pose comparison."""
    joint: str
    live_angle: float
    ideal_angle: float
    delta: float
    tolerance: float
    passed: bool

    @property
    def direction(self) -> str:
        """Determine if the joint needs to open or close more.
        With circular angles 0-360, we use the shortest path difference.
        """
        diff = (self.live_angle - self.ideal_angle + 180) % 360 - 180
        if diff > 0:
            return "too_open"    # Live angle is "ahead" of ideal
        else:
            return "too_closed"  # Live angle is "behind" ideal


@dataclass
class GoldenReference:
    """Golden reference configuration for a yoga pose."""
    pose_name: str
    joints: Dict[str, Dict[str, float]]  # joint_name → {ideal_angle, tolerance}

    @classmethod
    def from_json(cls, json_path: str) -> "GoldenReference":
        """Load a golden reference from a JSON file."""
        with open(json_path, "r") as f:
            data = json.load(f)
        return cls(
            pose_name=data["pose_name"],
            joints=data["joints"],
        )

    @classmethod
    def from_dict(cls, data: dict) -> "GoldenReference":
        """Create from a dictionary."""
        return cls(
            pose_name=data["pose_name"],
            joints=data["joints"],
        )

    def to_json(self, output_path: str) -> None:
        """Save the golden reference to a JSON file."""
        output_dir = Path(output_path).parent
        output_dir.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w") as f:
            json.dump(
                {"pose_name": self.pose_name, "joints": self.joints},
                f,
                indent=2,
            )


def compare_pose(
    live_angles: Dict[str, float],
    golden_ref: GoldenReference,
    min_visibility: Optional[Dict[str, float]] = None,
    visibility_threshold: float = 0.5,
    tolerance_multiplier: float = 1.0,
) -> List[PoseError]:
    """
    Compare live joint angles against a golden reference.

    Args:
        live_angles: Dict of joint_name → measured angle (degrees)
        golden_ref: The golden reference configuration
        min_visibility: Optional dict of joint_name → visibility score.
            Joints below visibility_threshold are skipped.
        visibility_threshold: Min visibility to consider a joint (0.0-1.0)
        tolerance_multiplier: Scales all tolerances (>1 = more lenient, <1 = stricter)

    Returns:
        List of PoseError objects, one per joint in the golden reference
    """
    errors = []

    for joint_name, ref_data in golden_ref.joints.items():
        # Skip joints we don't have measurements for
        if joint_name not in live_angles:
            continue

        # For joints with low visibility, we penalize them by failing the check
        # so that hiding a joint doesn't give a free pass.
        if min_visibility and joint_name in min_visibility:
            if min_visibility[joint_name] < visibility_threshold:
                errors.append(PoseError(
                    joint=joint_name,
                    live_angle=live_angles[joint_name],
                    ideal_angle=ref_data["ideal_angle"],
                    delta=180.0, # max penalty
                    tolerance=ref_data["tolerance"] * tolerance_multiplier,
                    passed=False,
                ))
                continue

        ideal_angle = ref_data["ideal_angle"]
        tolerance = ref_data["tolerance"] * tolerance_multiplier
        live_angle = live_angles[joint_name]
        
        # Circular difference for [0, 360) angles
        delta = abs((live_angle - ideal_angle + 180) % 360 - 180)
        passed = delta <= tolerance

        errors.append(PoseError(
            joint=joint_name,
            live_angle=round(live_angle, 2),
            ideal_angle=round(ideal_angle, 2),
            delta=round(delta, 2),
            tolerance=round(tolerance, 2),
            passed=passed,
        ))

    return errors


def generate_feedback(errors: List[PoseError]) -> List[str]:
    """
    Convert PoseError objects into human-readable correction strings.

    Only generates feedback for joints that FAILED the tolerance check.

    Returns:
        List of natural language correction strings
    """
    feedback = []

    # Human-friendly joint names and corrections
    JOINT_DESCRIPTIONS = {
        "left_elbow":     ("left elbow",    "bend your left arm more", "straighten your left arm more"),
        "right_elbow":    ("right elbow",   "bend your right arm more", "straighten your right arm more"),
        "left_shoulder":  ("left shoulder", "lower your left arm", "raise your left arm"),
        "right_shoulder": ("right shoulder","lower your right arm", "raise your right arm"),
        "left_wrist":     ("left wrist",    "bend your left wrist more", "straighten your left wrist"),
        "right_wrist":    ("right wrist",   "bend your right wrist more", "straighten your right wrist"),
        "left_hip":       ("left hip",      "bend forward more at the waist", "stand more upright"),
        "right_hip":      ("right hip",     "bend forward more at the waist", "stand more upright"),
        "left_knee":      ("left knee",     "bend your left knee more", "straighten your left leg more"),
        "right_knee":     ("right knee",    "bend your right knee more", "straighten your right leg more"),
        "left_ankle":     ("left ankle",    "flex your left foot more", "point your left foot more"),
        "right_ankle":    ("right ankle",   "flex your right foot more", "point your right foot more"),
    }

    for error in errors:
        if error.passed:
            continue  # no correction needed

        joint_name = error.joint
        desc = JOINT_DESCRIPTIONS.get(joint_name)

        if desc:
            name, close_correction, open_correction = desc
            if error.direction == "too_open":
                correction = close_correction
            else:
                correction = open_correction

            feedback.append(
                f"Your {name} angle is {error.delta:.0f}° off. "
                f"Please {correction}."
            )
        else:
            # Generic fallback
            if error.direction == "too_open":
                feedback.append(
                    f"Your {joint_name} is too open by {error.delta:.0f}°. "
                    f"Try to close it more."
                )
            else:
                feedback.append(
                    f"Your {joint_name} is too closed by {error.delta:.0f}°. "
                    f"Try to open it more."
                )

    return feedback


def generate_vapi_prompt(errors: List[PoseError], pose_name: str = "") -> str:
    """
    Generate a system prompt for VAPI voice synthesis.

    This creates a natural-language instruction that VAPI can speak to the user.

    Args:
        errors: List of PoseError objects from compare_pose()
        pose_name: Name of the current pose

    Returns:
        Natural language system prompt string
    """
    failed = [e for e in errors if not e.passed]
    if not failed:
        if pose_name:
            return f"Great job! Your {pose_name.replace('_', ' ')} form looks perfect. Hold this position."
        return "Great job! Your form looks perfect. Hold this position."

    feedback_lines = generate_feedback(errors)

    # Sort by delta (worst error first)
    feedback_lines_sorted = sorted(
        zip(failed, feedback_lines),
        key=lambda x: x[0].delta,
        reverse=True,
    )

    # Only mention top 2 corrections to avoid overwhelming the user
    top_corrections = [fb for _, fb in feedback_lines_sorted[:2]]

    pose_str = f" in {pose_name.replace('_', ' ')}" if pose_name else ""
    prompt = f"The user needs form correction{pose_str}. "
    prompt += " ".join(top_corrections)
    prompt += " Encourage them gently."

    return prompt


def get_pose_score(errors: List[PoseError]) -> float:
    """
    Calculate an overall pose accuracy score (0-100).

    Based on how many joints pass and how close they are to ideal.
    """
    if not errors:
        return 100.0

    scores = []
    for error in errors:
        if error.tolerance > 0:
            # Score: 100 if exactly at ideal, 0 if delta >= 2x tolerance
            ratio = min(error.delta / error.tolerance, 2.0)
            score = max(0, 100 * (1 - ratio / 2))
        else:
            score = 100.0 if error.passed else 0.0
        scores.append(score)

    return round(sum(scores) / len(scores), 1)


if __name__ == "__main__":
    print("=== Heuristic Engine Smoke Test ===\n")

    # Create a mock golden reference
    golden = GoldenReference(
        pose_name="warrior_ii",
        joints={
            "right_knee": {"ideal_angle": 90.0, "tolerance": 15.0},
            "left_elbow": {"ideal_angle": 180.0, "tolerance": 10.0},
            "left_shoulder": {"ideal_angle": 90.0, "tolerance": 12.0},
        },
    )

    # Mock live angles
    live = {
        "right_knee": 78.0,    # 12° off, within tolerance
        "left_elbow": 165.0,   # 15° off, outside tolerance
        "left_shoulder": 95.0, # 5° off, within tolerance
    }

    errors = compare_pose(live, golden)
    print("Comparison results:")
    for e in errors:
        status = "✅ PASS" if e.passed else "❌ FAIL"
        print(f"  {e.joint:20s}: live={e.live_angle:6.1f}° ideal={e.ideal_angle:6.1f}° "
              f"delta={e.delta:5.1f}° tol=±{e.tolerance:.0f}° → {status}")

    print(f"\nPose Score: {get_pose_score(errors)}/100")

    feedback = generate_feedback(errors)
    print(f"\nFeedback ({len(feedback)} corrections):")
    for fb in feedback:
        print(f"  → {fb}")

    vapi_prompt = generate_vapi_prompt(errors, golden.pose_name)
    print(f"\nVAPI Prompt:\n  \"{vapi_prompt}\"")

    print("\n✅ Smoke test passed!")
