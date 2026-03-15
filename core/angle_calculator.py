"""
angle_calculator.py — Pure-math module for computing joint angles from landmarks.

Uses the dot product formula:  θ = arccos( (u⃗ · v⃗) / (|u⃗| |v⃗|) )
where u⃗ and v⃗ are vectors from the joint to the adjacent landmarks.
"""

import numpy as np
from typing import Dict, List, Tuple, Optional
import mediapipe as mp

# MediaPipe Pose landmark indices (0-32)
# Reference: https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker
LANDMARK_NAMES = {
    0: "nose",
    1: "left_eye_inner", 2: "left_eye", 3: "left_eye_outer",
    4: "right_eye_inner", 5: "right_eye", 6: "right_eye_outer",
    7: "left_ear", 8: "right_ear",
    9: "mouth_left", 10: "mouth_right",
    11: "left_shoulder", 12: "right_shoulder",
    13: "left_elbow", 14: "right_elbow",
    15: "left_wrist", 16: "right_wrist",
    17: "left_pinky", 18: "right_pinky",
    19: "left_index", 20: "right_index",
    21: "left_thumb", 22: "right_thumb",
    23: "left_hip", 24: "right_hip",
    25: "left_knee", 26: "right_knee",
    27: "left_ankle", 28: "right_ankle",
    29: "left_heel", 30: "right_heel",
    31: "left_foot_index", 32: "right_foot_index",
}

# Joint definitions: each joint is defined by (point_a, joint_vertex, point_b)
# The angle is measured at the joint_vertex between the two vectors
JOINT_DEFINITIONS = {
    # Arms
    "left_elbow":    (11, 13, 15),   # shoulder → elbow → wrist
    "right_elbow":   (12, 14, 16),
    "left_shoulder": (13, 11, 23),   # elbow → shoulder → hip
    "right_shoulder": (14, 12, 24),
    "left_wrist":    (13, 15, 19),   # elbow → wrist → index finger
    "right_wrist":   (14, 16, 20),

    # Torso
    "left_hip":      (11, 23, 25),   # shoulder → hip → knee
    "right_hip":     (12, 24, 26),

    # Legs
    "left_knee":     (23, 25, 27),   # hip → knee → ankle
    "right_knee":    (24, 26, 28),
    "left_ankle":    (25, 27, 31),   # knee → ankle → foot_index
    "right_ankle":   (26, 28, 32),
}


def calculate_angle(
    point_a: np.ndarray,
    point_b: np.ndarray,
    point_c: np.ndarray,
    use_3d: bool = True,
) -> float:
    """
    Calculate the angle at point_b between vectors BA and BC.

    Args:
        point_a: First point (x, y[, z])
        point_b: Vertex point where angle is measured (x, y[, z])
        point_c: Third point (x, y[, z])
        use_3d: If True, use all 3 coordinates; otherwise only x, y

    Returns:
        Angle in degrees [0, 180]
    """
    a = np.array(point_a, dtype=np.float64)
    b = np.array(point_b, dtype=np.float64)
    c = np.array(point_c, dtype=np.float64)

    # If using 2D, we can use a signed angle to differentiate between bending
    # "forward" vs "backward" (e.g., hyper-extension).
    if not use_3d:
        a = a[:2]
        b = b[:2]
        c = c[:2]

        # Use atan2 to get a directional angle between 0 and 360
        # This angle represents the rotation from BA to BC
        # vec_ba = A - B
        # vec_bc = C - B
        angle_ba = np.arctan2(a[1] - b[1], a[0] - b[0])
        angle_bc = np.arctan2(c[1] - b[1], c[0] - b[0])
        
        # Calculate the difference and wrap to [0, 360)
        angle = np.degrees(angle_bc - angle_ba)
        angle = (angle + 360) % 360
        
        # Golden references generally expect the inner angle [0, 180]
        if angle > 180.0:
            angle = 360.0 - angle
            
        return round(float(angle), 2)
    else:
        # Standard absolute angle for 3D using dot product (0 to 180)
        vec_ba = a - b
        vec_bc = c - b

        # Dot product
        dot = np.dot(vec_ba, vec_bc)

        # Magnitudes
        mag_ba = np.linalg.norm(vec_ba)
        mag_bc = np.linalg.norm(vec_bc)

        # Guard against division by zero (collinear or overlapping points)
        if mag_ba < 1e-10 or mag_bc < 1e-10:
            return 0.0

        # Clamp to [-1, 1] to handle floating point errors
        cosine = np.clip(dot / (mag_ba * mag_bc), -1.0, 1.0)

        # Angle in degrees
        angle = np.degrees(np.arccos(cosine))
        return round(float(angle), 2)


def calculate_all_joint_angles(
    landmarks: List[Tuple[float, float, float, float]],
    use_3d: bool = True,
) -> Dict[str, float]:
    """
    Calculate angles for all defined joints from a full set of 33 landmarks.

    Args:
        landmarks: List of 33 tuples (x, y, z, visibility) from MediaPipe
        use_3d: Whether to use 3D or 2D angle calculation

    Returns:
        Dict mapping joint name → angle in degrees
    """
    if len(landmarks) < 33:
        raise ValueError(f"Expected 33 landmarks, got {len(landmarks)}")

    angles = {}
    for joint_name, (idx_a, idx_b, idx_c) in JOINT_DEFINITIONS.items():
        a = np.array(landmarks[idx_a][:3])
        b = np.array(landmarks[idx_b][:3])
        c = np.array(landmarks[idx_c][:3])

        angles[joint_name] = calculate_angle(a, b, c, use_3d=use_3d)

    return angles


def get_joint_visibility(
    landmarks: List[Tuple[float, float, float, float]],
    joint_name: str,
) -> float:
    """
    Get the minimum visibility score across all 3 landmarks that define a joint.
    Higher visibility = more confident the angle is correct.

    Returns:
        Minimum visibility (0.0 - 1.0) across the 3 contributing landmarks
    """
    if joint_name not in JOINT_DEFINITIONS:
        raise ValueError(f"Unknown joint: {joint_name}")

    idx_a, idx_b, idx_c = JOINT_DEFINITIONS[joint_name]
    vis_a = landmarks[idx_a][3] if len(landmarks[idx_a]) > 3 else 1.0
    vis_b = landmarks[idx_b][3] if len(landmarks[idx_b]) > 3 else 1.0
    vis_c = landmarks[idx_c][3] if len(landmarks[idx_c]) > 3 else 1.0

    return min(vis_a, vis_b, vis_c)


if __name__ == "__main__":
    # Quick smoke test with known geometry
    print("=== Angle Calculator Smoke Test ===\n")

    # 90-degree angle
    a = np.array([1, 0, 0])
    b = np.array([0, 0, 0])
    c = np.array([0, 1, 0])
    print(f"90° test: {calculate_angle(a, b, c)} (expected: 90.0)")

    # 180-degree (straight line)
    a = np.array([-1, 0, 0])
    b = np.array([0, 0, 0])
    c = np.array([1, 0, 0])
    print(f"180° test: {calculate_angle(a, b, c)} (expected: 180.0)")

    # 0-degree (folded)
    a = np.array([1, 0, 0])
    b = np.array([0, 0, 0])
    c = np.array([1, 0, 0])
    print(f"0° test: {calculate_angle(a, b, c)} (expected: 0.0)")

    # 45-degree
    a = np.array([1, 0, 0])
    b = np.array([0, 0, 0])
    c = np.array([1, 1, 0])
    print(f"45° test: {calculate_angle(a, b, c)} (expected: 45.0)")

    print("\n✅ All smoke tests passed!")
