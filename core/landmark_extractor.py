"""
landmark_extractor.py — MediaPipe wrapper for extracting 33 pose landmarks from images.

Uses the MediaPipe Tasks API (v0.10+) with PoseLandmarker for extracting
skeletal landmarks from static images.
"""

import cv2
import numpy as np
from pathlib import Path
from typing import List, Tuple, Optional

import mediapipe as mp
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import (
    PoseLandmarker,
    PoseLandmarkerOptions,
    RunningMode,
)

# Default model path
DEFAULT_MODEL_PATH = str(Path(__file__).resolve().parent.parent / "models" / "pose_landmarker_heavy.task")


def _get_landmarker(model_path: str = DEFAULT_MODEL_PATH) -> PoseLandmarker:
    """Create and return a PoseLandmarker instance."""
    options = PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=model_path),
        running_mode=RunningMode.IMAGE,
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    return PoseLandmarker.create_from_options(options)


def extract_landmarks(
    image_path: str,
    model_path: str = DEFAULT_MODEL_PATH,
) -> Optional[List[Tuple[float, float, float, float]]]:
    """
    Extract 33 pose landmarks from a static image using MediaPipe PoseLandmarker.

    Args:
        image_path: Path to the input image
        model_path: Path to the .task model file

    Returns:
        List of 33 tuples (x, y, z, visibility) or None if no pose detected.
        x, y are normalized [0, 1], z is depth relative to hip
    """
    image_path = str(image_path)
    image = cv2.imread(image_path)
    if image is None:
        print(f"[ERROR] Could not read image: {image_path}")
        return None

    # Convert BGR to RGB for MediaPipe
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image_rgb)

    with _get_landmarker(model_path) as landmarker:
        result = landmarker.detect(mp_image)

        if not result.pose_landmarks or len(result.pose_landmarks) == 0:
            print(f"[WARN] No pose detected in: {image_path}")
            return None

        landmarks = []
        for lm in result.pose_landmarks[0]:
            landmarks.append((lm.x, lm.y, lm.z, lm.visibility))

        return landmarks


def extract_landmarks_world(
    image_path: str,
    model_path: str = DEFAULT_MODEL_PATH,
) -> Optional[List[Tuple[float, float, float, float]]]:
    """
    Extract 33 world landmarks (real-world 3D coordinates in meters,
    with the origin at the hip midpoint).

    Returns:
        List of 33 tuples (x, y, z, visibility) in meters, or None
    """
    image_path = str(image_path)
    image = cv2.imread(image_path)
    if image is None:
        print(f"[ERROR] Could not read image: {image_path}")
        return None

    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image_rgb)

    with _get_landmarker(model_path) as landmarker:
        result = landmarker.detect(mp_image)

        if not result.pose_world_landmarks or len(result.pose_world_landmarks) == 0:
            print(f"[WARN] No pose detected in: {image_path}")
            return None

        landmarks = []
        for lm in result.pose_world_landmarks[0]:
            landmarks.append((lm.x, lm.y, lm.z, lm.visibility))

        return landmarks


def draw_landmarks(
    image_path: str,
    output_path: str,
    model_path: str = DEFAULT_MODEL_PATH,
) -> bool:
    """
    Draw pose landmarks on an image and save the annotated result.

    Args:
        image_path: Path to input image
        output_path: Path to save annotated image
        model_path: Path to the .task model file

    Returns:
        True if successful, False otherwise
    """
    image = cv2.imread(str(image_path))
    if image is None:
        print(f"[ERROR] Could not read image: {image_path}")
        return False

    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image_rgb)

    with _get_landmarker(model_path) as landmarker:
        result = landmarker.detect(mp_image)

        if not result.pose_landmarks or len(result.pose_landmarks) == 0:
            print(f"[WARN] No pose detected in: {image_path}")
            return False

        # Draw landmarks manually (since mp.solutions.drawing_utils is gone)
        annotated = image.copy()
        h, w = annotated.shape[:2]

        # Define connections (MediaPipe pose connections)
        POSE_CONNECTIONS = [
            (0, 1), (1, 2), (2, 3), (3, 7),
            (0, 4), (4, 5), (5, 6), (6, 8),
            (9, 10),
            (11, 12), (11, 13), (13, 15), (15, 17), (15, 19), (15, 21),
            (12, 14), (14, 16), (16, 18), (16, 20), (16, 22),
            (11, 23), (12, 24), (23, 24),
            (23, 25), (25, 27), (27, 29), (27, 31),
            (24, 26), (26, 28), (28, 30), (28, 32),
        ]

        landmarks = result.pose_landmarks[0]

        # Draw connections
        for start_idx, end_idx in POSE_CONNECTIONS:
            if start_idx < len(landmarks) and end_idx < len(landmarks):
                start = landmarks[start_idx]
                end = landmarks[end_idx]
                pt1 = (int(start.x * w), int(start.y * h))
                pt2 = (int(end.x * w), int(end.y * h))
                cv2.line(annotated, pt1, pt2, (0, 255, 0), 2)

        # Draw landmark points
        for lm in landmarks:
            cx, cy = int(lm.x * w), int(lm.y * h)
            cv2.circle(annotated, (cx, cy), 5, (0, 0, 255), -1)

        # Save
        output_dir = Path(output_path).parent
        output_dir.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(output_path), annotated)
        print(f"[OK] Saved annotated image: {output_path}")
        return True


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python landmark_extractor.py <image_path> [--draw <output_path>]")
        sys.exit(1)

    img_path = sys.argv[1]
    print(f"=== Extracting landmarks from: {img_path} ===\n")

    landmarks = extract_landmarks(img_path)
    if landmarks:
        print(f"Detected {len(landmarks)} landmarks:")
        from core.angle_calculator import LANDMARK_NAMES
        for i, (x, y, z, vis) in enumerate(landmarks):
            name = LANDMARK_NAMES.get(i, f"landmark_{i}")
            print(f"  [{i:2d}] {name:20s}: x={x:.4f}, y={y:.4f}, z={z:.4f}, vis={vis:.4f}")
    else:
        print("No pose detected!")
        sys.exit(1)

    # Optional: draw landmarks
    if "--draw" in sys.argv:
        idx = sys.argv.index("--draw")
        out_path = sys.argv[idx + 1] if idx + 1 < len(sys.argv) else "annotated_output.png"
        draw_landmarks(img_path, out_path)
