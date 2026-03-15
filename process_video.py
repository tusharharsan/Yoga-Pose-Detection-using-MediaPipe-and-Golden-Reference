import sys
import time
import cv2
import numpy as np
import argparse
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import mediapipe as mp
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import (
    PoseLandmarker,
    PoseLandmarkerOptions,
    RunningMode,
)

from core.angle_calculator import (
    calculate_all_joint_angles,
    get_joint_visibility,
    JOINT_DEFINITIONS,
)
from core.heuristic_engine import (
    GoldenReference,
    compare_pose,
    generate_feedback,
    get_pose_score,
)
from live_cam_test import (
    LandmarkSmoother,
    draw_skeleton,
    draw_hud,
    DIFFICULTY_LEVELS,
    VISIBILITY_THRESHOLD,
    MIN_VISIBLE_JOINTS
)

PROJECT_ROOT = Path(__file__).resolve().parent
MODEL_PATH = str(PROJECT_ROOT / "models" / "pose_landmarker_heavy.task")

def process_video(input_path: str, output_path: str, pose_name: str, level: str = "intermediate"):
    print(f"🎬 Processing video: {input_path}")
    print(f"🧘 Target Pose: {pose_name}")
    print(f"⚙️  Difficulty: {level}")
    
    # Load golden ref
    golden_path = PROJECT_ROOT / "golden" / "golden_references" / f"{pose_name}.json"
    if not golden_path.exists():
        print(f"❌ Golden reference not found: {golden_path}")
        return
    golden_ref = GoldenReference.from_json(str(golden_path))

    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        print(f"❌ Could not open video: {input_path}")
        return

    # Get video properties
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # Setup VideoWriter
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    # Load PoseLandmarker
    options = PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    landmarker = PoseLandmarker.create_from_options(options)

    smoother = LandmarkSmoother()
    frame_count = 0
    start_time = time.time()

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_count += 1
        if frame_count % 30 == 0:
            print(f"  Processed {frame_count}/{total_frames} frames...")

        # Convert to RGB for MediaPipe
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        timestamp_ms = int((frame_count / fps) * 1000)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
        
        result = landmarker.detect_for_video(mp_image, timestamp_ms)

        score = 0
        errors = []
        feedback = []
        joint_status = {}
        body_visible = False
        visible_count = 0
        diff = DIFFICULTY_LEVELS[level]

        if result.pose_landmarks and len(result.pose_landmarks) > 0:
            landmarks = [
                (lm.x, lm.y, lm.z, lm.visibility)
                for lm in result.pose_landmarks[0]
            ]

            # Smooth landmarks
            landmarks = smoother.smooth(landmarks)

            # Compute angles in 2D
            angles = calculate_all_joint_angles(landmarks, use_3d=False)

            # Get visibility
            visibility = {}
            for joint_name in JOINT_DEFINITIONS:
                visibility[joint_name] = get_joint_visibility(landmarks, joint_name)

            visible_count = sum(1 for v in visibility.values() if v >= VISIBILITY_THRESHOLD)
            body_visible = visible_count >= MIN_VISIBLE_JOINTS

            # Compare with golden ref
            errors = compare_pose(
                live_angles=angles,
                golden_ref=golden_ref,
                min_visibility=visibility,
                visibility_threshold=VISIBILITY_THRESHOLD,
                tolerance_multiplier=diff["tolerance_mult"],
            )
            feedback = generate_feedback(errors)
            score = get_pose_score(errors) if body_visible else 0

            # Store joint status for skeleton drawing
            joint_status = {e.joint: e.passed for e in errors}

            # Draw
            draw_skeleton(frame, landmarks, height, width, joint_status)
        else:
            smoother.reset()

        # Draw HUD overlay
        if current_display_name := pose_name.replace("_", " ").title():
            pass
        
        draw_hud(frame, current_display_name, score, errors, feedback, fps, 
                 body_visible=body_visible, visible_count=visible_count, 
                 total_joints=len(JOINT_DEFINITIONS), difficulty=level)

        # Write frame to output video
        out.write(frame)

    # Cleanup
    cap.release()
    out.release()
    landmarker.close()

    elapsed = time.time() - start_time
    print(f"\n✅ Finished processing {frame_count} frames in {elapsed:.1f}s")
    print(f"💾 Saved to: {output_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Process video for offline pose testing")
    parser.add_argument("--input", required=True, help="Input video file path")
    parser.add_argument("--output", required=True, help="Output video file path")
    parser.add_argument("--pose", default="downdog", help="Pose to test against")
    parser.add_argument("--level", default="intermediate", help="Difficulty level")
    
    args = parser.parse_args()
    process_video(args.input, args.output, args.pose, args.level)
