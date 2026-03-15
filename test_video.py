import cv2
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import PoseLandmarker, PoseLandmarkerOptions, RunningMode
import time
from core.angle_calculator import calculate_all_joint_angles, get_joint_visibility, JOINT_DEFINITIONS
from core.heuristic_engine import GoldenReference, compare_pose, get_pose_score

cap = cv2.VideoCapture("DownDOgePOse.mp4")
if not cap.isOpened():
    print("Cannot open video")
    exit()

total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
fps = cap.get(cv2.CAP_PROP_FPS)

# fast forward to middle of the video
cap.set(cv2.CAP_PROP_POS_FRAMES, total_frames // 2)

model_path = "models/pose_landmarker_heavy.task"
options = PoseLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=model_path),
    running_mode=RunningMode.IMAGE,
    num_poses=1
)
landmarker = PoseLandmarker.create_from_options(options)

golden_ref = GoldenReference.from_json("golden/golden_references/downdog.json")

for i in range(5):
    ret, frame = cap.read()
    if not ret: break

    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
    result = landmarker.detect(mp_image)

    if result.pose_landmarks and len(result.pose_landmarks) > 0:
        landmarks = [(lm.x, lm.y, lm.z, lm.visibility) for lm in result.pose_landmarks[0]]
        angles_3d = calculate_all_joint_angles(landmarks, use_3d=True)
        angles_2d = calculate_all_joint_angles(landmarks, use_3d=False)

        visibility = {j: get_joint_visibility(landmarks, j) for j in JOINT_DEFINITIONS}

        errors = compare_pose(angles_3d, golden_ref, min_visibility=visibility, visibility_threshold=0.2, tolerance_multiplier=1.0)
        
        print(f"--- Frame {total_frames//2 + i} ---")
        for e in errors:
            status = "PASS" if e.passed else "FAIL"
            print(f"{e.joint:15s} | 3D Live: {e.live_angle:6.1f} | 2D Live: {angles_2d[e.joint]:6.1f} | Ideal: {e.ideal_angle:6.1f} | Tol: {e.tolerance:4.1f} | {status} | Vis: {visibility[e.joint]:.2f}")
        
cap.release()
landmarker.close()
