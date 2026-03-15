"""
golden_reference_generator.py — Process yoga dataset images to create golden reference JSONs.

For each pose folder in the dataset:
  1. Run MediaPipe on every image to extract landmarks
  2. Compute joint angles for each image
  3. Average across all images to get robust ideal angles
  4. Use standard deviation to auto-set tolerance values
  5. Output a golden reference JSON per pose
"""

import json
import sys
import os
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.landmark_extractor import extract_landmarks
from core.angle_calculator import calculate_all_joint_angles, JOINT_DEFINITIONS

# Default tolerance bounds — intentionally generous for real-world webcam use
# Camera angle, body proportions, and lighting all cause variance
MIN_TOLERANCE = 15.0  # Minimum tolerance in degrees
MAX_TOLERANCE = 40.0  # Maximum tolerance in degrees
STD_MULTIPLIER = 2.0  # Tolerance = STD_MULTIPLIER × standard deviation


def process_single_image(
    image_path: str,
    use_3d: bool = True,
) -> Optional[Dict[str, float]]:
    """
    Extract landmarks and compute angles for a single image.

    Returns:
        Dict of joint_name → angle, or None if no pose detected
    """
    landmarks = extract_landmarks(image_path)
    if not landmarks:
        return None

    angles = calculate_all_joint_angles(landmarks, use_3d=use_3d)
    return angles


def process_pose_folder(
    folder_path: str,
    pose_name: str,
    use_3d: bool = True,
) -> Optional[Dict]:
    """
    Process all images in a pose folder and compute averaged golden reference.

    Args:
        folder_path: Path to folder containing images of ONE pose
        pose_name: Name for this pose
        use_3d: Whether to use 3D angle calculation

    Returns:
        Golden reference dict with averaged angles and computed tolerances
    """
    folder = Path(folder_path)
    image_extensions = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
    image_files = sorted([
        f for f in folder.iterdir()
        if f.suffix.lower() in image_extensions
    ])

    if not image_files:
        print(f"[WARN] No images found in: {folder_path}")
        return None

    print(f"\n{'=' * 50}")
    print(f"  Processing pose: {pose_name}")
    print(f"  Folder: {folder_path}")
    print(f"  Images found: {len(image_files)}")
    print(f"{'=' * 50}")

    # Collect angles from all images
    all_angles: Dict[str, List[float]] = {joint: [] for joint in JOINT_DEFINITIONS}
    success_count = 0

    for i, img_path in enumerate(image_files):
        print(f"  [{i + 1}/{len(image_files)}] Processing: {img_path.name}...", end=" ")
        angles = process_single_image(str(img_path), use_3d=use_3d)

        if angles:
            success_count += 1
            for joint, angle in angles.items():
                all_angles[joint].append(angle)
            print(f"✅")
        else:
            print(f"❌ (no pose detected)")

    if success_count == 0:
        print(f"[ERROR] No poses detected in any image for {pose_name}!")
        return None

    print(f"\n  Successfully processed: {success_count}/{len(image_files)} images")

    # Compute averaged angles and tolerances
    joints = {}
    for joint_name, angle_list in all_angles.items():
        if not angle_list:
            continue

        arr = np.array(angle_list)
        mean_angle = float(np.mean(arr))
        std_angle = float(np.std(arr))

        # Tolerance = STD_MULTIPLIER × std_dev, clamped to [MIN, MAX]
        tolerance = np.clip(STD_MULTIPLIER * std_angle, MIN_TOLERANCE, MAX_TOLERANCE)

        joints[joint_name] = {
            "ideal_angle": round(mean_angle, 2),
            "tolerance": round(float(tolerance), 2),
            "std_dev": round(std_angle, 2),
            "sample_count": len(angle_list),
        }

    golden_ref = {
        "pose_name": pose_name,
        "total_images": len(image_files),
        "successful_extractions": success_count,
        "joints": joints,
    }

    return golden_ref


def generate_all_golden_references(
    dataset_path: str,
    output_dir: str,
    skip_folders: Optional[List[str]] = None,
    use_3d: bool = True,
) -> List[str]:
    """
    Process the entire yoga dataset and generate golden references for each pose.

    Args:
        dataset_path: Path to the root yoga_sample_dataset folder
        output_dir: Directory to save golden reference JSON files
        skip_folders: Folder names to skip (e.g., resized duplicates)
        use_3d: Whether to use 3D angle calculations

    Returns:
        List of output file paths
    """
    dataset = Path(dataset_path)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    if skip_folders is None:
        skip_folders = []

    # Auto-detect pose folders (skip resize_ prefixed and specified skip folders)
    pose_folders = sorted([
        d for d in dataset.iterdir()
        if d.is_dir()
        and not d.name.startswith("resize_")
        and d.name not in skip_folders
        and d.name != "tot"  # skip mixed-pose folder
    ])

    print(f"\n🧘 Golden Reference Generator")
    print(f"   Dataset: {dataset_path}")
    print(f"   Output:  {output_dir}")
    print(f"   Poses:   {[d.name for d in pose_folders]}")
    print(f"   Skipped: resize_*, tot, {skip_folders}")

    output_files = []
    for pose_dir in pose_folders:
        pose_name = pose_dir.name
        golden = process_pose_folder(str(pose_dir), pose_name, use_3d=use_3d)

        if golden:
            output_file = output / f"{pose_name}.json"
            with open(output_file, "w") as f:
                json.dump(golden, f, indent=2)
            print(f"\n  💾 Saved: {output_file}")
            output_files.append(str(output_file))

            # Print summary
            print(f"  Summary for {pose_name}:")
            for joint, data in golden["joints"].items():
                print(f"    {joint:20s}: {data['ideal_angle']:7.2f}° ± {data['tolerance']:.1f}° "
                      f"(σ={data['std_dev']:.1f}°, n={data['sample_count']})")

    print(f"\n{'=' * 50}")
    print(f"  ✅ Generated {len(output_files)} golden references!")
    print(f"{'=' * 50}")

    return output_files


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Generate golden reference configs from yoga dataset images"
    )
    parser.add_argument(
        "--dataset", "-d",
        default=str(Path(__file__).resolve().parent.parent / "yoga_sample_dataset"),
        help="Path to yoga_sample_dataset folder",
    )
    parser.add_argument(
        "--output", "-o",
        default=str(Path(__file__).resolve().parent / "golden_references"),
        help="Output directory for golden reference JSONs",
    )
    parser.add_argument(
        "--use-2d",
        action="store_true",
        help="Use 2D angle calculation instead of 3D",
    )

    args = parser.parse_args()

    generate_all_golden_references(
        dataset_path=args.dataset,
        output_dir=args.output,
        use_3d=not args.use_2d,
    )
