"""
pose_analyzer.py — End-to-end pipeline orchestrator.

Combines landmark extraction, angle calculation, and heuristic comparison
into a single pipeline that can analyze an image against a golden reference.
"""

import json
import sys
import argparse
from pathlib import Path
from typing import Dict, Optional, Any

# Add project root to path for imports
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.angle_calculator import calculate_all_joint_angles, get_joint_visibility, JOINT_DEFINITIONS
from core.landmark_extractor import extract_landmarks, draw_landmarks
from core.heuristic_engine import (
    GoldenReference,
    compare_pose,
    generate_feedback,
    generate_vapi_prompt,
    get_pose_score,
)


def analyze_image_standalone(
    image_path: str,
    use_3d: bool = True,
    draw_output: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """
    Extract landmarks and compute angles from an image (no comparison).

    Args:
        image_path: Path to the input image
        use_3d: Whether to use 3D angle calculation
        draw_output: Optional path to save annotated image

    Returns:
        Dict with landmarks, angles, etc. or None if no pose detected
    """
    print(f"[1/2] Extracting landmarks from: {image_path}")
    landmarks = extract_landmarks(image_path)
    if not landmarks:
        return None

    print(f"[2/2] Computing angles for {len(JOINT_DEFINITIONS)} joints...")
    angles = calculate_all_joint_angles(landmarks, use_3d=False)

    # Get visibility scores for each joint
    visibility = {}
    for joint_name in JOINT_DEFINITIONS:
        visibility[joint_name] = round(get_joint_visibility(landmarks, joint_name), 4)

    # Draw landmarks if requested
    if draw_output:
        draw_landmarks(image_path, draw_output)

    return {
        "image_path": str(image_path),
        "landmarks_detected": len(landmarks),
        "angles": angles,
        "visibility": visibility,
    }


def analyze_image(
    image_path: str,
    golden_ref_path: str,
    use_3d: bool = True,
    draw_output: Optional[str] = None,
    visibility_threshold: float = 0.5,
) -> Optional[Dict[str, Any]]:
    """
    Full pipeline: extract landmarks, compute angles, compare with golden reference.

    Args:
        image_path: Path to the input image
        golden_ref_path: Path to the golden reference JSON file
        use_3d: Whether to use 3D angle calculation
        draw_output: Optional path to save annotated image
        visibility_threshold: Minimum visibility to consider a joint

    Returns:
        Full analysis report dict or None if no pose detected
    """
    # Step 1: Get the standalone analysis
    result = analyze_image_standalone(image_path, use_3d=use_3d, draw_output=draw_output)
    if not result:
        return None

    # Step 2: Load golden reference
    print(f"[+] Loading golden reference: {golden_ref_path}")
    golden_ref = GoldenReference.from_json(golden_ref_path)

    # Step 3: Compare
    print(f"[+] Comparing against '{golden_ref.pose_name}' reference...")
    errors = compare_pose(
        live_angles=result["angles"],
        golden_ref=golden_ref,
        min_visibility=result["visibility"],
        visibility_threshold=visibility_threshold,
    )

    # Step 4: Generate feedback
    feedback = generate_feedback(errors)
    vapi_prompt = generate_vapi_prompt(errors, golden_ref.pose_name)
    score = get_pose_score(errors)

    # Build comparison results
    comparison = []
    for e in errors:
        comparison.append({
            "joint": e.joint,
            "live_angle": e.live_angle,
            "ideal_angle": e.ideal_angle,
            "delta": e.delta,
            "tolerance": e.tolerance,
            "passed": e.passed,
            "direction": e.direction,
        })

    result.update({
        "pose_name": golden_ref.pose_name,
        "golden_ref_path": str(golden_ref_path),
        "comparison": comparison,
        "feedback": feedback,
        "vapi_prompt": vapi_prompt,
        "pose_score": score,
        "joints_passed": sum(1 for e in errors if e.passed),
        "joints_total": len(errors),
    })

    return result


def print_report(result: Dict[str, Any]) -> None:
    """Pretty-print an analysis report to the console."""
    print("\n" + "=" * 60)
    print(f"  POSE ANALYSIS REPORT")
    print("=" * 60)
    print(f"  Image: {result['image_path']}")

    if "pose_name" in result:
        print(f"  Pose:  {result['pose_name']}")
        print(f"  Score: {result['pose_score']}/100")
        print(f"  Joints: {result['joints_passed']}/{result['joints_total']} passed")
    print("-" * 60)

    # Print angles
    print("\n  JOINT ANGLES:")
    for joint, angle in sorted(result["angles"].items()):
        vis = result["visibility"].get(joint, 0)
        vis_str = "●" if vis > 0.7 else "◐" if vis > 0.3 else "○"
        print(f"    {vis_str} {joint:20s}: {angle:7.2f}°  (vis: {vis:.2f})")

    # Print comparison if available
    if "comparison" in result:
        print(f"\n  COMPARISON vs {result['pose_name'].upper()}:")
        for c in result["comparison"]:
            status = "✅" if c["passed"] else "❌"
            print(f"    {status} {c['joint']:20s}: "
                  f"{c['live_angle']:7.2f}° → ideal {c['ideal_angle']:7.2f}° "
                  f"(Δ{c['delta']:5.1f}°, tol ±{c['tolerance']:.0f}°)")

        if result["feedback"]:
            print(f"\n  CORRECTIONS:")
            for fb in result["feedback"]:
                print(f"    → {fb}")

        print(f"\n  VAPI PROMPT:")
        print(f"    \"{result['vapi_prompt']}\"")

    print("\n" + "=" * 60)


def main():
    parser = argparse.ArgumentParser(
        description="Pose Detection Pipeline — Analyze yoga poses from images"
    )
    parser.add_argument("image", help="Path to the input image")
    parser.add_argument(
        "--golden", "-g",
        help="Path to golden reference JSON (if omitted, shows angles only)",
    )
    parser.add_argument(
        "--draw", "-d",
        help="Path to save annotated image with landmarks",
    )
    parser.add_argument(
        "--json", "-j",
        action="store_true",
        help="Output raw JSON instead of pretty report",
    )
    parser.add_argument(
        "--use-2d",
        action="store_true",
        help="Use 2D angle calculation instead of 3D",
    )

    args = parser.parse_args()

    if args.golden:
        result = analyze_image(
            args.image,
            args.golden,
            use_3d=not args.use_2d,
            draw_output=args.draw,
        )
    else:
        result = analyze_image_standalone(
            args.image,
            use_3d=not args.use_2d,
            draw_output=args.draw,
        )

    if not result:
        print("\n❌ No pose detected in the image!")
        sys.exit(1)

    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print_report(result)


if __name__ == "__main__":
    main()
