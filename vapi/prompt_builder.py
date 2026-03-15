"""
prompt_builder.py — Translates PoseError objects into natural language prompts for VAPI.

Converts geometric pose errors into conversational coaching instructions
that VAPI can speak to the user in real-time.
"""

import sys
from pathlib import Path
from typing import List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.heuristic_engine import PoseError, generate_vapi_prompt


# Yoga-specific coaching templates
COACHING_TEMPLATES = {
    # Pose-specific coaching styles
    "downdog": {
        "greeting": "Let's work on your Downward Dog pose.",
        "perfect": "Beautiful Downward Dog! Your alignment is excellent. Keep pressing through your palms.",
        "encouragement": [
            "You're doing great, just a small adjustment.",
            "Almost there, let me help you fine-tune.",
        ],
    },
    "chaturanga_dandasana": {
        "greeting": "Let's practice Chaturanga Dandasana, the four-limbed staff pose.",
        "perfect": "Excellent Chaturanga! Your body is forming a perfect plank. Hold strong!",
        "encouragement": [
            "Chaturanga is challenging, you're doing well.",
            "Keep your core engaged, small adjustment needed.",
        ],
    },
    "sukhasana": {
        "greeting": "Let's settle into Sukhasana, the easy seated pose.",
        "perfect": "Wonderful Sukhasana! Your spine is beautifully aligned. Breathe deeply.",
        "encouragement": [
            "Relax into the pose, just a gentle adjustment.",
            "Good posture! Let me help you refine it.",
        ],
    },
    "tadasana": {
        "greeting": "Let's practice Tadasana, the Mountain Pose. Stand tall and grounded.",
        "perfect": "Excellent Tadasana! You're standing strong like a mountain. Hold steady and breathe.",
        "encouragement": [
            "Great standing pose! Just a small alignment tweak.",
            "Almost perfect posture, let me help you adjust.",
        ],
    },
}

DEFAULT_TEMPLATE = {
    "greeting": "Let's work on this yoga pose together.",
    "perfect": "Great form! Hold this position and breathe steadily.",
    "encouragement": [
        "You're doing well, just a small correction needed.",
        "Almost perfect, let me guide you.",
    ],
}


def build_session_greeting(pose_name: str) -> str:
    """Generate a greeting prompt for starting a pose session."""
    template = COACHING_TEMPLATES.get(pose_name, DEFAULT_TEMPLATE)
    return template["greeting"]


def build_correction_prompt(
    errors: List[PoseError],
    pose_name: str = "",
    include_encouragement: bool = True,
) -> str:
    """
    Build a full VAPI-ready correction prompt from pose errors.

    Args:
        errors: List of PoseError from heuristic engine
        pose_name: Current pose name
        include_encouragement: Whether to add encouraging words

    Returns:
        Natural language prompt string for VAPI
    """
    # Use the core engine's prompt generator
    prompt = generate_vapi_prompt(errors, pose_name)

    # Add encouragement if requested
    if include_encouragement and any(not e.passed for e in errors):
        template = COACHING_TEMPLATES.get(pose_name, DEFAULT_TEMPLATE)
        import random
        encouragement = random.choice(template["encouragement"])
        prompt = f"{encouragement} {prompt}"

    return prompt


def build_perfect_pose_prompt(pose_name: str) -> str:
    """Generate a congratulations prompt when the pose is perfect."""
    template = COACHING_TEMPLATES.get(pose_name, DEFAULT_TEMPLATE)
    return template["perfect"]


def build_system_instruction() -> str:
    """
    Build the base system instruction for the VAPI voice assistant.

    This sets the AI's persona and behavior rules.
    """
    return (
        "You are a friendly and encouraging AI yoga coach. "
        "You are guiding the user through yoga poses in real-time. "
        "When giving corrections, be specific but gentle. "
        "Use short, clear sentences that are easy to follow while holding a pose. "
        "Always encourage the user and acknowledge their effort. "
        "Never be critical or harsh. "
        "If the user's form is good, praise them and remind them to breathe. "
        "Keep your responses under 2 sentences."
    )


if __name__ == "__main__":
    print("=== Prompt Builder Demo ===\n")

    print(f"System Instruction:\n  \"{build_system_instruction()}\"\n")

    for pose in ["downdog", "chaturanga_dandasana", "sukhasana"]:
        print(f"Greeting ({pose}): \"{build_session_greeting(pose)}\"")
        print(f"Perfect  ({pose}): \"{build_perfect_pose_prompt(pose)}\"")
        print()
