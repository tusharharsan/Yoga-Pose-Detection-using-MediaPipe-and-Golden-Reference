"""
debounce.py — Temporal debounces and cooldown logic for real-time pose correction.

Implements the debouncing strategy from the architecture doc:
  - Temporal Threshold: Error must persist for 60 continuous frames (~2 sec at 30fps)
  - API Cooldown: After sending to VAPI, mute for 5 seconds
"""

import time
from dataclasses import dataclass, field
from typing import Dict, Optional, Set


@dataclass
class ErrorTracker:
    """Tracks how long a specific joint error has persisted."""
    joint: str
    consecutive_frames: int = 0
    first_seen: float = 0.0
    last_seen: float = 0.0
    acknowledged: bool = False


class DebounceManager:
    """
    Manages temporal debouncing and cooldown for real-time pose feedback.

    The flow:
      1. Each frame, call `update()` with the set of joints currently in error
      2. `get_actionable_errors()` returns ONLY errors that have persisted
         long enough to warrant feedback
      3. After sending to VAPI, call `acknowledge()` to start the cooldown
    """

    def __init__(
        self,
        temporal_threshold_frames: int = 60,
        api_cooldown_seconds: float = 5.0,
        fps: int = 30,
    ):
        self.temporal_threshold_frames = temporal_threshold_frames
        self.api_cooldown_seconds = api_cooldown_seconds
        self.fps = fps

        # Active error trackers: joint_name → ErrorTracker
        self._trackers: Dict[str, ErrorTracker] = {}

        # Cooldown state
        self._last_acknowledged_time: float = 0.0
        self._is_on_cooldown: bool = False

    @property
    def temporal_threshold_seconds(self) -> float:
        return self.temporal_threshold_frames / self.fps

    @property
    def is_on_cooldown(self) -> bool:
        """Check if we're still in cooldown period after last VAPI send."""
        if not self._is_on_cooldown:
            return False

        elapsed = time.time() - self._last_acknowledged_time
        if elapsed >= self.api_cooldown_seconds:
            self._is_on_cooldown = False
            return False

        return True

    @property
    def cooldown_remaining(self) -> float:
        """Seconds remaining in cooldown, or 0 if not in cooldown."""
        if not self.is_on_cooldown:
            return 0.0
        elapsed = time.time() - self._last_acknowledged_time
        return max(0, self.api_cooldown_seconds - elapsed)

    def update(self, failed_joints: Set[str]) -> None:
        """
        Update trackers with the current frame's failed joints.

        Call this EVERY frame.

        Args:
            failed_joints: Set of joint names currently in error
        """
        now = time.time()

        # Update existing trackers
        for joint in list(self._trackers.keys()):
            if joint in failed_joints:
                # Error persists
                self._trackers[joint].consecutive_frames += 1
                self._trackers[joint].last_seen = now
            else:
                # Error resolved — remove tracker (reset)
                del self._trackers[joint]

        # Create trackers for new errors
        for joint in failed_joints:
            if joint not in self._trackers:
                self._trackers[joint] = ErrorTracker(
                    joint=joint,
                    consecutive_frames=1,
                    first_seen=now,
                    last_seen=now,
                )

    def get_actionable_errors(self) -> Set[str]:
        """
        Get joints whose errors have persisted long enough to warrant feedback.

        Returns:
            Set of joint names that should be corrected
        """
        if self.is_on_cooldown:
            return set()

        actionable = set()
        for joint, tracker in self._trackers.items():
            if (tracker.consecutive_frames >= self.temporal_threshold_frames
                    and not tracker.acknowledged):
                actionable.add(joint)

        return actionable

    def acknowledge(self, joints: Optional[Set[str]] = None) -> None:
        """
        Mark errors as acknowledged (sent to VAPI) and start cooldown.

        Args:
            joints: Specific joints to acknowledge. If None, acknowledges all actionable.
        """
        if joints is None:
            joints = self.get_actionable_errors()

        for joint in joints:
            if joint in self._trackers:
                self._trackers[joint].acknowledged = True
                self._trackers[joint].consecutive_frames = 0

        self._last_acknowledged_time = time.time()
        self._is_on_cooldown = True

    def reset(self) -> None:
        """Reset all trackers and cooldown state."""
        self._trackers.clear()
        self._is_on_cooldown = False
        self._last_acknowledged_time = 0.0

    def get_status(self) -> Dict:
        """Get a snapshot of the current debounce state (for debugging)."""
        return {
            "trackers": {
                joint: {
                    "consecutive_frames": t.consecutive_frames,
                    "threshold": self.temporal_threshold_frames,
                    "progress": f"{t.consecutive_frames}/{self.temporal_threshold_frames}",
                    "acknowledged": t.acknowledged,
                }
                for joint, t in self._trackers.items()
            },
            "is_on_cooldown": self.is_on_cooldown,
            "cooldown_remaining": round(self.cooldown_remaining, 1),
        }


if __name__ == "__main__":
    print("=== Debounce Manager Demo ===\n")

    # Simulate at 30fps with threshold of 10 frames for demo
    dm = DebounceManager(temporal_threshold_frames=10, api_cooldown_seconds=3, fps=30)

    print("Simulating 15 frames with right_knee error...")
    for frame in range(15):
        dm.update({"right_knee"})
        actionable = dm.get_actionable_errors()
        if actionable:
            print(f"  Frame {frame + 1}: 🚨 ACTIONABLE: {actionable}")
            dm.acknowledge(actionable)
            print(f"  → Acknowledged! Cooldown started ({dm.api_cooldown_seconds}s)")
        else:
            status = dm.get_status()
            tracker = status["trackers"].get("right_knee", {})
            progress = tracker.get("progress", "N/A")
            cooldown = status.get("is_on_cooldown", False)
            print(f"  Frame {frame + 1}: progress={progress}, cooldown={cooldown}")

    print("\n✅ Demo complete!")
