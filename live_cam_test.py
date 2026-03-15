"""
live_cam_test.py — Live webcam pose testing with real-time visual feedback.

Opens your webcam, shows a reference pose image and golden reference,
then tracks your body in real-time and gives visual + text feedback
on whether you're matching the target pose.

Controls:
  1/2/3   — Switch between poses (downdog, chaturanga, sukhasana)
  SPACE   — Freeze/unfreeze the frame
  R       — Reset score
  Q/ESC   — Quit

Usage:
  source venv/bin/activate
  python live_cam_test.py
  python live_cam_test.py --pose downdog
  python live_cam_test.py --pose sukhasana --camera 0
"""

import sys
import time
import json
import argparse
import threading
import glob
import cv2
import numpy as np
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
    LANDMARK_NAMES,
)
from core.heuristic_engine import (
    GoldenReference,
    compare_pose,
    generate_feedback,
    get_pose_score,
)

# ── Paths ──────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent
MODEL_PATH = str(PROJECT_ROOT / "models" / "pose_landmarker_heavy.task")
GOLDEN_DIR = PROJECT_ROOT / "golden" / "golden_references"

# All available poses — press the number key to switch
AVAILABLE_POSES = [
    {"id": "downdog",            "golden": str(GOLDEN_DIR / "downdog.json"),            "display": "Downward Dog"},
    {"id": "chaturanga_dandasana","golden": str(GOLDEN_DIR / "chaturanga_dandasana.json"),"display": "Chaturanga Dandasana"},
    {"id": "sukhasana",          "golden": str(GOLDEN_DIR / "sukhasana.json"),          "display": "Sukhasana (Easy Seat)"},
    {"id": "tadasana",           "golden": str(GOLDEN_DIR / "tadasana.json"),           "display": "Tadasana (Mountain)"},
    {"id": "trikonasana",        "golden": str(GOLDEN_DIR / "trikonasana.json"),        "display": "Trikonasana (Triangle)"},
    {"id": "veerabhadrasana",    "golden": str(GOLDEN_DIR / "veerabhadrasana.json"),    "display": "Veerabhadrasana (Warrior)"},
    {"id": "vrukshasana",        "golden": str(GOLDEN_DIR / "vrukshasana.json"),        "display": "Vrukshasana (Tree)"},
    {"id": "natarajasana",       "golden": str(GOLDEN_DIR / "natarajasana.json"),       "display": "Natarajasana (Dancer)"},
    {"id": "ardha_chandrasana",  "golden": str(GOLDEN_DIR / "ardha_chandrasana.json"),  "display": "Ardha Chandrasana (Half Moon)"},
    {"id": "baddha_konasana",    "golden": str(GOLDEN_DIR / "baddha_konasana.json"),    "display": "Baddha Konasana (Butterfly)"},
    {"id": "utkata_konasana",    "golden": str(GOLDEN_DIR / "utkata_konasana.json"),    "display": "Utkata Konasana (Goddess)"},
]
# Quick lookup by id
POSE_LOOKUP = {p["id"]: p for p in AVAILABLE_POSES}

# ── Drawing constants ──────────────────────────────────────────────
POSE_CONNECTIONS = [
    (11, 13), (13, 15), (15, 19),  # left arm
    (12, 14), (14, 16), (16, 20),  # right arm
    (11, 12),                       # shoulders
    (11, 23), (12, 24), (23, 24),  # torso
    (23, 25), (25, 27), (27, 31),  # left leg
    (24, 26), (26, 28), (28, 32),  # right leg
]

# Colors (BGR)
COLOR_PASS = (0, 220, 0)       # green
COLOR_FAIL = (0, 0, 255)       # red
COLOR_WARN = (0, 180, 255)     # orange
COLOR_TEXT = (255, 255, 255)    # white
COLOR_BG = (30, 30, 30)        # dark gray
COLOR_SKELETON = (0, 255, 200) # cyan

# ── Difficulty levels ──────────────────────────────────────────
DIFFICULTY_LEVELS = {
    "beginner": {
        "label": "🌱 BEGINNER",
        "tolerance_mult": 2.5,     # Was 4.5 (too lenient). 2.5 is more reasonable
        "pass_score": 60,          # Was 40 (passed standing up). 60 forces some effort
        "color": (0, 220, 0),      # green
    },
    "intermediate": {
        "label": "🔥 INTERMEDIATE",
        "tolerance_mult": 1.0,     # default tolerance
        "pass_score": 70,          # moderate pass threshold
        "color": (0, 180, 255),    # orange
    },
    "advanced": {
        "label": "💪 ADVANCED",
        "tolerance_mult": 0.6,     # 40% tighter tolerance
        "pass_score": 85,          # strict pass threshold
        "color": (0, 0, 255),      # red
    },
}

# ── Pose validation thresholds ─────────────────────────────────────
MIN_VISIBLE_JOINTS = 4         # Min visible joints (lowered: side-view shows only 6)
VISIBILITY_THRESHOLD = 0.5     # Minimum visibility to count a joint


def play_success_sound():
    """Play a pleasant bell/ring sound in a background thread."""
    def _play():
        try:
            import sounddevice as sd
            sr = 44100
            duration = 1.0
            t = np.linspace(0, duration, int(sr * duration), endpoint=False)
            freq = 880
            tone = (
                0.6 * np.sin(2 * np.pi * freq * t) +
                0.3 * np.sin(2 * np.pi * freq * 2 * t) +
                0.1 * np.sin(2 * np.pi * freq * 3 * t)
            )
            envelope = np.exp(-3.0 * t)
            bell = (tone * envelope * 0.5).astype(np.float32)
            sd.play(bell, samplerate=sr)
            sd.wait()
        except Exception:
            # Fallback: system beep
            try:
                import subprocess
                subprocess.Popen(
                    ["paplay", "/usr/share/sounds/freedesktop/stereo/complete.oga"],
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                )
            except Exception:
                print("\a", end="", flush=True)  # terminal bell

    threading.Thread(target=_play, daemon=True).start()


class LandmarkSmoother:
    """Visibility-adaptive landmark smoother with outlier rejection removed to prevent freeze on fast movement.
    
    - High-visibility landmarks: lightweight smoothing (alpha=0.7)
    - Low-visibility landmarks: aggressive smoothing (alpha=0.3) to hide jitter
    - Multi-frame buffer: initial frames are averaged for fast stabilization
    """
    def __init__(self, alpha_high=0.7, alpha_low=0.3):
        self.alpha_high = alpha_high  # For confident landmarks
        self.alpha_low = alpha_low    # For uncertain landmarks
        self.prev_landmarks = None
        self.frame_count = 0
        self.buffer = []  # For initial averaging
        self.BUFFER_SIZE = 3

    def smooth(self, landmarks):
        """Smooth a list of (x, y, z, visibility) tuples."""
        self.frame_count += 1

        # Initial stabilization: average first few frames
        if self.frame_count <= self.BUFFER_SIZE:
            self.buffer.append(list(landmarks))
            if len(self.buffer) >= 2:
                averaged = []
                for i in range(len(landmarks)):
                    ax = sum(b[i][0] for b in self.buffer) / len(self.buffer)
                    ay = sum(b[i][1] for b in self.buffer) / len(self.buffer)
                    az = sum(b[i][2] for b in self.buffer) / len(self.buffer)
                    avis = max(b[i][3] for b in self.buffer)  # Use best visibility
                    averaged.append((ax, ay, az, avis))
                self.prev_landmarks = averaged
                return averaged
            self.prev_landmarks = list(landmarks)
            return landmarks

        if self.prev_landmarks is None or len(landmarks) != len(self.prev_landmarks):
            self.prev_landmarks = list(landmarks)
            return landmarks

        smoothed = []
        for i, (x, y, z, vis) in enumerate(landmarks):
            px, py, pz, pvis = self.prev_landmarks[i]

            if vis > 0.15 and pvis > 0.15:
                # If there's a huge jump, assume it's real fast movement and skip smoothing
                # to prevent lagging behind fast actions.
                jump = ((x - px)**2 + (y - py)**2) ** 0.5
                if jump > 0.3:
                    alpha = 1.0  # Accept new position immediately
                else:
                    # Adaptive alpha based on visibility
                    alpha = self.alpha_high if vis > 0.5 else self.alpha_low

                sx = alpha * x + (1 - alpha) * px
                sy = alpha * y + (1 - alpha) * py
                sz = alpha * z + (1 - alpha) * pz
            else:
                sx, sy, sz = x, y, z

            smoothed.append((sx, sy, sz, vis))

        self.prev_landmarks = smoothed
        return smoothed

    def reset(self):
        self.prev_landmarks = None
        self.frame_count = 0
        self.buffer = []


def draw_skeleton(frame, landmarks, h, w, joint_status=None):
    """Draw the pose skeleton on the frame with color-coded joints."""
    if not landmarks:
        return

    # Which landmark indices are part of failed joints?
    failed_indices = set()
    passed_indices = set()
    if joint_status:
        for joint_name, passed in joint_status.items():
            if joint_name in JOINT_DEFINITIONS:
                idx_a, idx_b, idx_c = JOINT_DEFINITIONS[joint_name]
                target = passed_indices if passed else failed_indices
                target.update([idx_a, idx_b, idx_c])

    # Draw connections
    for start_idx, end_idx in POSE_CONNECTIONS:
        if start_idx < len(landmarks) and end_idx < len(landmarks):
            s = landmarks[start_idx]
            e = landmarks[end_idx]
            if s[3] > 0.4 and e[3] > 0.4:
                pt1 = (int(s[0] * w), int(s[1] * h))
                pt2 = (int(e[0] * w), int(e[1] * h))

                # Sanity check: skip if points are too far apart (impossible limb)
                dist = ((pt1[0] - pt2[0])**2 + (pt1[1] - pt2[1])**2) ** 0.5
                max_limb = max(h, w) * 0.6  # No limb should span >60% of frame
                if dist > max_limb:
                    continue

                # Color the connection based on joint status
                if start_idx in failed_indices or end_idx in failed_indices:
                    color = COLOR_FAIL
                elif start_idx in passed_indices or end_idx in passed_indices:
                    color = COLOR_PASS
                else:
                    color = COLOR_SKELETON

                cv2.line(frame, pt1, pt2, color, 3)

    # Draw landmark points
    for i, lm in enumerate(landmarks):
        if lm[3] > 0.3:
            cx, cy = int(lm[0] * w), int(lm[1] * h)
            if i in failed_indices:
                cv2.circle(frame, (cx, cy), 8, COLOR_FAIL, -1)
                cv2.circle(frame, (cx, cy), 10, (255, 255, 255), 2)
            elif i in passed_indices:
                cv2.circle(frame, (cx, cy), 6, COLOR_PASS, -1)
            else:
                cv2.circle(frame, (cx, cy), 4, COLOR_SKELETON, -1)


def draw_hud(frame, pose_name, score, errors, feedback, fps, body_visible=True, visible_count=0, total_joints=12, difficulty="beginner"):
    """Draw the heads-up display overlay."""
    h, w = frame.shape[:2]

    # ── Top bar ──
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 80), COLOR_BG, -1)
    cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)

    cv2.putText(frame, f"POSE: {pose_name}", (15, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, COLOR_TEXT, 2)

    # Difficulty level badge
    diff = DIFFICULTY_LEVELS[difficulty]
    cv2.putText(frame, diff["label"], (15, 55),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, diff["color"], 2)

    # FPS
    cv2.putText(frame, f"FPS: {fps:.0f}", (w - 120, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (150, 150, 150), 1)

    pass_score = diff["pass_score"]

    # Score bar
    score_color = COLOR_PASS if score >= pass_score else COLOR_WARN if score >= 50 else COLOR_FAIL
    cv2.putText(frame, f"Score: {score:.0f}/{pass_score}", (w - 220, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, score_color, 2)

    # Score bar visualization
    bar_x, bar_y, bar_w, bar_h = w - 220, 45, 200, 20
    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (80, 80, 80), -1)
    fill_w = int(bar_w * min(score / 100, 1.0))
    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + fill_w, bar_y + bar_h), score_color, -1)
    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), COLOR_TEXT, 1)

    # ── Pass/Fail indicator ──
    if not body_visible:
        label = "SHOW FULL BODY!"
        label_color = COLOR_FAIL
    elif score >= pass_score:
        label = "PASS"
        label_color = COLOR_PASS
    else:
        label = "KEEP ADJUSTING"
        label_color = COLOR_WARN if score >= 50 else COLOR_FAIL

    text_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 1.2, 3)[0]
    tx = (w - text_size[0]) // 2
    cv2.putText(frame, label, (tx, h - 80),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, label_color, 3)

    # ── Joint status panel (right side) ──
    if errors:
        panel_x = w - 300
        panel_y = 100
        overlay2 = frame.copy()
        cv2.rectangle(overlay2, (panel_x - 10, panel_y - 25),
                       (w - 5, panel_y + len(errors) * 25 + 10), COLOR_BG, -1)
        cv2.addWeighted(overlay2, 0.7, frame, 0.3, 0, frame)

        cv2.putText(frame, "JOINT STATUS", (panel_x, panel_y - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLOR_TEXT, 1)

        for i, e in enumerate(errors):
            y = panel_y + 20 + i * 25
            icon = "OK" if e.passed else "!!"
            color = COLOR_PASS if e.passed else COLOR_FAIL
            name = e.joint.replace("_", " ").title()
            text = f"{icon} {name}: {e.delta:.0f}deg"
            cv2.putText(frame, text, (panel_x, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)

    # ── Feedback (bottom) ──
    if feedback:
        overlay3 = frame.copy()
        fb_y = h - 40
        cv2.rectangle(overlay3, (0, fb_y - 25), (w, h), COLOR_BG, -1)
        cv2.addWeighted(overlay3, 0.7, frame, 0.3, 0, frame)

        fb_text = feedback[0] if feedback else ""
        if len(fb_text) > 80:
            fb_text = fb_text[:77] + "..."
        cv2.putText(frame, fb_text, (15, fb_y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLOR_WARN, 1)

    # Visibility indicator
    vis_color = COLOR_PASS if body_visible else COLOR_FAIL
    vis_text = f"Visible: {visible_count}/{total_joints} joints"
    cv2.putText(frame, vis_text, (15, 75),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, vis_color, 1)

    # Controls hint
    # Build key hint string
    key_range = f"1-{len(AVAILABLE_POSES)}" if len(AVAILABLE_POSES) > 1 else "1"
    cv2.putText(frame, f"[{key_range}] Pose  [B/I/A] Level  [N] Next  [Q] Quit", (15, h - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (120, 120, 120), 1)


def draw_no_pose_detected(frame):
    """Draw a message when no pose is detected."""
    h, w = frame.shape[:2]
    text = "No pose detected — step into frame!"
    text_size = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2)[0]
    tx = (w - text_size[0]) // 2
    ty = h // 2
    cv2.rectangle(frame, (tx - 15, ty - 35), (tx + text_size[0] + 15, ty + 15), COLOR_BG, -1)
    cv2.putText(frame, text, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.9, COLOR_WARN, 2)


def get_reference_image(pose_id, target_width=320):
    """Load a sample image for the requested pose and run MediaPipe to draw its skeleton."""
    sample_dir = PROJECT_ROOT / "yoga_sample_dataset" / pose_id
    if not sample_dir.exists():
        # Maybe handle resize_ prefix
        sample_dir = PROJECT_ROOT / "yoga_sample_dataset" / f"resize_{pose_id}"
    
    if not sample_dir.exists():
        # Return a blank placeholder if no image found
        placeholder = np.zeros((480, target_width, 3), dtype=np.uint8)
        cv2.putText(placeholder, "No Ref Image", (50, 240), cv2.FONT_HERSHEY_SIMPLEX, 0.8, COLOR_WARN, 2)
        return placeholder

    images = glob.glob(str(sample_dir / "*.jpg")) + glob.glob(str(sample_dir / "*.png")) + glob.glob(str(sample_dir / "*.jpeg"))
    if not images:
        placeholder = np.zeros((480, target_width, 3), dtype=np.uint8)
        cv2.putText(placeholder, "No Ref Image", (50, 240), cv2.FONT_HERSHEY_SIMPLEX, 0.8, COLOR_WARN, 2)
        return placeholder

    img = cv2.imread(images[0])
    if img is None:
        return np.zeros((480, target_width, 3), dtype=np.uint8)

    # Process it with MediaPipe image mode to get the skeleton once
    from core.landmark_extractor import _get_landmarker
    import mediapipe as mp
    try:
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        
        # Load a temporary image landmarker
        with _get_landmarker(MODEL_PATH) as landmarker:
            result = landmarker.detect(mp_img)
            if result.pose_landmarks:
                landmarks = [(lm.x, lm.y, lm.z, lm.visibility) for lm in result.pose_landmarks[0]]
                # Use empty status so it defaults to cyan skeleton
                draw_skeleton(img, landmarks, img.shape[0], img.shape[1], {})
    except Exception as e:
        print(f"Warning: Could not process reference skeleton: {e}")

    # Resize to fit side panel
    h, w = img.shape[:2]
    aspect = h / w
    target_height = int(target_width * aspect)
    img_resized = cv2.resize(img, (target_width, target_height))
    
    # Add title
    overlay = img_resized.copy()
    cv2.rectangle(overlay, (0, 0), (target_width, 40), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.7, img_resized, 0.3, 0, img_resized)
    cv2.putText(img_resized, "TARGET FORM", (15, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 1)

    return img_resized


def main():
    parser = argparse.ArgumentParser(description="Live Webcam Yoga Pose Tester")
    parser.add_argument("--pose", "-p", default="downdog",
                        choices=[p["id"] for p in AVAILABLE_POSES],
                        help="Starting pose to test")
    parser.add_argument("--level", default="beginner",
                        choices=list(DIFFICULTY_LEVELS.keys()),
                        help="Difficulty level: beginner, intermediate, advanced")
    parser.add_argument("--list", "-l", action="store_true",
                        help="List all available poses and exit")
    parser.add_argument("--camera", "-c", type=int, default=0,
                        help="Camera index (default: 0)")
    parser.add_argument("--width", type=int, default=1280,
                        help="Camera width")
    parser.add_argument("--height", type=int, default=720,
                        help="Camera height")
    parser.add_argument("--url", type=str, default=None,
                        help="IP camera URL (e.g. https://192.168.1.8:4343/video)")
    parser.add_argument("--rotate", type=int, default=None, choices=[0, 90, 180, 270],
                        help="Rotate camera feed (degrees CW). Auto-set to 270 for phone URLs")
    args = parser.parse_args()

    if args.list:
        print("\n🧘 Available poses:")
        for i, p in enumerate(AVAILABLE_POSES, 1):
            print(f"  [{i}] {p['display']:35s} ({p['id']})")
        sys.exit(0)

    # ── Load golden reference and initial image ──
    current_pose = args.pose
    golden_ref = GoldenReference.from_json(POSE_LOOKUP[current_pose]["golden"])
    print(f"🧘 Loaded golden reference: {golden_ref.pose_name}")
    
    # Sidebar config
    SIDEBAR_WIDTH = 400
    ref_image_panel = get_reference_image(current_pose, SIDEBAR_WIDTH)

    # ── Open camera ──
    use_ip_cam = args.url is not None
    if use_ip_cam:
        import ssl
        import urllib.request
        url = args.url

        # Create a custom MJPEG reader that handles self-signed certs
        class MJPEGCapture:
            """Read MJPEG stream from IP camera, bypassing SSL verification."""
            def __init__(self, stream_url):
                self.url = stream_url
                self.stream = None
                self.bytes_buf = b''
                self._opened = False
                self._connect()

            def _connect(self):
                try:
                    ctx = ssl.create_default_context()
                    ctx.check_hostname = False
                    ctx.verify_mode = ssl.CERT_NONE
                    req = urllib.request.Request(self.url)
                    self.stream = urllib.request.urlopen(req, timeout=5, context=ctx)
                    self._opened = True
                    print(f"   ✅ Connected via urllib (SSL bypassed)")
                except Exception as e:
                    print(f"   ❌ urllib failed: {e}")
                    self._opened = False

            def isOpened(self):
                return self._opened

            def read(self):
                try:
                    # Read chunks and find JPEG frames in MJPEG stream
                    while True:
                        chunk = self.stream.read(4096)
                        if not chunk:
                            return False, None
                        self.bytes_buf += chunk
                        # Find JPEG start and end markers
                        start = self.bytes_buf.find(b'\xff\xd8')
                        end = self.bytes_buf.find(b'\xff\xd9')
                        if start != -1 and end != -1 and end > start:
                            jpg = self.bytes_buf[start:end + 2]
                            self.bytes_buf = self.bytes_buf[end + 2:]
                            frame = cv2.imdecode(
                                np.frombuffer(jpg, dtype=np.uint8),
                                cv2.IMREAD_COLOR
                            )
                            if frame is not None:
                                return True, frame
                except Exception:
                    return False, None

            def get(self, prop):
                return 0

            def release(self):
                if self.stream:
                    self.stream.close()

        print(f"📱 Opening IP camera: {url}")
        cap = MJPEGCapture(url)

        # If HTTPS failed, auto-try HTTP
        if not cap.isOpened() and url.startswith("https://"):
            http_url = url.replace("https://", "http://", 1)
            print(f"   Trying HTTP fallback: {http_url}")
            cap = MJPEGCapture(http_url)

        # Auto-rotate phone cameras 90° CCW if not specified
        if args.rotate is None:
            args.rotate = 270
    else:
        print(f"📷 Opening camera {args.camera}...")
        cap = cv2.VideoCapture(args.camera)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)

    if not cap.isOpened():
        print("❌ Could not open camera!")
        if use_ip_cam:
            print("   Make sure the camera app is running on your phone.")
            print("   Ensure both devices are on the same WiFi network.")
        else:
            print("   Check your camera index with --camera <N>")
        sys.exit(1)

    if not use_ip_cam:
        actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        print(f"📷 Camera opened at {actual_w}x{actual_h}")
    if args.rotate:
        print(f"🔄 Rotating feed {args.rotate}° clockwise")

    # ── Create PoseLandmarker for VIDEO mode ──
    print(f"🤖 Loading MediaPipe model...")
    options = PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    landmarker = PoseLandmarker.create_from_options(options)

    # ── Difficulty ──
    current_level = args.level
    diff = DIFFICULTY_LEVELS[current_level]

    print(f"\n{'=' * 50}")
    print(f"  🧘 LIVE POSE TEST — {POSE_LOOKUP[current_pose]['display']}")
    print(f"  Level: {diff['label']} (pass ≥ {diff['pass_score']})")
    print(f"  Press 1-{len(AVAILABLE_POSES)} to switch poses, B/I/A to change level")
    print(f"  Available poses:")
    for i, p in enumerate(AVAILABLE_POSES, 1):
        marker = " ◄" if p['id'] == current_pose else ""
        print(f"    [{i}] {p['display']}{marker}")
    print(f"{'=' * 50}\n")

    # ── State ──
    fps = 0
    prev_time = time.time()
    frame_count = 0
    pass_start_time = None
    pass_sound_played = False
    PASS_HOLD_SECONDS = 3
    best_score = 0
    total_pass_time = 0
    smoother = LandmarkSmoother()  # Visibility-adaptive smoothing with outlier rejection

    # Window
    window_name = "Yoga Pose Test"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, 1280, 720)

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("❌ Failed to grab frame")
                break

            frame = cv2.flip(frame, 1)  # Mirror for natural movement (webcam only)

            # Apply rotation if needed (phone cameras)
            if args.rotate == 90:
                frame = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
            elif args.rotate == 180:
                frame = cv2.rotate(frame, cv2.ROTATE_180)
            elif args.rotate == 270:
                frame = cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)

            h, w = frame.shape[:2]
            frame_count += 1

            # ── FPS calculation ──
            curr_time = time.time()
            if curr_time - prev_time >= 1.0:
                fps = frame_count / (curr_time - prev_time)
                frame_count = 0
                prev_time = curr_time

            # ── MediaPipe inference ──
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            timestamp_ms = int(time.time() * 1000)

            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
            result = landmarker.detect_for_video(mp_image, timestamp_ms)

            # ── Extract results ──
            score = 0
            errors = []
            feedback = []
            joint_status = {}
            body_visible = False
            visible_count = 0
            diff = DIFFICULTY_LEVELS[current_level]
            pass_score = diff["pass_score"]

            if result.pose_landmarks and len(result.pose_landmarks) > 0:
                landmarks = [
                    (lm.x, lm.y, lm.z, lm.visibility)
                    for lm in result.pose_landmarks[0]
                ]

                # Smooth landmarks to reduce jitter (especially at distance)
                landmarks = smoother.smooth(landmarks)

                # Compute angles using signed 2D math (camera coordinates)
                angles = calculate_all_joint_angles(landmarks, use_3d=False)

                # Get visibility
                visibility = {}
                for joint_name in JOINT_DEFINITIONS:
                    visibility[joint_name] = get_joint_visibility(landmarks, joint_name)

                # Count how many joints are visible enough
                visible_count = sum(
                    1 for v in visibility.values()
                    if v >= VISIBILITY_THRESHOLD
                )
                body_visible = visible_count >= MIN_VISIBLE_JOINTS

                # Compare with golden reference (with level-based tolerance)
                errors = compare_pose(
                    live_angles=angles,
                    golden_ref=golden_ref,
                    min_visibility=visibility,
                    visibility_threshold=VISIBILITY_THRESHOLD,
                    tolerance_multiplier=diff["tolerance_mult"],
                )
                feedback = generate_feedback(errors)
                score = get_pose_score(errors) if body_visible else 0
                if body_visible:
                    best_score = max(best_score, score)

                # Joint pass/fail status for skeleton coloring
                joint_status = {e.joint: e.passed for e in errors}

                # Draw skeleton with color-coded joints
                draw_skeleton(frame, landmarks, h, w, joint_status)

                # Show warning if not enough body visible
                if not body_visible:
                    warn_text = f"Show your full body! ({visible_count}/{MIN_VISIBLE_JOINTS} joints visible)"
                    text_size = cv2.getTextSize(warn_text, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)[0]
                    tx = (w - text_size[0]) // 2
                    cv2.rectangle(frame, (tx - 10, h // 2 - 30), (tx + text_size[0] + 10, h // 2 + 10), COLOR_BG, -1)
                    cv2.putText(frame, warn_text, (tx, h // 2),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, COLOR_FAIL, 2)
                    pass_start_time = None

                # ── Pass hold tracking (only if body is visible) ──
                elif score >= pass_score:
                    if pass_start_time is None:
                        pass_start_time = time.time()
                    hold_time = time.time() - pass_start_time
                    total_pass_time = hold_time

                    # Show hold progress
                    progress = min(hold_time / PASS_HOLD_SECONDS, 1.0)
                    bar_w_px = 300
                    bar_x = (w - bar_w_px) // 2
                    bar_y = h - 130
                    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w_px, bar_y + 15), (80, 80, 80), -1)
                    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + int(bar_w_px * progress), bar_y + 15), COLOR_PASS, -1)
                    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w_px, bar_y + 15), COLOR_TEXT, 1)

                    if hold_time >= PASS_HOLD_SECONDS:
                        # Full pass! Play bell sound once
                        if not pass_sound_played:
                            play_success_sound()
                            pass_sound_played = True
                        text = "TEST PASSED!"
                        text_size = cv2.getTextSize(text, cv2.FONT_HERSHEY_DUPLEX, 1.5, 3)[0]
                        tx = (w - text_size[0]) // 2
                        cv2.putText(frame, text, (tx, h // 2 - 20),
                                    cv2.FONT_HERSHEY_DUPLEX, 1.5, COLOR_PASS, 3)
                        hold_label = f"Held for {hold_time:.1f}s"
                    else:
                        hold_label = f"Hold steady: {hold_time:.1f}/{PASS_HOLD_SECONDS}s"

                    hl_size = cv2.getTextSize(hold_label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)[0]
                    hl_x = (w - hl_size[0]) // 2
                    cv2.putText(frame, hold_label, (hl_x, bar_y - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLOR_PASS, 1)
                else:
                    pass_start_time = None
                    pass_sound_played = False

            else:
                draw_no_pose_detected(frame)
                pass_start_time = None
                pass_sound_played = False
                smoother.reset()  # Clear stale smoothed positions

            # ── Draw HUD ──
            draw_hud(frame, POSE_LOOKUP[current_pose]["display"],
                     score, errors, feedback, fps,
                     body_visible=body_visible, visible_count=visible_count,
                     total_joints=len(JOINT_DEFINITIONS), difficulty=current_level)

            # ── Stitch Reference Image Sidebar ──
            # We want to stick `ref_image_panel` to the right side of the main frame
            # The window will be frame.width + SIDEBAR_WIDTH wide
            h, w = frame.shape[:2]
            
            # Create a blank sidebar surface
            sidebar = np.zeros((h, SIDEBAR_WIDTH, 3), dtype=np.uint8)
            sidebar[:] = COLOR_BG # Fill dark gray
            
            # Calculate where to put the reference image (top aligned)
            ref_h = min(h, ref_image_panel.shape[0])
            sidebar[0:ref_h, 0:SIDEBAR_WIDTH] = ref_image_panel[0:ref_h, :] # crop length if needed
            
            # Combine main frame and sidebar
            combined_view = np.hstack((frame, sidebar))

            # Show frame
            cv2.imshow(window_name, combined_view)

            # ── Key handling ──
            key = cv2.waitKey(1) & 0xFF

            if key == ord('q') or key == 27:  # Q or ESC
                break
            elif ord('1') <= key <= ord('9'):
                idx = key - ord('1')  # 0-indexed
                if idx < len(AVAILABLE_POSES):
                    current_pose = AVAILABLE_POSES[idx]["id"]
                    golden_ref = GoldenReference.from_json(POSE_LOOKUP[current_pose]["golden"])
                    ref_image_panel = get_reference_image(current_pose, SIDEBAR_WIDTH)
                    best_score = 0
                    pass_start_time = None
                    pass_sound_played = False
                    print(f"🔄 Switched to: {POSE_LOOKUP[current_pose]['display']}")
            elif key == ord('0'):
                idx = 9  # key '0' = pose 10
                if idx < len(AVAILABLE_POSES):
                    current_pose = AVAILABLE_POSES[idx]["id"]
                    golden_ref = GoldenReference.from_json(POSE_LOOKUP[current_pose]["golden"])
                    ref_image_panel = get_reference_image(current_pose, SIDEBAR_WIDTH)
                    best_score = 0
                    pass_start_time = None
                    pass_sound_played = False
                    print(f"🔄 Switched to: {POSE_LOOKUP[current_pose]['display']}")
            elif key == ord('n'):  # Next pose
                pose_ids = [p["id"] for p in AVAILABLE_POSES]
                idx = (pose_ids.index(current_pose) + 1) % len(AVAILABLE_POSES)
                current_pose = AVAILABLE_POSES[idx]["id"]
                golden_ref = GoldenReference.from_json(POSE_LOOKUP[current_pose]["golden"])
                ref_image_panel = get_reference_image(current_pose, SIDEBAR_WIDTH)
                best_score = 0
                pass_start_time = None
                pass_sound_played = False
                print(f"🔄 Next pose: {POSE_LOOKUP[current_pose]['display']}")
            elif key == ord('r'):
                best_score = 0
                pass_start_time = None
                pass_sound_played = False
                print("🔄 Score reset!")
            elif key == ord('b'):  # Beginner
                current_level = "beginner"
                pass_start_time = None
                pass_sound_played = False
                print(f"🌱 Level: BEGINNER (tolerances 2x lenient, pass ≥ 50)")
            elif key == ord('i'):  # Intermediate
                current_level = "intermediate"
                pass_start_time = None
                pass_sound_played = False
                print(f"🔥 Level: INTERMEDIATE (default tolerances, pass ≥ 70)")
            elif key == ord('a'):  # Advanced
                current_level = "advanced"
                pass_start_time = None
                pass_sound_played = False
                print(f"💪 Level: ADVANCED (tolerances 0.6x strict, pass ≥ 85)")

    except KeyboardInterrupt:
        print("\n⏹️  Interrupted by user")
    finally:
        landmarker.close()
        cap.release()
        cv2.destroyAllWindows()

    print(f"\n{'=' * 50}")
    print(f"  Session Summary")
    print(f"  Level: {DIFFICULTY_LEVELS[current_level]['label']}")
    print(f"  Pose: {POSE_LOOKUP[current_pose]['display']}")
    print(f"  Best Score: {best_score:.0f}/100")
    diff = DIFFICULTY_LEVELS[current_level]
    if total_pass_time >= PASS_HOLD_SECONDS:
        print(f"  Result: ✅ PASSED (held for {total_pass_time:.1f}s)")
    else:
        print(f"  Result: ❌ Not yet passed (need to hold ≥{diff['pass_score']} for {PASS_HOLD_SECONDS}s)")
    print(f"{'=' * 50}")


if __name__ == "__main__":
    main()
