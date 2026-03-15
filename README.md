# Yoga-Pose-Detection-using-MediaPipe-and-Golden-Reference

## What this Project is About
This project is an AI-powered real-time Yoga Coach. It is designed to look at a person doing yoga, evaluate their pose, and provide real-time corrections to help them perfect their form. Instead of using complex and heavy machine learning models that require lots of training data, this project uses **MediaPipe** to detect the human skeleton, and pure **vector mathematics (geometry)** to calculate joint angles and evaluate poses against "Golden References" (perfect poses).

## How it Works
1. **Pose Detection**: The camera feed (or image/video) is processed using MediaPipe, which finds 33 "landmarks" (key points) on the human body, such as shoulders, elbows, hips, and knees.
2. **Angle Calculation**: Using the coordinates of these landmarks, the system uses math (specifically the dot product of 2D vectors) to calculate the angles of 12 major joints. 
3. **Golden Reference Comparison**: These calculated live angles are compared against a "Golden Reference" — a pre-saved JSON file containing the ideal angles and acceptable tolerances for a perfect pose.
4. **Heuristic Engine**: If a joint is bent too much or too little compared to the target, the system generates real-time feedback (e.g., "Bend your left knee more") and highlights the joint in red on the screen.

## File Structure
```text
PoseDetectionPipeline/
├── core/                              # Core logic of the application
│   ├── angle_calculator.py            # Computes angles using vector math
│   ├── landmark_extractor.py          # Wrapper for MediaPipe to find body landmarks
│   ├── heuristic_engine.py            # Compares angles and generates text feedback
│   └── pose_analyzer.py               # Connects extraction + math + heuristics
├── golden/                            # Golden Reference rules
│   ├── golden_reference_generator.py  # Script to generate JSONs from perfect pose images
│   └── golden_references/             # Stored JSON files representing perfect poses
├── vapi/                              # Future voice coaching integrations
├── models/                            # MediaPipe ML models
├── yoga_sample_dataset/               # Sample reference images
├── live_cam_test.py                   # Main script for real-time webcam testing
├── process_video.py                   # Script to process recorded videos
└── test_video.py                      # Additional video testing utility
```

## Important Parts of the Code (Explained in Easy Language)

### 1. `live_cam_test.py`
This is the main interactive script. It opens your webcam (or connects to your phone camera over the network) and tracks your body in real-time. It draws a skeleton over your body: green if your joint is matching the golden reference, and red if it needs adjustment. It also features a progress bar—if you hold the pose perfectly for 3 seconds, you pass!

### 2. `core/angle_calculator.py`
This file does the heavy lifting of calculating angles without using AI. It takes three points (for example: Shoulder -> Elbow -> Wrist) and treats them as two intersecting lines. It uses the mathematical dot product to find the exact angle between these two lines. This tells us exactly how much an elbow or knee is bent.

### 3. `core/heuristic_engine.py`
This acts as the "Virtual Coach". It takes the angle calculated above and looks at the Golden Reference. If the Golden Reference says your knee should be at 170° (almost straight), but your knee is at 140°, the heuristic engine generates plain English advice like "Straighten your knee." It also deals with difficulty levels, being stricter for advanced yogis.

## Example References of Its Working

You can run the live webcam tester to see it in action:
```bash
# Test Downward Dog pose using your webcam
python live_cam_test.py --pose downdog

# Test Sukhasana (Easy Seat) using a phone camera IP stream
python live_cam_test.py --pose sukhasana --url http://192.168.1.5:8080/video
```

Or analyze a specific static image:
```bash
# Analyze a static image and compare it to the Downward Dog golden reference
python core/pose_analyzer.py "yoga_sample_dataset/downdog/b (1).png" \
  --golden golden/golden_references/downdog.json
```
