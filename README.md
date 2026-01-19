# Gesture-Controlled Robot Arm

## Physical AI Course Module

Control an Elephant Robotics myCobot arm using hand gestures detected through computer vision.

```
┌─────────────┐    ┌──────────────┐    ┌─────────────┐    ┌─────────────┐
│   Camera    │───▶│  MediaPipe   │───▶│   Gesture   │───▶│   myCobot   │
│  (Webcam)   │    │  Hand Track  │    │   Mapper    │    │    Pi       │
└─────────────┘    └──────────────┘    └─────────────┘    └─────────────┘
```

---

## Learning Objectives

After completing this module, students will be able to:

1. **Computer Vision**: Understand real-time hand landmark detection using MediaPipe
2. **Gesture Recognition**: Implement rule-based gesture classification from landmark positions
3. **Robot Kinematics**: Control a 6-DOF robot arm using joint angles
4. **Human-Robot Interaction**: Design intuitive gesture-to-action mappings
5. **State Machines**: Implement confirmation logic to prevent accidental triggers
6. **Client-Server Architecture**: Understand networked robot control via sockets

---

## Prerequisites

- Python 3.8+
- Webcam
- Elephant Robotics myCobot (280/320/Pi)
- Basic understanding of Python and robotics concepts

---

## Installation

```bash
cd gesture_robot_arm

# Create virtual environment (recommended)
python3 -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

---

## Project Structure

```
gesture_robot_arm/
├── src/
│   ├── main.py               # Main application - ties everything together
│   ├── gesture_detector.py   # Rule-based gesture classification
│   ├── gesture_detector_nn.py # Neural network-based gesture detection
│   ├── gesture_classifier.py # ML classifier and feature extraction
│   ├── robot_controller.py   # myCobot control via socket connection
│   └── test_system.py        # System tests
├── models/
│   ├── gesture_model_mlp.joblib    # Trained MLP classifier
│   ├── gesture_model_scaler.joblib # Feature scaler
│   └── gesture_model_encoder.joblib # Label encoder
├── config/
│   └── default.yaml          # Configuration settings
├── requirements.txt          # Python dependencies
└── README.md                 # This file
```

---

## Quick Start

### 1. Start Robot Server

Ensure your myCobot Pi server is running at `10.10.21.240:9000`

### 2. Run in Simulation Mode (No Robot)

```bash
cd gesture_robot_arm/src
python main.py --simulation
```

### 3. Run with Real Robot

```bash
python main.py --ip 10.10.21.240 --port 9000
```

### 4. Command Line Options

```
--ip            Robot IP address (default: 10.10.21.240)
--port          Robot port (default: 9000)
--camera        Camera index (default: 0)
--simulation    Run without robot connection
--confirm-time  Gesture hold time in seconds (default: 1.5)
--cooldown      Time between actions in seconds (default: 2.0)
--nn            Use Neural Network detector (default, optimized for Jetson)
--rules         Use rule-based detector instead of NN
```

### 5. Detector Options

**Neural Network Detector** (default): Uses a trained MLP classifier with 93 features extracted from hand landmarks. More accurate but requires trained models.

```bash
python main.py --simulation --nn
```

**Rule-based Detector**: Uses geometric rules (finger positions, distances) for classification. Simpler and faster, works without pre-trained models.

```bash
python main.py --simulation --rules
```

---

## Gesture Controls

| Gesture | Action | Description |
|---------|--------|-------------|
| Open Palm | STOP | Emergency halt |
| Fist | GRIP | Close gripper |
| Thumbs Up | UP | Move arm upward |
| Thumbs Down | DOWN | Move arm downward |
| Peace Sign | PEACE | Victory sign (LED blue) |
| Pointing | FORWARD | Move arm forward |
| Pinch | RELEASE | Open gripper |
| Three Fingers | HOME | Return to home position |
| Wave | WAVE | Hand waving motion (robot waves) |

> **Note**: The WAVE gesture requires motion detection - wave your open palm side-to-side (2+ direction changes) to trigger.

### Keyboard Shortcuts

- `q` - Quit
- `h` - Go home
- `s` - Stop
- `r` - Go to ready position

---

## Architecture Deep Dive

### 1. Hand Detection (MediaPipe)

MediaPipe detects 21 hand landmarks in real-time:

```
        8   12  16  20
        |   |   |   |
    4   7   11  15  19
    |   |   |   |   |
    3   6   10  14  18
    |   |   |   |   |
    2   5   9   13  17
     \   \  |  /   /
      1   -----
       \    0    /
        \  WRIST/
```

Key landmarks used:
- **0**: Wrist (base reference)
- **4, 8, 12, 16, 20**: Fingertips
- **5, 9, 13, 17**: MCP joints (knuckles)

### 2. Gesture Classification

Gestures are classified using multi-criteria finger extension detection:

```python
def _is_finger_extended(landmarks, finger_tip, finger_mcp):
    # Method 1: Distance-based - tip farther from wrist than MCP
    distance_extended = tip_dist > mcp_dist * 1.2

    # Method 2: Y-based - tip above PIP and DIP joints
    y_extended = tip_y < pip_y and dip_y < pip_y

    # Method 3: Curl detection - tip below DIP means curled
    not_curled = tip_y < dip_y + tolerance

    return (distance_extended and not_curled) or y_extended
```

**Wave Detection**: Uses motion tracking to detect side-to-side hand movement:
- Tracks hand position history over ~1 second
- Detects 2+ direction changes with sufficient movement range
- Only triggers when open palm is detected

### 3. Robot Control (6-DOF)

The myCobot has 6 joints:

```
J1 (Base) ─── J2 (Shoulder) ─── J3 (Elbow) ─── J4 ─── J5 ─── J6 (Gripper)
```

Joint angles are sent via socket commands:
```python
cmd = f"move,{j1},{j2},{j3},{j4},{j5},{j6},{speed}"
```

### 4. Confirmation Logic

Prevents accidental triggers using temporal filtering:

```
[Gesture Detected] ──▶ [Hold 1.5s] ──▶ [Execute Action] ──▶ [Cooldown 2s]
```

---

## Exercises for Students

### Exercise 1: Add a New Gesture
Add a "rock" gesture (fist with pinky and index extended) that triggers a new action.

**Hint**: Modify `_classify_gesture()` in `gesture_detector.py`

### Exercise 2: Position-Based Control
Instead of predefined actions, map hand position in the frame to robot end-effector position.

**Hint**: Use `hand_center` from `HandData` to calculate relative positions

### Exercise 3: Two-Hand Control
Implement two-hand gestures where:
- Left hand controls position
- Right hand controls gripper

**Hint**: Set `max_num_hands=2` in GestureDetector

### Exercise 4: Custom LED Feedback
Change LED colors based on gesture state:
- Yellow: Waiting for confirmation
- Green: Action executing
- Red: Error/cooldown

### Exercise 5: Record & Playback
Implement a "teach" mode where gestures record robot positions, then play them back.

---

## Troubleshooting

### Camera not detected
```bash
# List available cameras
ls /dev/video*

# Try different camera index
python main.py --camera 1
```

### Robot connection failed
```bash
# Test connection
ping 10.10.21.240

# Check if server is running on Pi
# The server should respond to ping command
```

### MediaPipe errors
```bash
# Ensure you have the correct version
pip install mediapipe>=0.10.0
```

---

## References

- [MediaPipe Hands](https://developers.google.com/mediapipe/solutions/vision/hand_landmarker)
- [Elephant Robotics pymycobot](https://github.com/elephantrobotics/pymycobot)
- [Hackster.io: Hand Gesture Control myCobot](https://www.hackster.io/gary26/hand-gestures-as-the-remote-controlling-mycobot-320-5dd749)

---

## License

MIT License - For educational use in Physical AI courses.
