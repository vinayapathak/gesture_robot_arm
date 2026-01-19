#!/usr/bin/env python3
"""
System Test Script
==================
Tests all components without requiring a camera or robot connection.
"""

import sys
import time
import numpy as np

# Test imports
print("=" * 50)
print("GESTURE ROBOT ARM - SYSTEM TEST")
print("=" * 50)

print("\n[1/5] Testing imports...")
try:
    from gesture_detector import GestureDetector, Gesture, HandData
    from robot_controller import RobotController, JointAngles, Position
    print("  OK - All modules imported successfully")
except ImportError as e:
    print(f"  FAIL - Import error: {e}")
    sys.exit(1)

# Test gesture detector
print("\n[2/5] Testing GestureDetector...")
try:
    detector = GestureDetector()
    print("  OK - GestureDetector initialized")

    # Create a fake frame to test processing
    fake_frame = np.zeros((480, 640, 3), dtype=np.uint8)
    annotated, hand_data = detector.process_frame(fake_frame)
    print(f"  OK - Frame processing works (hand_data: {hand_data})")

    detector.release()
    print("  OK - GestureDetector released")
except Exception as e:
    print(f"  FAIL - {e}")
    sys.exit(1)

# Test robot controller (simulation)
print("\n[3/5] Testing RobotController (simulation mode)...")
try:
    robot = RobotController(simulation_mode=True)
    print("  OK - RobotController initialized")

    # Test all major functions
    robot.go_home()
    robot.go_ready()
    robot.led_green()
    robot.gripper_open()
    robot.gripper_close()

    angles = robot.get_angles()
    print(f"  OK - Current angles: {angles.to_list() if angles else 'None'}")

    robot.disconnect()
    print("  OK - RobotController disconnected")
except Exception as e:
    print(f"  FAIL - {e}")
    sys.exit(1)

# Test gesture classification
print("\n[4/5] Testing gesture classification logic...")
try:
    detector = GestureDetector()

    # Test gesture enum
    gestures = [g.value for g in Gesture]
    expected = ['none', 'open_palm', 'fist', 'thumbs_up', 'thumbs_down',
                'peace', 'pointing', 'pinch', 'three_fingers', 'wave']
    assert gestures == expected, f"Gesture mismatch: {gestures}"
    print(f"  OK - {len(gestures)} gestures defined: {gestures}")

    detector.release()
except Exception as e:
    print(f"  FAIL - {e}")
    sys.exit(1)

# Test joint angles
print("\n[5/5] Testing JointAngles validation...")
try:
    robot = RobotController(simulation_mode=True)

    # Valid angles
    valid = JointAngles(0, 0, 0, 0, 0, 0)
    assert robot._validate_angles(valid), "Valid angles rejected"
    print("  OK - Valid angles [0,0,0,0,0,0] accepted")

    # Invalid angles (out of range)
    invalid = JointAngles(200, 0, 0, 0, 0, 0)  # J1 max is 165
    result = robot._validate_angles(invalid)
    assert not result, "Invalid angles accepted"
    print("  OK - Invalid angles [200,0,0,0,0,0] rejected")

    robot.disconnect()
except Exception as e:
    print(f"  FAIL - {e}")
    sys.exit(1)

print("\n" + "=" * 50)
print("ALL TESTS PASSED!")
print("=" * 50)
print("\nThe system is ready. To run with a camera:")
print("  python main.py --simulation")
print("\nTo run with the real robot:")
print("  python main.py --ip 10.10.21.240 --port 9000")
